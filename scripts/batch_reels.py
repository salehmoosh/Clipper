"""Render ranked intervals as captioned vertical videos."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def ass_time(ms):
    cs = max(0, round(ms/10))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02}:{s:02}.{c:02}"

def make_subtitles(candidate, transcript, path):
    start = int(candidate["start_ms"])
    end = int(candidate["end_ms"])

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Reel,Arial,65,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,70,70,530,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []

    for item in transcript:
        offsets = item.get("absolute_offsets", {})
        a = int(offsets.get("from", -1))
        b = int(offsets.get("to", -1))
        words = item.get("text", "").split()

        if b <= start or a >= end or not words:
            continue

        a = max(a, start)
        b = min(b, end)
        if a >= b:
            continue

        # Approximate timing within Whisper segments.
        groups = [words[i:i+6] for i in range(0,len(words),6)]

        for i, group in enumerate(groups):
            x = a+(b-a)*i/len(groups)
            y = a+(b-a)*(i+1)/len(groups)

            if y-x < 120:
                continue

            caption = " ".join(group)
            for ch in ("{", "}", "\\"):
                caption = caption.replace(ch, "")

            events.append(
                f"Dialogue: 0,{ass_time(x-start)},"
                f"{ass_time(y-start)},Reel,,0,0,0,,"
                f"{caption}"
            )

    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return len(events)


def render(video, transcript_path, ranked_path, output, limit):
    raw = transcript_path.read_bytes()
    document = json.loads(raw)
    if Path(document["source"]).resolve() != video or not document["complete"]:
        raise ValueError("Use a complete transcript for this video")
    transcript = document["transcription"]
    report = json.loads(ranked_path.read_bytes())
    candidates = report if isinstance(report, list) else report["candidates"]
    if isinstance(report, dict) and Path(report["source_video"]).resolve() != video:
        raise ValueError("Ranked report belongs to a different video")
    duration_ms = float(document["source_duration_seconds"]) * 1000
    stat = video.stat()
    identity = sha256(raw + repr((video, stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()[:16]
    selected = []
    for row in sorted(candidates, key=lambda row: (row.get("rank", 999999), -row["score"])):
        start, end = row["start_ms"], row["end_ms"]
        if not (type(start) is int and type(end) is int and 0 <= start < end <= duration_ms + 1
                and 8000 <= end - start <= 180000):
            continue
        if row.get("speech_privacy_flags") or row.get("known_routine"):
            continue
        if any(max(0, min(end, right) - max(start, left)) >
               .25 * min(end - start, right - left) for left, right in selected):
            continue
        selected.append((start, end))
        if len(selected) >= limit:
            break
    for start, end in selected:
        stem = f"{identity}-{start}-{end}"
        destination = output / f"{stem}.mp4"
        subtitle = output / f"{stem}.ass"
        if destination.is_file() and subtitle.is_file():
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(destination)],
                capture_output=True, text=True)
            if probe.returncode == 0 and probe.stdout.strip().replace(".", "", 1).isdigit():
                if abs(float(probe.stdout) - (end - start) / 1000) < 1:
                    print(f"Reused {destination.name}")
                    continue
        with TemporaryDirectory(prefix=".render-", dir=output) as folder:
            temp = Path(folder)
            make_subtitles({"start_ms": start, "end_ms": end}, transcript, temp / "captions.ass")
            subprocess.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-ss", str(start / 1000), "-i", str(video), "-t", str((end - start) / 1000),
                "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,"
                       "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1,ass=captions.ass",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "clip.mp4",
            ], cwd=temp, check=True)
            (temp / "captions.ass").replace(subtitle)
            (temp / "clip.mp4").replace(destination)
        print(f"Rendered {destination.name}")
    print(f"{len(selected)} clips selected. Review each export before sharing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "transcript", "ranked", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    video, transcript, ranked, output = (
        path.expanduser().resolve() for path in (args.video, args.transcript, args.ranked, args.output))
    try:
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            render(video, transcript, ranked, output, args.limit)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
