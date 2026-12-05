import json, re, shutil, subprocess
from pathlib import Path

ROOT = Path.home() / "Lacy-AI-Clipper"
OUT = ROOT / "clips/all_remaining"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / "footage/lacy_full_stream.mp4"
REPORT = ROOT / "analysis/integration/ranked.json"
TRANSCRIPT = ROOT / "transcripts/full_transcript.json"
MANIFEST = OUT / "completed.json"

report = json.loads(REPORT.read_text())
speech = json.loads(TRANSCRIPT.read_text())["transcription"]

if isinstance(report, list):
    candidates = report
else:
    candidates = next((
        value for value in report.values()
        if isinstance(value, list) and value
        and isinstance(value[0], dict)
        and "rank" in value[0]
        and "start_ms" in value[0]
        and "score" in value[0]
    ), [])

if not candidates:
    raise SystemExit("ERROR: Candidate list missing")

# Previously completed ranks, including the renamed batch.
ALREADY_DONE = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13}

# Previously extracted source moments.
previous = [
    (155000, 185000),
    (448000, 514100),
    (20604800, 20638400)
]

completed = {}
if MANIFEST.exists():
    completed = json.loads(MANIFEST.read_text())

def save_progress():
    temp = MANIFEST.with_suffix(".tmp")
    temp.write_text(json.dumps(completed, indent=2))
    temp.replace(MANIFEST)

def overlaps(a, b, c, d):
    return max(0, min(b, d) - max(a, c))

def timestamp(ms):
    cs = max(0, round(ms / 10))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02}:{s:02}.{c:02}"

def caption_name(title, rank):
    title = " ".join(str(title).split()).strip(" .!?")
    title = re.sub(r'[/:*?"<>|\\]', "", title)

    # Simple meme-style hooks; no paid AI calls.
    if rank % 4 == 0:
        name = f"Nah, {title} 😭💀"
    elif rank % 4 == 1:
        name = f"Nobody expected this - {title} 😭"
    elif rank % 4 == 2:
        name = f"Bro really did that - {title} 💀"
    else:
        name = f"{title} is actually crazy 😭"

    return name[:100].strip(" .")

def create_ass(candidate, path):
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
    lines = []

    for item in speech:
        off = item.get("absolute_offsets", {})
        a = int(off.get("from", -1))
        b = int(off.get("to", -1))
        words = item.get("text", "").split()

        if a >= end or b <= start or not words:
            continue

        raw = " ".join(words).strip()
        if raw.startswith("[") or raw.startswith("("):
            continue

        a = max(a, start)
        b = min(b, end)
        if b <= a:
            continue

        groups = [words[i:i+6] for i in range(0, len(words), 6)]
        for i, group in enumerate(groups):
            x = a + (b-a) * i / len(groups)
            y = a + (b-a) * (i+1) / len(groups)
            if y - x < 120:
                continue

            text = " ".join(group)
            text = re.sub(r"[{}\\]", "", text)
            lines.append(
                f"Dialogue: 0,{timestamp(x-start)},"
                f"{timestamp(y-start)},Reel,,0,0,0,,{text}"
            )

    path.write_text(header + "\n".join(lines) + "\n")
    return len(lines)

# Select all eligible candidates, without an arbitrary count.
selected = []
used = []

for c in sorted(candidates, key=lambda x: int(x.get("rank", 999999))):
    rank = int(c.get("rank", 0))
    a = int(c.get("start_ms", 0))
    b = int(c.get("end_ms", 0))
    duration = (b-a)/1000

    if rank in ALREADY_DONE:
        continue
    if duration < 8 or duration > 180:
        continue
    if a < 0 or b > 21350038 or b <= a:
        continue
    if c.get("known_routine") or c.get("speech_privacy_flags"):
        continue

    if any(overlaps(a,b,x,y) > .35*min(b-a,y-x)
           for x,y in previous + used):
        continue

    selected.append(c)
    used.append((a,b))

print(f"Eligible new candidates: {len(selected)}", flush=True)
print("Screen privacy requires review before publishing.", flush=True)

for idx, c in enumerate(selected, 1):
    rank = int(c["rank"])
    key = str(c.get("id") or f"rank-{rank}")
    duration = (int(c["end_ms"])-int(c["start_ms"]))/1000

    if key in completed:
        existing = OUT / completed[key]
        if existing.is_file() and existing.stat().st_size > 10000:
            print(f"SKIP completed: {existing.name}", flush=True)
            continue

    # Preserve space for the system and other work.
    free_gb = shutil.disk_usage(ROOT).free / (1024**3)
    if free_gb < 12:
        print("STOP: Less than 12 GiB available. Progress saved.")
        break

    caption = caption_name(c.get("title","Lacy highlight"), rank)
    filename = f"{caption}.mp4"
    output = OUT / filename

    # Handle filename collisions without overwriting other clips.
    if output.exists() and completed.get(key) != filename:
        filename = f"{caption} - clip {rank}.mp4"
        output = OUT / filename

    subtitle = OUT / f"caption_{rank:04}.ass"
    temp = OUT / f"rendering_{rank:04}.mp4"

    if output.is_file():
        probe = subprocess.run(
            ["ffprobe","-v","error",
             "-show_entries","format=duration",
             "-of","default=noprint_wrappers=1:nokey=1",
             str(output)],
            capture_output=True,text=True
        )
        try:
            valid = (probe.returncode == 0 and
                     abs(float(probe.stdout.strip())-duration) < 1)
        except ValueError:
            valid = False
        if valid:
            completed[key] = filename
            save_progress()
            print(f"RECOVERED: {filename}", flush=True)
            continue
        raise SystemExit(f"Existing file needs review: {output}")

    count = create_ass(c, subtitle)
    print(
        f"\n[{idx}/{len(selected)}] Rank {rank}: {caption}\n"
        f"Duration: {duration:.1f}s | Caption groups: {count}",
        flush=True
    )

    vf = (
        "scale=1080:1920:force_original_aspect_ratio=decrease,"
        "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,"
        "setsar=1,"
        f"ass={subtitle}"
    )

    cmd = [
        "ffmpeg","-hide_banner","-loglevel","error",
        "-stats","-y",
        "-ss",str(int(c["start_ms"])/1000),
        "-i",str(SOURCE),
        "-t",str(duration),
        "-vf",vf,
        "-c:v","libx264",
        "-preset","veryfast",
        "-crf","21",
        "-pix_fmt","yuv420p",
        "-c:a","aac",
        "-b:a","192k",
        "-movflags","+faststart",
        str(temp)
    ]

    try:
        subprocess.run(cmd, check=True)
        temp.replace(output)
        completed[key] = filename
        save_progress()
        print(f"SUCCESS: {filename}", flush=True)
    except subprocess.CalledProcessError:
        print(f"FAILED rank {rank}. Previous clips remain saved.")
        if temp.exists():
            temp.unlink()
        break

print(f"\nCompleted records: {len(completed)}")
print(f"Output folder: {OUT}")
