"""Scan local video for signals that warrant audiovisual review."""

import argparse
from array import array
from bisect import bisect_left
from decimal import Decimal, ROUND_CEILING
import fcntl
import html
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

from .__main__ import clock, project_path, write_json
from .discovery import load_segments

STEP = 500
BLOCK = 120_000
HALO = 12_000
WIDTH, HEIGHT = 160, 90
PIXELS = WIDTH * HEIGHT
AUDIO_RATE = 8000
AUDIO_STEP = 100
SAMPLES = AUDIO_RATE * AUDIO_STEP // 1000
SCHEMA = 1


def seconds(ms):
    return f"{ms / 1000:.3f}"


def probe(source):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,width,height,start_time:format=duration", "-of", "json", str(source),
    ])
    info = json.loads(result)
    if not {"video", "audio"} <= {x["codec_type"] for x in info["streams"]}:
        raise ValueError("An audio stream and a video stream are required")
    return int((Decimal(info["format"]["duration"]) * 1000).to_integral_value(rounding=ROUND_CEILING))


def ffmpeg(source, start, hardware):
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-filter_threads", "1", "-threads", "4", "-hwaccel", hardware,
        "-ss", seconds(start), "-i", str(source),
    ]


def decode(source, start, end, hardware, directory):
    with TemporaryDirectory(prefix=".decode-", dir=directory) as scratch:
        pcm = Path(scratch) / "audio.pcm"
        duration = seconds(end - start)
        raw = subprocess.check_output(ffmpeg(source, start, hardware) + [
            "-map", "0:v:0", "-an", "-t", duration, "-vf",
            f"fps=2:start_time=0,scale={WIDTH}:{HEIGHT}:flags=area,format=gray",
            "-threads", "1", "-f", "rawvideo", "pipe:1",
            "-map", "0:a:0", "-vn", "-t", duration, "-ac", "1", "-af",
            f"aresample={AUDIO_RATE}:first_pts=0", "-f", "s16le", str(pcm),
        ])
        audio = array("h", pcm.read_bytes())
        if sys.byteorder != "little":
            audio.byteswap()
    span = end - start
    if len(raw) % PIXELS or abs(len(raw) // PIXELS - math.ceil(span / STEP)) > 1:
        raise ValueError(f"Unexpected video coverage near {clock(start)}")
    if abs(len(audio) - span * AUDIO_RATE / 1000) > SAMPLES:
        raise ValueError(f"Unexpected audio coverage near {clock(start)}")
    return raw, audio


def visual_metrics(raw):
    metrics = []
    previous = previous_histogram = None
    for offset in range(0, len(raw), PIXELS):
        frame = raw[offset:offset + PIXELS]
        histogram = [sum(frame.count(value) for value in range(low, low + 32))
                     for low in range(0, 256, 32)]
        motion = histogram_delta = 0.0
        if previous is not None:
            motion = sum(abs(a - b) for a, b in zip(previous, frame)) / PIXELS
            histogram_delta = sum(abs(a - b) for a, b in zip(histogram, previous_histogram)) / (2 * PIXELS)
        metrics.append((motion, histogram_delta))
        previous, previous_histogram = frame, histogram
    return metrics


def envelope(audio):
    levels = []
    for start in range(0, len(audio), SAMPLES):
        samples = audio[start:start + SAMPLES]
        rms = math.sqrt(sum(x * x for x in samples) / len(samples))
        levels.append(round(20 * math.log10(max(1, rms) / 32768), 2))
    return levels


def pulse_train(levels, baseline):
    """Repeated short amplitude peaks; speech, music and impacts can match."""
    peaks = [
        i for i in range(1, len(levels) - 1)
        if levels[i] >= max(-30, baseline + 5)
        and levels[i] - max(levels[i - 1], levels[i + 1]) >= 2.5
    ]
    return any(2 <= b - a <= 5 and 2 <= c - b <= 5
               for a, b, c in zip(peaks, peaks[1:], peaks[2:]))


def features(raw, audio, decode_start, core_start, core_end):
    visual, levels = visual_metrics(raw), envelope(audio)
    result = []
    for i, (difference, hist_delta) in enumerate(visual):
        at = decode_start + i * STEP
        if not core_start <= at < core_end:
            continue
        ai = i * STEP // AUDIO_STEP
        current = levels[ai:ai + STEP // AUDIO_STEP]
        if not current:
            raise ValueError(f"No aligned audio sample at {clock(at)}")
        baseline = statistics.median(levels[max(0, ai - 100):ai + 105])
        peak = max(current)
        local_motion = statistics.median(x[0] for x in visual[max(0, i - 20):i + 21])
        scene = difference >= 25 and hist_delta >= 0.20
        sudden_motion = difference >= max(11, local_motion * 2.1 + 3) and not scene
        burst = peak >= -24 and peak - baseline >= 9
        pulse = peak >= -28 and pulse_train(levels[max(0, ai - 5):ai + 10], baseline)
        unusual = difference >= max(19, local_motion * 3 + 5) and not scene
        loud = peak >= -14 and peak - baseline >= 14
        multi_signal = (scene or sudden_motion) and (burst or pulse)
        # Isolated cuts and ordinary activity stay in the timeline for inspection.
        priority = 3 if multi_signal else 2 if loud or unusual or (pulse and burst) else 0
        result.append({
            "at_ms": at, "frame_delta": round(difference, 2),
            "histogram_delta": round(hist_delta, 3), "motion_baseline": round(local_motion, 2),
            "audio_peak_dbfs": peak, "audio_baseline_dbfs": baseline,
            "scene_change": scene, "sudden_motion": sudden_motion, "audio_burst": burst,
            "repeated_audio_peaks": pulse, "unusual_motion": unusual, "priority": priority,
        })
    return result


SIGNALS = ("scene_change", "sudden_motion", "audio_burst", "repeated_audio_peaks", "unusual_motion")


def group_events(metrics):
    groups = []
    for row in metrics:
        if not row["priority"]:
            continue
        if (groups and row["at_ms"] - groups[-1][-1]["at_ms"] <= 2000
                and row["at_ms"] - groups[-1][0]["at_ms"] < 8000):
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


def contact_sheet(source, start, end, destination, hardware):
    if destination.exists() and destination.stat().st_size:
        return
    temporary = destination.with_suffix(".tmp.jpg")
    subprocess.run(ffmpeg(source, start, hardware) + [
        "-an", "-t", seconds(end - start), "-vf",
        "fps=1:start_time=0,scale=240:136:flags=area,tile=4x3:padding=2:margin=2",
        "-frames:v", "1", "-q:v", "4", str(temporary),
    ], check=True)
    temporary.replace(destination)


def attach_events(metrics, segments, ranked, source, end, output, hardware):
    speech = [s for s in segments if s.start_ms < s.end_ms and any(c.isalnum() for c in s.spoken)]
    starts = [s.start_ms for s in speech]
    events = []
    for group in group_events(metrics):
        peak = max(group, key=lambda row: (row["priority"], sum(row[s] for s in SIGNALS),
                                           row["audio_peak_dbfs"] - row["audio_baseline_dbfs"]))
        at = peak["at_ms"]
        preview_start = max(0, at - 5000)
        preview_end = min(end, preview_start + 12_000)
        destination = output / "previews" / f"at_{at:09d}_{preview_end:09d}.jpg"
        contact_sheet(source, preview_start, preview_end, destination, hardware)
        evidence = [
            {"segment": s.index, "start_ms": s.start_ms, "end_ms": s.end_ms, "text": s.text}
            for s in speech[:bisect_left(starts, preview_end)] if s.end_ms > preview_start
        ]
        events.append({
            "at_ms": at,
            "trigger_range_ms": [group[0]["at_ms"], min(end, group[-1]["at_ms"] + STEP)],
            "preview_range_ms": [preview_start, preview_end],
            "signals": [key for key in SIGNALS if any(row[key] for row in group)],
            "peak_evidence": peak,
            "transcript_context": evidence,
            "speech_cue_at_peak": any(s["start_ms"] <= at < s["end_ms"] for s in evidence),
            "ranked_matches_at_peak": [
                {"id": c["id"], "start_ms": c["start_ms"], "end_ms": c["end_ms"],
                 "transcript_score": c["score"]} for c in ranked if c["start_ms"] <= at < c["end_ms"]
            ],
            "preview": str(destination.relative_to(output)),
            "review_status": "unreviewed",
        })
    return events


def report(output, end, metrics, events):
    summary = {
        "scan_range_ms": [0, end],
        "sample_bins": len(metrics),
        "trigger_counts": {key: sum(row[key] for row in metrics) for key in SIGNALS},
        "review_events": len(events),
        "outside_ranked_at_peak": sum(not e["ranked_matches_at_peak"] for e in events),
        "no_speech_cue_at_peak": sum(not e["speech_cue_at_peak"] for e in events),
    }
    write_json(output / "events.json", events)
    write_json(output / "summary.json", summary)
    cards = []
    for event in sorted(events, key=lambda e: (-e["peak_evidence"]["priority"], e["at_ms"])):
        start, stop = map(clock, event["preview_range_ms"])
        path = event["preview"]
        signals = ", ".join(event["signals"]).replace("_", " ")
        matches = ", ".join(e["id"] for e in event["ranked_matches_at_peak"]) or "None at peak"
        transcript = html.escape("\n".join(c["text"] for c in event["transcript_context"]))
        cards.append(
            f'<article><h2>{clock(event["at_ms"])}</h2><p>{signals}</p>'
            f'<p>Ranked transcript matches: {matches}</p>'
            f'<a href="{path}"><img loading="lazy" alt="Contact sheet {start} to {stop}" src="{path}"></a>'
            f'<p>Preview {start}–{stop}, sampled at 1 fps in reading order.</p>'
            f'<details><summary>Nearby transcript</summary><pre>{transcript}</pre></details></article>'
        )
    (output / "report.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"'
        ' content="width=device-width"><title>Audiovisual review</title>'
        '<style>body{font:16px system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}'
        'img{width:100%}pre{white-space:pre-wrap}article{border-top:1px solid #aaa;margin:2rem 0}</style>'
        '<h1>Audiovisual review</h1>'
        f'<p>{len(events)} unreviewed events from 00:00:00.000 to {clock(end)}. '
        'Signals indicate where to look. Verify actions and reactions against playback.</p>'
        + "".join(cards), encoding="utf-8",
    )


def run(args, source, output):
    duration = probe(source)
    end = duration if args.all else args.seconds * 1000
    if not 0 < end <= duration or (end != duration and end % BLOCK):
        raise ValueError("Use a positive multiple of 120 seconds within the video, or --all")
    stat = source.stat()
    manifest = {"schema": SCHEMA, "source": str(source), "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "duration_ms": duration, "hardware": args.hardware}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Video or scanner configuration changed. Use a fresh output directory.")
    transcript = json.loads(project_path(args.transcript).read_bytes())
    transcript_duration, segments = load_segments(transcript)
    if transcript_duration != duration or project_path(transcript["source"]) != source:
        raise ValueError("The transcript must reference the scanned video and match its duration")
    ranked = json.loads(project_path(args.ranked).read_bytes())
    write_json(manifest_path, manifest)
    (output / "previews").mkdir(exist_ok=True)
    metrics = []
    for start in range(0, end, BLOCK):
        stop = min(end, start + BLOCK)
        checkpoint = output / f"block_{start // BLOCK:04d}.json"
        left, right = max(0, start - HALO), min(end, stop + HALO)
        if checkpoint.exists():
            cached = json.loads(checkpoint.read_text())
            if cached["core_ms"] == [start, stop] and cached["decode_ms"] == [left, right]:
                metrics.extend(cached["metrics"])
                print(f"Reused {clock(start)}–{clock(stop)}", flush=True)
                continue
        raw, audio = decode(source, left, right, args.hardware, output)
        rows = features(raw, audio, left, start, stop)
        if [row["at_ms"] for row in rows] != list(range(start, stop, STEP)) and not (
            stop == duration and [row["at_ms"] for row in rows] == list(range(start, stop, STEP))[:-1]
        ):
            raise ValueError(f"Unexpected sample grid in {clock(start)}–{clock(stop)}")
        write_json(checkpoint, {"core_ms": [start, stop], "decode_ms": [left, right], "metrics": rows})
        metrics.extend(rows)
        print(f"Scanned {clock(start)}–{clock(stop)}", flush=True)
    events = attach_events(metrics, segments, ranked, source, end, output, args.hardware)
    report(output, end, metrics, events)
    print(f"{len(metrics)} sample bins, {len(events)} events for review. {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--seconds", type=int)
    scope.add_argument("--all", action="store_true")
    parser.add_argument("--video", required=True)
    parser.add_argument("--transcript", default="transcripts/full_transcript.json")
    parser.add_argument("--ranked", required=True)
    parser.add_argument("--output", default="analysis/audiovisual")
    parser.add_argument("--hardware", choices=("none", "videotoolbox"), default="none")
    args = parser.parse_args()
    try:
        output = project_path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, project_path(args.video), output)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
