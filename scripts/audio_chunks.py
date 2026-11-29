"""Plan and extract sample-aligned audio windows from the livestream."""

import json
import subprocess
from decimal import Decimal

RATE = 16000
CHUNK_SAMPLES = 300 * RATE


def probe(path, entries, stream=None):
    command = ["ffprobe", "-v", "error"]
    if stream is not None:
        command += ["-select_streams", stream]
    command += ["-show_entries", entries, "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command, text=True))


def plan(source):
    info = probe(source, "format=start_time,duration:stream=start_time,duration", "a:0")
    duration = Decimal(info["format"]["duration"])
    origin = Decimal(info["format"]["start_time"])
    audio = info["streams"][0]
    audio_start = Decimal(audio["start_time"]) - origin
    audio_end = audio_start + Decimal(audio["duration"])
    if abs(audio_start) > Decimal("0.001") or abs(duration - audio_end) > Decimal("0.001"):
        raise ValueError(f"Audio covers {audio_start}–{audio_end}s of a {duration}s source")
    total = round(duration * RATE)
    if total <= 0:
        raise ValueError("Source has no positive duration")
    windows = [
        {"index": index, "start_sample": start, "end_sample": min(start + CHUNK_SAMPLES, total)}
        for index, start in enumerate(range(0, total, CHUNK_SAMPLES))
    ]
    return str(duration), windows


def validate_wav(path, window):
    info = probe(path, "stream=codec_name,channels,sample_rate,time_base,duration_ts", "a:0")
    stream = info["streams"][0]
    expected = window["end_sample"] - window["start_sample"]
    if (stream["codec_name"], stream["channels"], stream["sample_rate"], stream["time_base"]) != (
        "pcm_s16le", 1, str(RATE), f"1/{RATE}"
    ) or stream["duration_ts"] != expected:
        raise ValueError(f"Invalid WAV for chunk {window['index']}: expected {expected} samples, got {stream}")


def extract(source, path, window, log):
    start = Decimal(window["start_sample"]) / RATE
    count = window["end_sample"] - window["start_sample"]
    # The output trim counts samples after conversion, avoiding duration rounding.
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", str(start), "-i", str(source), "-map", "0:a:0",
        "-af", f"aresample={RATE},aformat=channel_layouts=mono,atrim=end_sample={count}",
        "-c:a", "pcm_s16le", str(path),
    ], stdout=log, stderr=log, check=True)
    validate_wav(path, window)
