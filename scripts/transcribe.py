#!/usr/bin/env python3
"""Run the local Whisper pipeline, with one durable checkpoint per chunk."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from audio_chunks import RATE, extract, plan, validate_wav


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def identity(path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk_name(index):
    return f"chunk_{index:03d}"


def timestamp(ms):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{fraction:03d}"


def read_segments(path, window):
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["result"]["language"] != "en" or not isinstance(result["transcription"], list):
        raise ValueError(f"Invalid English Whisper JSON in {path}")
    start_ms = window["start_sample"] * 1000 // RATE
    duration = (window["end_sample"] - window["start_sample"]) * 1000 / RATE
    segments = []
    for item in result["transcription"]:
        begin, end = (item["offsets"][key] for key in ("from", "to"))
        # Whisper timestamps have 20 ms resolution. Preserve slight end rounding.
        if not (type(begin) is int and type(end) is int and 0 <= begin <= end <= duration + 20):
            raise ValueError(f"Whisper segment outside its audio window in {path}: {begin}–{end}")
        if not isinstance(item["text"], str) or any(
            item["timestamps"][key] != timestamp(offset)
            for key, offset in (("from", begin), ("to", end))
        ):
            raise ValueError(f"Invalid text or timestamp in {path}")
        absolute = {"from": start_ms + begin, "to": start_ms + end}
        segments.append({
            "chunk_index": window["index"],
            **item,
            "absolute_offsets": absolute,
            "absolute_timestamps": {key: timestamp(value) for key, value in absolute.items()},
        })
    return segments


def checkpoint(manifest, completed):
    # Check coverage using WAV windows. Gaps between speech cues can be silence.
    segments = []
    coverage = []
    cursor = 0
    for window in manifest["chunks"]:
        index = window["index"]
        start, end = window["start_sample"], window["end_sample"]
        if start != cursor or end <= start:
            raise ValueError(f"Missing or overlapping audio coverage at chunk {index}")
        cursor = end
        coverage.append({**window, "status": "completed" if index in completed else manifest["progress"].get(str(index), {}).get("status", "pending")})
        segments.extend(completed.get(index, []))
    overlaps = []
    latest = None
    for index, segment in sorted(enumerate(segments), key=lambda pair: pair[1]["absolute_offsets"]["from"]):
        offsets = segment["absolute_offsets"]
        if latest is not None and offsets["from"] < min(latest[1], offsets["to"]):
            overlaps.append({"segments": [latest[0], index], "overlap_ms": min(latest[1], offsets["to"]) - offsets["from"]})
        if latest is None or offsets["to"] > latest[1]:
            latest = (index, offsets["to"])
    if overlaps:
        logging.warning("Detected %s overlapping Whisper timestamps; see merged JSON", len(overlaps))
    expected_samples = round(Decimal(manifest["source_duration_seconds"]) * RATE)
    if cursor != expected_samples:
        raise ValueError(f"Audio coverage ends at sample {cursor}, expected {expected_samples}")
    complete = len(completed) == len(coverage)
    if not complete and manifest.get("full_transcript_generated"):
        for suffix in ("json", "txt"):
            (OUTPUT / f"full_transcript.{suffix}").unlink(missing_ok=True)
        manifest["full_transcript_generated"] = False
    if complete:
        manifest["full_transcript_generated"] = True
    manifest["updated_at"] = now()
    write_json(MANIFEST, manifest)
    merged = {
        "source": manifest["source"]["path"],
        "source_duration_seconds": manifest["source_duration_seconds"],
        "audio_sample_rate": RATE,
        "complete": complete,
        "coverage": coverage,
        "speech_timestamp_overlaps": overlaps,
        "transcription": segments,
    }
    transcript = "".join(
        f"[{item['absolute_timestamps']['from']} --> {item['absolute_timestamps']['to']}]"
        f" {item['text']}\n" for item in segments
    )
    for name in (["partial_transcript", "full_transcript"] if complete else ["partial_transcript"]):
        write_json(OUTPUT / f"{name}.json", merged)
        atomic_write(OUTPUT / f"{name}.txt", transcript)


def process(window, log_path, cpu):
    name = chunk_name(window["index"])
    wav = AUDIO / f"{name}.wav"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] Processing {name}\n")
        log.flush()
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=AUDIO) as folder:
            temporary_wav = Path(folder) / wav.name
            extract(SOURCE, temporary_wav, window, log)
            temporary_wav.replace(wav)
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=RAW) as folder:
            prefix = Path(folder) / name
            command = [
                "whisper-cli", "-m", str(MODEL), "-f", str(wav), "-l", "en",
                "-p", "1", "-oj", "-otxt", "-of", str(prefix),
            ]
            if cpu:
                command.append("-ng")
            subprocess.run(command, stdout=log, stderr=log, check=True)
            json_path, txt_path = prefix.with_suffix(".json"), prefix.with_suffix(".txt")
            segments = read_segments(json_path, window)
            if segments and not txt_path.read_text(encoding="utf-8").strip():
                raise ValueError("Whisper TXT is empty despite JSON speech segments")
            hashes = {}
            for path in (json_path, txt_path):
                hashes[path.suffix] = digest(path)
                path.replace(RAW / path.name)
    return segments, hashes


def run(index, cpu):
    duration, windows = plan(SOURCE)
    if index is not None and not 0 <= index < len(windows):
        raise ValueError(f"Chunk index must be in 0–{len(windows) - 1}")
    configuration = {
        "version": 1, "source": identity(SOURCE), "model": identity(MODEL),
        "source_duration_seconds": duration, "chunks": windows,
    }
    manifest = {"created_at": now(), **configuration, "progress": {}}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in configuration.items()):
            raise ValueError(f"{MANIFEST} belongs to a different source, model, or chunk plan")
    progress = manifest["progress"]
    completed = {}
    for window in windows:
        number = window["index"]
        record = progress.get(str(number), {})
        if record.get("status") == "running":
            record.update(status="failed", ended_at=now(), error="Previous run interrupted before commit")
            logging.warning("Recovering interrupted chunk %03d", number)
        if record.get("status") != "completed":
            continue
        name = chunk_name(number)
        try:
            for suffix in (".json", ".txt"):
                if digest(RAW / f"{name}{suffix}") != record["sha256"][suffix]:
                    raise ValueError(f"Checksum mismatch for {name}{suffix}")
            validate_wav(AUDIO / f"{name}.wav", window)
            completed[number] = read_segments(RAW / f"{name}.json", window)
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
            record.update(status="failed", ended_at=now(), error=str(error))
            logging.exception("Could not verify chunk %03d; it is eligible for retry", number)
    checkpoint(manifest, completed)
    failed = False
    for window in windows if index is None else [windows[index]]:
        number = window["index"]
        if number in completed:
            print(f"Chunk {number:03d} already complete ({len(completed)}/{len(windows)} verified)", flush=True)
            continue
        log_path = RAW / f"{chunk_name(number)}.log"
        key = str(number)
        record = {
            "status": "running", "started_at": now(), "log": str(log_path.relative_to(OUTPUT)),
            "backend_requested": "cpu" if cpu else "gpu",
            "attempts": progress.get(key, {}).get("attempts", 0) + 1,
        }
        progress[key] = record
        write_json(MANIFEST, manifest)
        started = time.monotonic()
        print(f"Processing chunk {number:03d} ({len(completed)}/{len(windows)} complete)", flush=True)
        try:
            segments, hashes = process(window, log_path, cpu)
        except (Exception, KeyboardInterrupt) as error:
            elapsed = time.monotonic() - started
            record.update(status="failed", ended_at=now(), elapsed_seconds=elapsed,
                          error=str(error) or type(error).__name__)
            logging.exception("Chunk %03d failed after %.1fs. Tool log: %s", number, elapsed, log_path)
            checkpoint(manifest, completed)
            if isinstance(error, KeyboardInterrupt):
                return 130
            failed = True
            continue
        elapsed = time.monotonic() - started
        audio_seconds = (window["end_sample"] - window["start_sample"]) / RATE
        speed = audio_seconds / elapsed
        record.update(status="completed", ended_at=now(), elapsed_seconds=elapsed,
                      speed_realtime=speed, sha256=hashes)
        completed[number] = segments
        checkpoint(manifest, completed)
        print(f"Chunk {number:03d} complete ({len(completed)}/{len(windows)}) "
              f"in {elapsed:.1f}s at {speed:.2f}× real time", flush=True)
    return int(failed)


def main():
    global SOURCE, MODEL, OUTPUT, RAW, AUDIO, MANIFEST
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--chunk", type=int, help="process only this zero-based chunk")
    mode.add_argument("--all", action="store_true", help="process all unfinished chunks sequentially")
    parser.add_argument("--cpu", action="store_true", help="disable GPU acceleration explicitly")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    SOURCE, MODEL, OUTPUT = (path.expanduser().resolve() for path in (
        options.video, options.model, options.output))
    if not SOURCE.is_file() or not MODEL.is_file():
        parser.error("--video and --model must be existing files")
    RAW, AUDIO, MANIFEST = OUTPUT / "chunks", OUTPUT / "audio", OUTPUT / "progress.json"
    for directory in (AUDIO, RAW):
        directory.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".transcribe.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another transcription run is active.\n")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(OUTPUT / "pipeline.log"), logging.StreamHandler()],
        )
        try:
            return run(options.chunk, options.cpu)
        except Exception:
            logging.exception("Pipeline stopped")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
