"""Run the local Clipper pipeline from one JSON configuration."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
TWITCH_VOD = re.compile(r"https://(?:www\.)?twitch\.tv/videos/[0-9]+")


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    fields = {"source", "model", "output", "cpu", "limit"}
    if not isinstance(config, dict) or set(config) - fields:
        raise ValueError("Expected a JSON object with source, model, output, cpu and limit settings")
    for key in ("source", "model", "output"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    cpu, limit = config.get("cpu", True), config.get("limit", 10)
    if type(cpu) is not bool or type(limit) is not int or limit < 1:
        raise ValueError("cpu must be a Boolean and limit must be a positive integer")

    def local(value):
        return (path.parent / Path(value).expanduser()).resolve()

    source = config["source"]
    if "://" in source and not TWITCH_VOD.fullmatch(source):
        raise ValueError("Use a local MP4 or https://www.twitch.tv/videos/ followed by the VOD ID")
    if not TWITCH_VOD.fullmatch(source):
        source = local(source)
        if source.suffix.lower() != ".mp4":
            raise ValueError("Local source must be an MP4")
    output = local(config["output"])
    if output == ROOT or any(output.is_relative_to(ROOT / name)
                             for name in (".git", "scripts", "highlights", "tests")):
        raise ValueError("Use a dedicated output folder")
    return source, local(config["model"]), output, cpu, limit


def download(url, output):
    marker = output / "vod-url.txt"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() != url:
        raise ValueError("Output belongs to another VOD. Choose a fresh output folder.")
    destination = output / "source.mp4"
    if destination.exists() and not marker.exists():
        raise ValueError("Existing source.mp4 has no matching VOD record")
    if not destination.exists():
        marker.write_text(url + "\n", encoding="utf-8")
        with TemporaryDirectory(prefix=".download-", dir=output) as folder:
            subprocess.run([
                "yt-dlp", "--ignore-config", "--no-playlist", "-f", "bv[ext=mp4]+ba[ext=m4a]/b[ext=mp4]",
                "--merge-output-format", "mp4", "-o", "source.%(ext)s", url,
            ], cwd=folder, check=True)
            (Path(folder) / "source.mp4").replace(destination)
    return destination


def pipeline(source, model, output, cpu, limit):
    if not model.is_file():
        raise ValueError(f"Whisper model missing at {model}")
    if isinstance(source, str):
        source = download(source, output)
    if not source.is_file():
        raise ValueError(f"MP4 missing at {source}")

    def run(*args):
        subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, check=True)

    transcripts = output / "transcripts"
    transcript = transcripts / "full_transcript.json"
    ranked = output / "discovery"
    scan = output / "audiovisual"
    fused = output / "integration"
    run("scripts/transcribe.py", "--all", "--video", source, "--model", model,
        "--output", transcripts, *(["--cpu"] if cpu else []))
    run("-m", "highlights", "--all", "--transcript", transcript, "--output", ranked)
    run("-m", "highlights.audiovisual", "--all", "--video", source, "--transcript", transcript,
        "--ranked", ranked / "ranked.json", "--output", scan)
    run("-m", "highlights.integration", "--transcript", transcript, "--scan", scan,
        "--ranked", ranked, "--output", fused)
    run("scripts/batch_reels.py", "--video", source, "--transcript", transcript,
        "--ranked", fused / "ranked.json", "--output", output / "clips", "--limit", limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "run"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        source, model, output, cpu, limit = load_config(args.config.expanduser().resolve(strict=True))
        if args.command == "validate":
            print("Configuration structure is valid.")
            return
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (output / ".pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pipeline(source, model, output, cpu, limit)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
