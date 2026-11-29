"""Run with python3 -m highlights from the project root."""

import argparse
import csv
import fcntl
from hashlib import sha256
import html
import json
from pathlib import Path

from .discovery import analyze_window, load_segments, rank, windows
from .semantic import rerank

SCHEMA = 1


def project_path(value):
    return Path(value).expanduser().resolve()



def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def clock(ms):
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def export(output, candidates):
    write_json(output / "ranked.json", candidates)
    fields = ("id", "start_ms", "end_ms", "score", "category", "opening_hook",
              "setup", "payoff", "rationale", "supporting_transcript")
    with (output / "ranked.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for candidate in candidates:
            row = {key: candidate[key] for key in fields}
            row["setup"] = "\n".join(row["setup"])
            for key, value in row.items():
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    row[key] = "'" + value
            writer.writerow(row)
    escape = html.escape
    cards = []
    for candidate in candidates:
        start, end = (clock(candidate[key]) for key in ("start_ms", "end_ms"))
        cards.append(
            f"<article><h2>{start}–{end} · {candidate['score']:.2f}/10</h2>"
            f"<p>{escape(candidate['category'].replace('_', ' ').capitalize())}</p>"
            f"<p><strong>Hook</strong> {escape(candidate['opening_hook'])}</p>"
            f"<p><strong>Setup</strong> {escape(' '.join(candidate['setup']))}</p>"
            f"<p><strong>Payoff</strong> {escape(candidate['payoff'])}</p>"
            f"<p>{escape(candidate['rationale'])}</p>"
            f"<details><summary>Exact transcript</summary>"
            f"<pre>{escape(candidate['supporting_transcript'])}</pre></details></article>"
        )
    (output / "report.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width"><title>Highlight discovery</title>'
        '<style>body{font:1rem/1.55 system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem}'
        'article{border-top:1px solid #aaa;padding:1rem 0}pre{white-space:pre-wrap}</style>'
        f"<h1>Highlight discovery</h1><p>{len(candidates)} candidates. Scores are estimates. "
        "Review transcript context and verify against the video before editing.</p>"
        + "".join(cards), encoding="utf-8",
    )


def run(args, output):
    source = project_path(args.transcript).read_bytes()
    duration, segments = load_segments(json.loads(source))
    size, overlap, maximum = (n * 1000 for n in (
        args.window_seconds, args.overlap_seconds, args.max_clip_seconds
    ))
    if not 8000 <= maximum <= overlap or not 0 <= args.threshold <= 10:
        raise ValueError("Require 8 seconds ≤ max clip ≤ overlap and threshold between 0 and 10")
    plan = list(windows(duration, size, overlap))
    if args.window is not None:
        if not 0 <= args.window < len(plan):
            raise ValueError(f"Window must be between 0 and {len(plan) - 1}")
        plan = [plan[args.window]]
    manifest = {
        "schema": SCHEMA,
        "transcript_sha256": sha256(source).hexdigest(),
        "duration_ms": duration,
        "window_ms": size,
        "overlap_ms": overlap,
        "max_clip_ms": maximum,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Output checkpoint settings changed. Use a new output directory.")
    write_json(manifest_path, manifest)
    all_candidates = {}
    for window in plan:
        destination = output / f"window_{window.index:04}.json"
        if destination.exists():
            checkpoint = json.loads(destination.read_text(encoding="utf-8"))
        else:
            checkpoint = {
                "window": vars(window),
                "candidates": analyze_window(window, segments, maximum),
            }
            write_json(destination, checkpoint)
        for candidate in checkpoint["candidates"]:
            prior = all_candidates.get(candidate["id"])
            if prior is None or candidate["score"] > prior["score"]:
                all_candidates[candidate["id"]] = candidate
    candidates = list(all_candidates.values())
    write_json(output / "local_candidates.json", candidates)
    if args.provider != "none":
        candidates = rerank(args, candidates, output, manifest, write_json)
    ranked = rank(candidates, args.threshold)
    export(output, ranked)
    print(f"{len(plan)} window(s), {len(candidates)} preliminary candidates, {len(ranked)} ranked. {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", default="transcripts/full_transcript.json")
    parser.add_argument("--output", required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--window", type=int, help="Zero-based window index")
    scope.add_argument("--all", action="store_true", help="Analyze every window")
    parser.add_argument("--window-seconds", type=int, default=600)
    parser.add_argument("--overlap-seconds", type=int, default=90)
    parser.add_argument("--max-clip-seconds", type=int, default=90)
    parser.add_argument("--threshold", type=float, default=5.8)
    parser.add_argument("--provider", choices=("none", "local", "external"), default="none")
    parser.add_argument("--endpoint", help="OpenAI-compatible chat completions endpoint")
    parser.add_argument("--model")
    parser.add_argument("--input-per-million", help="USD per million input tokens")
    parser.add_argument("--output-per-million", help="USD per million output tokens")
    parser.add_argument("--budget", help="Maximum estimated USD for this paid batch")
    parser.add_argument("--approve-paid", action="store_true")
    args = parser.parse_args()
    try:
        output = project_path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, output)
    except (ValueError, OSError, ArithmeticError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
