"""Assemble the editorial checkpoints without importing or running the exporter."""
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/captions"
RANKED = ROOT / "analysis/integration/ranked.json"
TRANSCRIPT = ROOT / "transcripts/full_transcript.json"
EXPORTER = ROOT / "scripts/export_remaining.py"

# Frozen selection rules from export_remaining.py for this render batch.
ALREADY_DONE = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13}
PREVIOUS = [(155000, 185000), (448000, 514100), (20604800, 20638400)]

# Editorial review flags keyed by position in the frozen, rank-ordered batch.
UNCLEAR = {
    56, 93, 98, 110, 113, 114, 117, 145, 152, 153, 155, 157, 163, 168,
    180, 183, 184, 186, 188, 193, 197, 200, 201, 202, 205, 208, 209, 213,
    214, 215, 221, 223, 225, 234, 242, 243, 244, 245, 250, 251, 253, 254,
    261, 262, 265, 275, 277, 280, 287, 294, 295, 298, 306, 307, 308, 312,
    316, 317, 320, 323, 326, 328, 332, 333, 334, 336, 337, 338, 339, 341,
    342, 344, 346, 348, 349, 350, 354, 356, 362, 363, 368, 374, 379, 380,
    381, 382, 383, 384, 385, 386, 387, 388, 389, 392, 393, 396, 397, 398,
    399, 400, 401, 403, 404,
}
REPETITION = {215, 382, 384, 396, 397, 399, 401, 403}
SENSITIVE_CONTEXT = {60, 118, 134, 149, 257, 258, 260, 263, 266, 273, 274,
                     301, 302, 312, 342, 367, 369}


def select(report):
    if isinstance(report, list):
        candidates = report
    else:
        candidates = next(
            value for value in report.values()
            if isinstance(value, list) and value and isinstance(value[0], dict)
            and {"rank", "start_ms", "score"} <= value[0].keys()
        )
    used = PREVIOUS.copy()
    for candidate in sorted(candidates, key=lambda c: int(c.get("rank", 999999))):
        rank = int(candidate.get("rank", 0))
        start = int(candidate.get("start_ms", 0))
        end = int(candidate.get("end_ms", 0))
        if rank in ALREADY_DONE or not 0 <= start < end <= 21350038:
            continue
        if not 8000 <= end - start <= 180000:
            continue
        if candidate.get("known_routine") or candidate.get("speech_privacy_flags"):
            continue
        if any(
            max(0, min(end, right) - max(start, left)) > 0.35 * min(end - start, right - left)
            for left, right in used
        ):
            continue
        used.append((start, end))
        yield candidate


def normalized(value):
    return unicodedata.normalize("NFKC", value).casefold()


def safe_filename(caption):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "", caption).strip(" .")
    if not stem or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", stem, re.I):
        raise ValueError(f"Invalid filename stem: {stem!r}")
    name = stem + ".mp4"
    if len(unicodedata.normalize("NFD", name).encode()) > 255:
        raise ValueError(f"Filename too long: {name!r}")
    return name


def editorial_rows():
    captions = []
    for path in sorted((OUT / "checkpoints").glob("*.txt")):
        first, last = map(int, path.stem.split("-"))
        lines = path.read_text(encoding="utf-8").splitlines()
        if first != len(captions) + 1 or len(lines) != last - first + 1:
            raise ValueError(f"Invalid or noncontiguous checkpoint: {path}")
        captions.extend(line.strip() for line in lines)
    return captions


def main():
    candidates = list(select(json.loads(RANKED.read_bytes())))
    speech = json.loads(TRANSCRIPT.read_bytes())["transcription"]
    segments = [
        {"index": index, "start_ms": item["absolute_offsets"]["from"],
         "end_ms": item["absolute_offsets"]["to"], "text": item["text"]}
        for index, item in enumerate(speech) if item["text"].strip()
    ]
    captions = editorial_rows()
    if len(candidates) != 406 or len(captions) != len(candidates):
        raise ValueError(f"Expected 406 matching candidates and captions, got {len(candidates)} and {len(captions)}")
    rows = []
    for position, (c, caption) in enumerate(zip(candidates, captions), 1):
        if not 40 <= len(caption) <= 95:
            raise ValueError(f"Caption {position}, rank {c['rank']}, has {len(caption)} characters: {caption!r}")
        evidence = [s for s in segments if s["start_ms"] < c["end_ms"] and s["end_ms"] > c["start_ms"]]
        flags = []
        if position in UNCLEAR or not evidence:
            flags.append("context_uncertain")
        if position in REPETITION:
            flags.append("possible_transcript_loop")
        if position in SENSITIVE_CONTEXT:
            flags.append("sensitive_or_unverified_context")
        rows.append({
            "rank": c["rank"],
            "candidate_id": str(c.get("id") or f"rank-{c['rank']}"),
            "start_ms": c["start_ms"], "end_ms": c["end_ms"],
            "start": c["start"], "end": c["end"],
            "original_title": c["title"], "caption": caption,
            "filename": safe_filename(caption),
            "review_flags": flags,
            "screen_privacy_review_pending": True,
            "transcript_evidence": evidence,
        })
    for field in ("rank", "candidate_id", "caption", "filename"):
        values = [normalized(str(row[field])) for row in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate {field}")
    for directory in ("first_batch", "next_batch"):
        existing = {normalized(path.name) for path in (ROOT / "clips" / directory).glob("*.mp4")}
        if existing.intersection(normalized(row["filename"]) for row in rows):
            raise ValueError(f"Caption filename already in {directory}")
    metadata = {
        "schema_version": 1,
        "scope": "All 406 eligible candidates for clips/all_remaining, including already completed entries in that directory.",
        "timestamp_basis": "Absolute source milliseconds. Evidence retains original segment boundaries and text, including segments crossing clip edges.",
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (RANKED, TRANSCRIPT, EXPORTER)
        },
        "summary": {
            "captions": len(rows),
            "caption_duplicates": 0,
            "filename_collisions": 0,
            "editorial_review_count": sum(bool(row["review_flags"]) for row in rows),
            "screen_privacy_review_pending_count": len(rows),
        },
        "clips": rows,
    }
    (OUT / "caption_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fields = ["rank", "candidate_id", "original_title", "caption", "filename",
              "review_flags", "screen_privacy_review_pending"]
    with (OUT / "caption_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "review_flags": ", ".join(row["review_flags"])})
    print(json.dumps(metadata["summary"]))


if __name__ == "__main__":
    main()
