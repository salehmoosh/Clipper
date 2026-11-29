"""Fuse completed transcript and audiovisual artifacts without decoding media."""

import argparse
from bisect import bisect_left
import csv
from dataclasses import asdict
import fcntl
from hashlib import sha256
from html import escape
import json
import os
import re
from tempfile import NamedTemporaryFile

from .__main__ import clock, project_path
from .audiovisual import STEP, probe
from subprocess import CalledProcessError
from .discovery import (
    CUES, DEPENDENT, HOOK, INCOMPLETE, PRIVACY, REACTION, RESET, RESOLUTION,
    WORD, load_segments,
)

VISUAL = {"scene_change", "sudden_motion", "unusual_motion"}
WEIGHTS = dict(hook=2, surprise=1, humor=1, emotional_engagement=1, narrative_clarity=2,
               payoff=3, visual_interest=1, originality=1)
SENSITIVE = {
    "possible spoken digits": PRIVACY,
    "possible contact details": re.compile(
        r"\b(?:phone number|cell number|home address|email address|zip code|voicemail|"
        r"leave (?:a|your) message|(?:leak|dox)\w*.{0,25}\bnumber)\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I),
    "possible credentials or financial identifiers": re.compile(
        r"\b(?:password|passcode|verification code|security code|credit card number|"
        r"social security|account number|routing number|api key)\b", re.I),
    "possible spelled-out digits": re.compile(
        r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)[ ,.-]+){5,}"
        r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b", re.I),
}
LIMITS = [
    "Automated dialogue scores use wording and timing cues. Adjacent turns can be unrelated and transcript errors can change the meaning.",
    "Motion, frame changes and audio peaks can reflect camera movement, overlays or noise. They do not establish laughter, emotion or audience response.",
    "Visual evidence comes from the scan and generated contact sheets. Screen exposure requires footage review. Contact sheets can miss brief exposures.",
    "Speech privacy checks match patterns and may flag benign discussion or miss misheard, untranscribed or unusually phrased details.",
    "Trigger ranges have 500 ms sampling resolution. Dialogue bounds and quote strings come from the original transcript and need playback verification before cutting.",
]


def overlap(left, right):
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def bounds(row):
    return row["start_ms"], row["end_ms"]


def privacy_hits(speech):
    hits = []
    tail = ""
    previous_end = -1
    for segment in speech:
        if segment.start_ms - previous_end > 1800:
            tail = ""
        # Check neighboring fragments too, so a number broken across subtitle lines can match.
        line = segment.spoken
        joined = tail + line
        labels = [label for label, pattern in SENSITIVE.items()
                  if any(match.end() > len(tail) for match in pattern.finditer(joined))]
        if labels:
            hits.append({"segment": segment.index, "start_ms": segment.start_ms,
                         "end_ms": segment.end_ms, "flags": labels})
        tail = (tail + line + " ")[-120:]
        previous_end = segment.end_ms
    return hits


def write(path, emit):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            delete=False) as temporary:
        try:
            emit(temporary)
            temporary.flush()
            os.replace(temporary.name, path)
        finally:
            if os.path.exists(temporary.name):
                os.unlink(temporary.name)


def save_json(path, value):
    write(path, lambda stream: json.dump(value, stream, ensure_ascii=False, indent=2))


def validate_event(event, segments, duration):
    start, end = event["trigger_range_ms"]
    at = event["at_ms"]
    if (not 0 <= start <= at < end <= duration or at % STEP or start % STEP
            or (end % STEP and end != duration)
            or event["peak_evidence"]["at_ms"] != at):
        raise ValueError(f"Invalid audiovisual trigger timing at {at}")
    for row in event["transcript_context"]:
        segment = segments[row["segment"]]
        if (*bounds(row), row["text"]) != (segment.start_ms, segment.end_ms, segment.text):
            raise ValueError(f"Audiovisual transcript mismatch at {at}")


def duplicate(candidate, existing):
    if candidate["id"] == existing["id"]:
        return True
    shared = overlap(bounds(candidate), bounds(existing))
    if not shared:
        return False
    lengths = [row["end_ms"] - row["start_ms"] for row in (candidate, existing)]
    left, right = candidate["beats"], existing["beats"]
    if shared / (sum(lengths) - shared) >= .78:
        return True
    if (left.get("hook") is not None and left["hook"] == right.get("hook")
            and shared / max(lengths) >= .5):
        return True
    if left.get("closing") is not None and left["closing"] == right.get("closing"):
        return True
    # A generic scene around an already-selected exchange adds no new editorial beat.
    if candidate["origins"] == ["audiovisual scene"]:
        return shared / min(lengths) >= .8
    return False


def build(data, transcript, scan, sample_end=None):
    document, _, summary, events, _, prior, local = data
    duration, segments = load_segments(document)
    end = min(duration, sample_end) if sample_end else duration
    speech = [s for s in segments if s.start_ms < s.end_ms <= end and WORD.search(s.spoken)]
    starts = [s.start_ms for s in speech]
    by_peak = {}
    for event in events:
        validate_event(event, segments, duration)
        at = event["at_ms"]
        if at in by_peak:
            raise ValueError(f"Duplicate input event peak {at}")
        trigger = event["trigger_range_ms"]
        context = [s.index for s in speech[:bisect_left(starts, trigger[1])] if s.end_ms > trigger[0]]
        by_peak[at] = {key: event[key] for key in (
            "at_ms", "trigger_range_ms", "preview_range_ms", "signals", "peak_evidence", "preview")}
        by_peak[at]["transcript_segments"] = context
        by_peak[at]["existing_ranked_ids"] = [row["id"] for row in prior if overlap(bounds(row), trigger)]
    active = [event for event in by_peak.values() if event["trigger_range_ms"][1] <= end]
    event_starts = [event["trigger_range_ms"][0] for event in active]
    if event_starts != sorted(event_starts) or len(events) != summary["review_events"]:
        raise ValueError("Event order or count differs from the scan summary")

    hits = privacy_hits(speech)
    hits_by_segment = {row["segment"]: row for row in hits}
    candidates = {}

    def add(start, stop, origin, seed=None, group=()):
        if not 0 <= start < stop <= end:
            return
        key = (start, stop)
        if key in candidates:
            row = candidates[key]
            row["origins"] = sorted(set(row["origins"]) | {origin})
            row["source_candidate_ids"] = sorted(set(row["source_candidate_ids"]) |
                                                 ({seed["id"]} if seed else set()))
            return
        lines = [s for s in speech[:bisect_left(starts, stop)] if s.start_ms >= start and s.end_ms <= stop]
        linked = [event for event in active[:bisect_left(event_starts, stop)]
                  if overlap(key, event["trigger_range_ms"])]
        visual = [e for e in linked if VISUAL.intersection(e["signals"])]
        raw = " ".join(s.spoken for s in lines)
        reaction = next((s for s in lines[1:] if REACTION.search(s.spoken)), None)
        anchor = next((s for s in lines if HOOK.search(s.spoken)), None)
        closing = lines[-1] if lines and not INCOMPLETE.search(lines[-1].spoken) else None
        turn = next((s for s in lines[1:-1] if CUES["surprise"].search(s.spoken)), None)
        if seed:
            anchor, closing = segments[seed["opening_segment"]], segments[seed["payoff_segment"]]
        title = "Dialogue and audiovisual cues" if lines else "Unverified audiovisual activity"
        if not linked:
            title = "Transcript cue"
        spoken = {
            "hook": 6 if anchor else 2,
            "surprise": min(6, len(set(CUES["surprise"].findall(raw.lower()))) * 2),
            "humor": min(6, len(set(CUES["humor"].findall(raw.lower()))) * 2),
            "emotional_engagement": min(6, len(set(CUES["emotional_intensity"].findall(raw.lower()))) * 2),
            "narrative_clarity": (3 + (2 if not DEPENDENT.search(lines[0].spoken) else 0)
                                  + bool(closing)) if lines else 0,
            "payoff": (6 if RESOLUTION.search(closing.spoken) else 4 if REACTION.search(closing.spoken)
                       else 2) if closing else 0,
            "originality": min(6, len(set(WORD.findall(raw.lower()))) // 9),
        }
        if seed:
            prior_scores = seed.get("semantic", {}).get("scores") or seed["local_scores"]
            for target, source in {"hook": "hook_strength", "surprise": "surprise", "humor": "humor",
                                   "emotional_engagement": "emotional_intensity", "narrative_clarity": "clarity",
                                   "payoff": "payoff", "originality": "originality"}.items():
                spoken[target] = prior_scores[source]
        signals = {signal for event in visual for signal in event["signals"] if signal in VISUAL}
        scores = {**spoken, "visual_interest": min(5, 2 + len(signals)) if signals else None}
        known_weights = sum(WEIGHTS[key] for key, value in scores.items() if value is not None)
        score = round(sum(value * WEIGHTS[key] for key, value in scores.items() if value is not None)
                      / known_weights, 2)
        if not lines:
            score = round((scores["visual_interest"] or 1) * .4, 2)
        flags = [hits_by_segment[s.index] for s in lines if s.index in hits_by_segment]
        related = [row for row in prior if overlap(key, bounds(row))]
        # Track substantive overlap independently from incidental boundary contact.
        outside = not any(overlap(key, bounds(row)) >= min(stop - start, row["end_ms"] - row["start_ms"]) * .5
                          for row in related)
        uncertainty = ["Screen exposure pending source review."]
        uncertainty.append("Automated cues only. Verify the topic, setup, reaction and payoff in playback.")
        if visual:
            uncertainty.append("Unreviewed visual changes may be reframing, overlays or routine action.")
        if flags:
            uncertainty.append("Possible sensitive speech. Review privately before selecting any excerpt.")
        if not linked:
            uncertainty.append("No intersecting audiovisual triggers.")
        if not lines:
            uncertainty.append("No whole speech segment in range. Content and action are unverified.")
        candidates[key] = {
            "id": f"{start}-{stop}", "title": title, "start_ms": start, "end_ms": stop,
            "start": clock(start), "end": clock(stop), "score": score, "scores": scores,
            "confidence": "exploratory",
            "score_basis": "automated cues",
            "origins": [origin], "source_candidate_ids": [seed["id"]] if seed else [],
            "existing_ranked_ids": [row["id"] for row in related], "outside_existing_ranked": outside,
            "beats": {"setup": lines[0].index if lines else None, "hook": anchor.index if anchor else None,
                      "turn": turn.index if turn else None, "reaction_cue": reaction.index if reaction else None,
                      "closing": closing.index if closing else None},
            "transcript": [asdict(s) for s in lines], "event_peaks_ms": [e["at_ms"] for e in linked],
            "scene_seed_peaks_ms": [e["at_ms"] for e in group], "uncertainty": uncertainty,
            "speech_privacy_flags": flags, "screen_privacy": "pending playback check",
        }

    for origin, rows in (("existing ranked", prior), ("transcript candidate", local)):
        for row in rows:
            for evidence in row["evidence"]:
                if evidence != asdict(segments[evidence["index"]]):
                    raise ValueError(f"Transcript evidence mismatch in {row['id']}")
            if bounds(row) != (row["evidence"][0]["start_ms"], row["evidence"][-1]["end_ms"]):
                raise ValueError(f"Candidate range mismatch in {row['id']}")
            add(*bounds(row), origin, seed=row)

    # Associate triggers with dialogue runs, splitting at silence and explicit topic resets.
    runs = []
    for segment in speech:
        if not runs or segment.start_ms - runs[-1][-1].end_ms > 4200 or RESET.search(segment.spoken):
            runs.append([])
        runs[-1].append(segment)
    run_starts = [run[0].start_ms for run in runs]
    groups = []
    for event in active:
        start, stop = event["trigger_range_ms"]
        run_index = bisect_left(run_starts, event["at_ms"] + 1) - 1
        if run_index >= 0 and event["at_ms"] >= runs[run_index][-1].end_ms:
            run_index = -1
        if (groups and run_index == groups[-1][0]
                and start - groups[-1][1][-1]["trigger_range_ms"][1] <= (8500 if run_index >= 0 else 2500)):
            groups[-1][1].append(event)
        else:
            groups.append((run_index, [event]))
    for run_index, group in groups:
        start, stop = group[0]["trigger_range_ms"][0], group[-1]["trigger_range_ms"][1]
        lines = runs[run_index] if run_index >= 0 else []
        inside = [i for i, s in enumerate(lines) if s.start_ms < stop and s.end_ms > start]
        if inside:
            first, last = inside[0], inside[-1]
            # Extend through unfinished utterances, or include an adjacent setup or reply.
            if first and lines[first].start_ms - lines[first - 1].end_ms <= 2200:
                first -= 1
            if last + 1 < len(lines) and lines[last + 1].start_ms - lines[last].end_ms <= 2200:
                last += 1
            while last + 1 < len(lines) and INCOMPLETE.search(lines[last].spoken):
                last += 1
            start = min(start, lines[first].start_ms)
            stop = max(stop, lines[last].end_ms)
        if inside or any(VISUAL.intersection(event["signals"]) for event in group):
            add(start, stop, "audiovisual scene", group=group)

    selected = []
    duplicates = []
    for row in sorted(candidates.values(), key=lambda c: (
            "existing ranked" not in c["origins"],
            "transcript candidate" not in c["origins"], -c["score"], c["start_ms"], c["end_ms"])):
        match = next((existing for existing in selected if duplicate(row, existing)), None)
        if match:
            duplicates.append({"id": row["id"], "kept_id": match["id"], "origins": row["origins"],
                               "source_candidate_ids": row["source_candidate_ids"]})
        else:
            selected.append(row)
    selected.sort(key=lambda row: (-row["score"], row["start_ms"], row["end_ms"]))
    for rank, row in enumerate(selected, 1):
        row["rank"] = rank

    return {"source_video": document["source"], "transcript_source": str(transcript),
            "previews_relative_to": str(scan), "range_ms": [0, end], "sample_bins_in_source_scan": summary["sample_bins"],
            "events_in_range": len(active), "events": active, "speech_privacy_hits": hits,
            "candidates": selected, "suppressed_duplicates": duplicates, "limitations": LIMITS,
            "score_weights": WEIGHTS}


def export(output, result):
    rows = result["candidates"]
    events = {e["at_ms"]: e for e in result["events"]}
    counts = {
        "total": len(rows), "high_priority": sum(c["confidence"] == "high" for c in rows),
        "exploratory": sum(c["confidence"] == "exploratory" for c in rows),
        "outside_existing_ranked": sum(c["outside_existing_ranked"] for c in rows),
        "outside_high_priority": sum(c["confidence"] == "high" and c["outside_existing_ranked"] for c in rows),
        "possible_sensitive_speech_candidates": sum(bool(c["speech_privacy_flags"]) for c in rows),
        "suppressed_near_duplicates": len(result["suppressed_duplicates"]),
    }
    result["counts"] = counts
    checks = ["Inspect the entire source interval for phone screens, notifications, chat, addresses, "
              "credentials, documents and other identifying information."]
    covered = {peak for row in rows for peak in row["event_peaks_ms"]}
    queue = {
        "instructions": checks + ["Review flagged speech privately and verify both cut boundaries.",
                                  "Use contact sheets to triage before checking continuous playback."],
        "clips": [
            {**{key: c[key] for key in ("id", "rank", "title", "start_ms", "end_ms", "start", "end",
                                       "confidence", "speech_privacy_flags", "uncertainty")},
             "review": ["screen privacy", "cut boundaries and audio"] +
                       (["possible sensitive speech"] if c["speech_privacy_flags"] else []) +
                       (["confirm visual action and editorial relevance"] if c["event_peaks_ms"] else []),
             "previews": [events[p]["preview"] for p in c["event_peaks_ms"]]}
            for c in sorted(rows, key=lambda row: (not row["speech_privacy_flags"], row["rank"]))
        ],
        "speech_flags_across_scan": result["speech_privacy_hits"],
        "uncovered_events": [e for p, e in events.items() if p not in covered],
    }
    save_json(output / "ranked.json", result)
    save_json(output / "review_queue.json", queue)

    def evidence(row):
        return [events[p] for p in row["event_peaks_ms"]]

    def write_csv(stream):
        fields = ["rank", "id", "title", "start_ms", "end_ms", "start", "end", "confidence", "score",
                  "score_basis", *WEIGHTS, "origins", "source_candidate_ids", "existing_ranked_ids",
                  "outside_existing_ranked", "beats", "transcript", "events", "uncertainty",
                  "speech_privacy_flags", "screen_privacy"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            record = {**row, **row["scores"], "events": evidence(row)}
            writer.writerow({key: json.dumps(record[key], ensure_ascii=False)
                             if isinstance(record[key], (list, dict)) else record[key] for key in fields})

    def write_html(stream):
        stream.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Clipper highlight shortlist</title>
<style>body{font:16px/1.55 system-ui,sans-serif;margin:3rem auto;padding:0 1rem;max-width:86rem;color:#18262e}
article{border-top:1px solid #b8c4c9;padding:1rem 0}h2{font-size:1.2rem;margin:.2rem 0}
summary{cursor:pointer}pre{white-space:pre-wrap;background:#f1f5f6;padding:.8rem}
a{color:#145581} .flag{color:#9b321c} small{font-size:.85rem}</style>
<h1>Clipper highlight shortlist</h1><p><a href="ranked.csv">CSV</a> · <a href="ranked.json">JSON</a> ·
<a href="review_queue.json">Review queue</a></p>""")
        stream.write(f"<p>{counts['total']} candidates · {counts['high_priority']} high priority · "
                     f"{counts['exploratory']} exploratory · {counts['outside_existing_ranked']} outside prior rankings</p>")
        stream.write("<details><summary>Scoring and limitations</summary><ul>")
        for limitation in LIMITS:
            stream.write(f"<li>{escape(limitation)}</li>")
        stream.write("</ul></details>")
        for row in rows:
            stream.write(f"<article><h2>{row['rank']}. {escape(row['title'])}</h2>"
                         f"<p>{row['start']} → {row['end']} · {row['score']}/10 · {row['confidence']} · "
                         f"{escape(row['score_basis'])}</p>")
            if row["speech_privacy_flags"]:
                stream.write('<p class="flag">Possible sensitive speech. Review privately.</p>')
            stream.write("<small>" + escape(" · ".join(
                f"{key.replace('_', ' ')} {value if value is not None else 'unknown'}"
                for key, value in row["scores"].items())) + "</small>")
            stream.write("<details><summary>Transcript, events and review notes</summary><p>" +
                         escape(" ".join(row["uncertainty"])) + "</p>")
            labels = {index: [role for role, value in row["beats"].items() if value == index]
                      for index in row["beats"].values() if index is not None}
            if row["transcript"]:
                stream.write("<pre>" + "\n".join(
                    escape(f"{clock(s['start_ms'])} {', '.join(labels.get(s['index'], []))} |{s['text']}")
                    for s in row["transcript"]) + "</pre>")
            for event in evidence(row):
                # Relative links preserve the existing frame evidence without copying it.
                preview = os.path.relpath(project_path(result["previews_relative_to"]) / event["preview"], output)
                stream.write(f'<p><a href="{escape(preview, quote=True)}">{clock(event["at_ms"])}</a> '
                             f'{escape(", ".join(event["signals"]))}')
                stream.write("</p>")
            stream.write("</details></article>")

    write(output / "ranked.csv", write_csv)
    write(output / "report.html", write_html)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--scan", required=True)
    parser.add_argument("--ranked", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-end-ms", type=int)
    args = parser.parse_args()
    if args.sample_end_ms is not None and args.sample_end_ms <= 0:
        parser.error("--sample-end-ms must be positive")
    output = project_path(args.output)
    transcript = project_path(args.transcript)
    scan = project_path(args.scan)
    ranked = project_path(args.ranked)
    inputs = [transcript, *(scan / f"{name}.json" for name in ("manifest", "summary", "events")),
              *(ranked / f"{name}.json" for name in ("manifest", "ranked", "local_candidates"))]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        payloads = [path.read_bytes() for path in inputs]
        identity = {"inputs": {str(path): sha256(raw).hexdigest() for path, raw in zip(inputs, payloads)},
                    "code": {path.name: sha256(path.read_bytes()).hexdigest()
                             for path in sorted(project_path(__file__).parent.glob("*.py"))},
                    "sample_end_ms": args.sample_end_ms}
        data = [json.loads(raw) for raw in payloads]
        document, scan_manifest, summary, _, transcript_manifest, _, _ = data
        source = project_path(document["source"])
        stat = source.stat()
        if (not document["complete"] or scan_manifest["source"] != document["source"]
                or scan_manifest["size"] != stat.st_size or scan_manifest["mtime_ns"] != stat.st_mtime_ns
                or summary["scan_range_ms"] != [0, probe(source)]
                or scan_manifest["duration_ms"] != summary["scan_range_ms"][1]
                or transcript_manifest["transcript_sha256"] != identity["inputs"][str(transcript)]
                or transcript_manifest["duration_ms"] != scan_manifest["duration_ms"]):
            raise ValueError("Source, scan and transcript manifests disagree")
        checkpoint_path = output / "checkpoint.json"
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
        else:
            checkpoint = {}
        if checkpoint.get("identity") == identity:
            print("Reusing fused checkpoint")
            result = checkpoint["result"]
        else:
            result = build(data, transcript, scan, args.sample_end_ms)
            save_json(checkpoint_path, {"identity": identity, "result": result})
        print(json.dumps(export(output, result), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, CalledProcessError) as error:
        raise SystemExit(str(error)) from error
