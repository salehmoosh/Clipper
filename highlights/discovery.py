"""Deterministic, transcript-grounded first pass for livestream highlights."""

import bisect
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
import re

DIMENSIONS = (
    "hook_strength", "engagement_potential", "emotional_intensity", "surprise",
    "humor", "clarity", "payoff", "originality",
)
WEIGHTS = (2, 1, 1, 1, 1, 2, 3, 1)
RESET = re.compile(
    r"^(?:brother, let me break|(?:all right|alright|okay),? chat, listen|"
    r"how.s everybody.s|wait, what is this|wait, go live|yo, did .+ just like)", re.I
)
HOOK = re.compile(
    r"\?|\b(?:plot twist|the twist|what happened|guess what|all of a sudden|"
    r"you won.t believe|attention, everybody|there.s no way|finally)\b", re.I
)
CUES = {
    "emotional_intensity": re.compile(r"\b(?:stressed|panic|oh my god|gasps?|screams?|cried|furious|scared|thank god|fuck\w*|damn)\b", re.I),
    "surprise": re.compile(r"\b(?:wait|huh|crash\w*|turns out|but|twist|actually|didn.t expect|suddenly|closed)\b", re.I),
    "humor": re.compile(r"\b(?:laugh\w*|giggl\w*|funny|jok\w*|dummy|kidding|roast\w*)\b", re.I),
}
RESOLUTION = re.compile(
    r"\b(?:finally|turns out|ended up|the twist|so they|because|.cause|"
    r"i don.t use|who is writing|how are .+ but|you were just|thank god nobody|that.s the main difference)\b", re.I
)
REACTION = re.compile(r"\b(?:huh|oh my god|you.re a dummy|no way)\b", re.I)
PRIVACY = re.compile(r"\b(?:\d[ -]){4,}\d\b|\b(?:\d{5,}|leak\w* (?:your|his|her|their) number)\b", re.I)
DEPENDENT = re.compile(r"^(?:and|but|then|or|because|so then|which|it was|that.s what|like, how does this|why are you laughing)\b", re.I)
INCOMPLETE = re.compile(r"(?:[,;:—-]|\b(?:and|or|but|to|the|a|my|your)\.?)$", re.I)
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?", re.I)


@dataclass(frozen=True)
class Segment:
    index: int
    start_ms: int
    end_ms: int
    text: str

    @property
    def spoken(self):
        return self.text.replace("[BLANK_AUDIO]", "").strip().lstrip(">- ").strip()


@dataclass(frozen=True)
class Window:
    index: int
    start_ms: int
    end_ms: int


def timestamp_ms(value):
    match = re.fullmatch(r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})", value)
    if not match:
        raise ValueError(f"Invalid absolute timestamp {value!r}")
    hours, minutes, seconds, millis = map(int, match.groups())
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def load_segments(document):
    duration = Decimal(document["source_duration_seconds"]) * 1000
    if not duration.is_finite() or duration <= 0:
        raise ValueError("Source duration must be positive and finite")
    duration_ms = int(duration.to_integral_value(rounding=ROUND_CEILING))
    segments = []
    previous = -1
    for index, entry in enumerate(document["transcription"]):
        offsets = entry["absolute_offsets"]
        start, end = offsets["from"], offsets["to"]
        stamps = entry["absolute_timestamps"]
        if (
            type(start) is not int or type(end) is not int
            or not 0 <= start <= end <= duration or start < previous
            or (start, end) != (timestamp_ms(stamps["from"]), timestamp_ms(stamps["to"]))
        ):
            raise ValueError(f"Invalid absolute bounds for transcript entry {index}")
        segments.append(Segment(index, start, end, entry["text"]))
        previous = start
    return duration_ms, segments


def windows(duration_ms, size_ms=600_000, overlap_ms=90_000):
    if not 300_000 <= size_ms <= 600_000 or not 0 < overlap_ms < size_ms:
        raise ValueError("Use 5–10 minute windows with a positive overlap smaller than the window")
    start = 0
    while start < duration_ms:
        end = min(start + size_ms, duration_ms)
        yield Window(start // (size_ms - overlap_ms), start, end)
        if end == duration_ms:
            return
        start += size_ms - overlap_ms


def aggregate(scores):
    return round(sum(scores[key] * weight for key, weight in zip(DIMENSIONS, WEIGHTS)) / sum(WEIGHTS), 2)


def analyze_window(window, segments, max_clip_ms):
    starts = [segment.start_ms for segment in segments]
    limit = bisect.bisect_left(starts, window.end_ms)
    speech = [
        segment for segment in segments[:limit]
        if segment.start_ms >= window.start_ms and segment.start_ms < segment.end_ms
        and segment.end_ms <= window.end_ms and WORD.search(segment.spoken)
    ]
    candidates = {}
    for pos, opening in enumerate(speech):
        line = opening.spoken
        if not HOOK.search(line) or len(WORD.findall(line)) < 3 or DEPENDENT.search(line):
            continue
        # Carry the initiating turn when the apparent hook is an immediate reply.
        first = pos
        if pos and not RESET.search(line):
            previous = speech[pos - 1]
            if opening.start_ms - previous.end_ms <= 2800 and (
                len(WORD.findall(line)) < 6 or re.match(r"^(?:wait|yo|no|what|my|where|see)", line, re.I)
            ):
                first = pos - 1
        start = speech[first]
        if DEPENDENT.search(start.spoken):
            continue
        for end_pos in range(pos + 1, len(speech)):
            ending = speech[end_pos]
            duration = ending.end_ms - start.start_ms
            if (
                duration > max_clip_ms or ending.start_ms - speech[end_pos - 1].end_ms > 12_000
                or RESET.search(ending.spoken)
            ):
                break
            if duration < 8000 or INCOMPLETE.search(ending.spoken):
                continue
            next_line = speech[end_pos + 1] if end_pos + 1 < len(speech) else None
            if next_line and next_line.start_ms - ending.end_ms < 1500 and re.match(
                r"^(?:but|because|which|or)\b|^[a-z]", next_line.spoken
            ):
                continue
            explicit = RESOLUTION.search(ending.spoken)
            reaction = REACTION.search(ending.spoken)
            if not (explicit or reaction):
                continue
            evidence = segments[start.index:ending.index + 1]
            if any(s.start_ms < start.start_ms or s.end_ms > ending.end_ms for s in evidence):
                continue
            raw = "\n".join(s.text for s in evidence)
            words = WORD.findall(raw.lower())
            if len(words) < 18 or PRIVACY.search(raw):
                continue
            signals = {key: len(set(m.group().lower() for m in pattern.finditer(raw)))
                       for key, pattern in CUES.items()}
            scores = {
                "hook_strength": 7 if first == pos else 6,
                "engagement_potential": min(9, 4 + sum(signals.values())),
                **{key: min(9, count * 2 + 1) for key, count in signals.items()},
                "clarity": 8 if RESET.search(start.spoken) else 6,
                "payoff": 8 if explicit else 5,
                "originality": min(8, 3 + len(set(words)) // 12),
            }
            category = max(signals, key=signals.get) if any(signals.values()) else "dialogue"
            key = (start.index, ending.index)
            candidate = {
                "id": f"{start.index}-{ending.index}",
                "window_index": window.index,
                "start_ms": start.start_ms,
                "end_ms": ending.end_ms,
                "opening_hook": opening.text,
                "opening_segment": opening.index,
                "setup": [s.text for s in speech[first:min(pos + 2, end_pos)]],
                "payoff": ending.text,
                "payoff_segment": ending.index,
                "category": category,
                "rationale": (
                    "A question or narrative turn creates an opening. "
                    + ("The closing cue signals a resolution or reversal." if explicit
                       else "The closing cue signals a reaction.")
                ),
                "supporting_transcript": raw,
                "evidence": [asdict(s) for s in evidence],
                "local_scores": scores,
                "score": aggregate(scores),
            }
            if key not in candidates or candidates[key]["score"] < candidate["score"]:
                candidates[key] = candidate
    return list(candidates.values())


def rank(candidates, threshold):
    kept = []
    for candidate in sorted(candidates, key=lambda c: (-c["score"], c["start_ms"], c["end_ms"])):
        if candidate["score"] < threshold or candidate.get("semantic", {}).get("reject"):
            continue
        start, end = candidate["start_ms"], candidate["end_ms"]
        duplicate = False
        for previous in kept:
            overlap = max(0, min(end, previous["end_ms"]) - max(start, previous["start_ms"]))
            union = max(end, previous["end_ms"]) - min(start, previous["start_ms"])
            if candidate["id"] == previous["id"] or (
                overlap and (candidate["payoff_segment"] == previous["payoff_segment"]
                             or overlap / union >= 0.75
                             or (candidate["opening_segment"] == previous["opening_segment"]
                                 and abs(end - previous["end_ms"]) <= 15_000))
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept
