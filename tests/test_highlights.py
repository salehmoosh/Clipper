from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlights.__main__ import write_json
from highlights.discovery import analyze_window, load_segments, rank, timestamp_ms, windows
from highlights.semantic import rerank

class DiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def stamp(ms):
            return f"00:00:{ms // 1000:02},{ms % 1000:03}"

        lines = [
            (0, 3500, "Did you see what happened to the robot in the laboratory this morning?"),
            (3600, 9200, "It turns out someone programmed it to water every plant in the building."),
        ]
        document = {"source_duration_seconds": "1250.038", "transcription": [
            {"text": line, "absolute_offsets": {"from": start, "to": end},
             "absolute_timestamps": {"from": stamp(start), "to": stamp(end)}}
            for start, end, line in lines
        ]}
        cls.duration, cls.segments = load_segments(document)
        cls.plan = list(windows(cls.duration))

    def test_absolute_time(self):
        self.assertEqual(len(self.segments), 2)
        self.assertEqual(timestamp_ms("05:55:50,030"), 21_350_030)
        self.assertEqual(self.segments[-1].end_ms, 9200)
        with self.assertRaises(ValueError):
            timestamp_ms("00:60:00,000")
        with self.assertRaises(ValueError):
            load_segments({"source_duration_seconds": "1.5", "transcription": [{
                "text": "Mismatch",
                "absolute_timestamps": {"from": "00:00:00,000", "to": "00:00:01,000"},
                "absolute_offsets": {"from": 0, "to": 900},
            }]})

    def test_coverage_including_fractional_end(self):
        self.assertEqual(self.plan[0].start_ms, 0)
        self.assertEqual(self.plan[-1].end_ms, 1_250_038)
        for earlier, later in zip(self.plan, self.plan[1:]):
            self.assertEqual(earlier.end_ms - later.start_ms, 90_000)
        # A 90-second clip crossing the first trailing edge fits the next window.
        self.assertTrue(any(w.start_ms <= 550_000 and 640_000 <= w.end_ms for w in self.plan))

    def test_sample_evidence_and_boundaries(self):
        window = self.plan[0]
        candidates = analyze_window(window, self.segments, 90_000)
        self.assertTrue(candidates)
        for candidate in candidates:
            start, end = candidate["start_ms"], candidate["end_ms"]
            self.assertLessEqual(window.start_ms, start)
            self.assertLessEqual(end, window.end_ms)
            self.assertTrue(8000 <= end - start <= 90_000)
            first, last = map(int, candidate["id"].split("-"))
            self.assertEqual(start, self.segments[first].start_ms)
            self.assertEqual(end, self.segments[last].end_ms)
            source = self.segments[first:last + 1]
            self.assertEqual(candidate["supporting_transcript"], "\n".join(s.text for s in source))
            self.assertEqual(candidate["payoff"], self.segments[last].text)
            self.assertEqual(candidate["opening_hook"], self.segments[candidate["opening_segment"]].text)

    def test_deduplication_preserves_distinct_overlapping_arcs(self):
        def candidate(id_, start, end, opening, payoff, score):
            return dict(id=id_, start_ms=start, end_ms=end, opening_segment=opening,
                        payoff_segment=payoff, score=score)

        best = candidate("a", 0, 35000, 0, 10, 8)
        same_payoff = candidate("b", 7000, 35000, 2, 10, 7)
        near_identical = candidate("c", 0, 34000, 0, 9, 6)
        distinct = candidate("d", 26000, 54000, 8, 20, 7.5)
        self.assertEqual(rank([best, best, same_payoff, near_identical, distinct], 6),
                         [best, distinct])
        self.assertEqual(rank([best, distinct], 8), [best])


class PaidGateTests(unittest.TestCase):
    def test_estimate_and_budget_require_no_network(self):
        candidate = dict(id="a", opening_hook="Question?", payoff="Answer.",
                         supporting_transcript="Question? Answer.")
        args = SimpleNamespace(provider="external", endpoint="https://example.invalid/chat",
                               model="test", input_per_million="2", output_per_million="10",
                               approve_paid=False, budget=None)
        with TemporaryDirectory() as directory, patch("highlights.semantic.build_opener") as opener:
            output = Path(directory)
            with patch("builtins.print") as printed:
                result = rerank(args, [candidate], output, {}, write_json)
            self.assertIn("Estimated paid batch", printed.call_args_list[0].args[0])
            self.assertEqual(result, [candidate])
            args.approve_paid = True
            args.budget = "0"
            with self.assertRaisesRegex(ValueError, "budget"):
                rerank(args, [candidate], output, {}, write_json)
            opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
