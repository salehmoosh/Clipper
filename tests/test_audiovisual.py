from array import array
import unittest

from highlights.audiovisual import PIXELS, SAMPLES, features, group_events, pulse_train


class AudiovisualTests(unittest.TestCase):
    def test_quiet_bins_are_retained_without_review_events(self):
        frames = bytes(PIXELS * 4)
        audio = array("h", [0]) * (SAMPLES * 20)
        bins = features(frames, audio, 8000, 8500, 10000)
        self.assertEqual([row["at_ms"] for row in bins], [8500, 9000, 9500])
        self.assertEqual(group_events(bins), [])

    def test_isolated_cut_remains_evidence_without_highlight(self):
        frames = bytes(PIXELS) + bytes([240]) * (PIXELS * 2)
        audio = array("h", [0]) * (SAMPLES * 15)
        bins = features(frames, audio, 0, 0, 1500)
        self.assertTrue(bins[1]["scene_change"])
        self.assertEqual(group_events(bins), [])

    def test_repeated_peaks_and_block_seam_grouping(self):
        self.assertTrue(pulse_train([-42, -20, -42, -42, -20, -42, -42, -20, -42], -42))
        self.assertFalse(pulse_train([-42, -20, -42, -42, -42], -42))
        groups = group_events([{"at_ms": t, "priority": 2} for t in (119500, 120000, 123000)])
        self.assertEqual([len(group) for group in groups], [2, 1])


if __name__ == "__main__":
    unittest.main()
