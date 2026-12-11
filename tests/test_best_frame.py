"""Best-frame weighting tests (pure helper, no model/API)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.bird_frames_service import _frame_selection_weight  # noqa: E402


class BestFrameWeightTests(unittest.TestCase):
    def test_sharp_frame_beats_larger_blurry_frame(self):
        sharp = {"score": 0.6, "area": 10000, "sharpness": 100.0}
        blurry = {"score": 0.55, "area": 20000, "sharpness": 50.0}
        self.assertGreater(
            _frame_selection_weight(sharp, 20000, 100),
            _frame_selection_weight(blurry, 20000, 100),
        )

    def test_detection_score_is_primary(self):
        strong = {"score": 0.9, "area": 5000, "sharpness": 10.0}
        weak = {"score": 0.2, "area": 50000, "sharpness": 100.0}
        self.assertGreater(
            _frame_selection_weight(strong, 50000, 100),
            _frame_selection_weight(weak, 50000, 100),
        )

    def test_area_still_breaks_close_cases(self):
        large = {"score": 0.6, "area": 20000, "sharpness": 100.0}
        small = {"score": 0.6, "area": 5000, "sharpness": 100.0}
        self.assertGreater(
            _frame_selection_weight(large, 20000, 100),
            _frame_selection_weight(small, 20000, 100),
        )


if __name__ == "__main__":
    unittest.main()
