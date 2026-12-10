"""Local heuristic quality-score contract tests (server venv has cv2)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from bird_cli import local_quality_score  # noqa: E402


def flat_image(value=128):
    return np.full((64, 64, 3), value, dtype=np.uint8)


def checkerboard():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[::2, ::2] = 255
    image[1::2, 1::2] = 255
    return image


BASE_META = {"score": 0.35, "clippedEdges": 0, "birdOccupancy": 0.1}


class LocalQualityScoreTests(unittest.TestCase):
    def test_flat_image_with_good_detection(self):
        # detection 25 + exposure 15 + completeness 15 + distance 6.67, clarity 0
        self.assertEqual(local_quality_score(flat_image(), BASE_META), 62)

    def test_clarity_rewards_sharpness(self):
        sharp = local_quality_score(checkerboard(), BASE_META)
        flat = local_quality_score(flat_image(), BASE_META)
        self.assertGreater(sharp, flat)

    def test_clipped_edges_penalized(self):
        meta = dict(BASE_META, clippedEdges=4)
        self.assertEqual(local_quality_score(flat_image(), meta), 50)

    def test_zero_occupancy_kills_distance(self):
        meta = dict(BASE_META, birdOccupancy=0.0)
        self.assertEqual(local_quality_score(flat_image(), meta), 55)

    def test_large_occupancy_scores_full_distance(self):
        meta = dict(BASE_META, birdOccupancy=0.9)
        self.assertEqual(local_quality_score(flat_image(), meta), 75)

    def test_no_duplicate_detection_weight(self):
        # detection only moves its own component (25), never distance/completeness
        low = local_quality_score(flat_image(), dict(BASE_META, score=0.05))
        high = local_quality_score(flat_image(), dict(BASE_META, score=0.35))
        self.assertEqual(high - low, 25)

    def test_settings_override_weights(self):
        settings = {
            "weights": {"detection": 100, "clarity": 0, "exposure": 0, "completeness": 0, "distance": 0}
        }
        self.assertEqual(local_quality_score(flat_image(), BASE_META, settings), 100)
        self.assertEqual(local_quality_score(flat_image(), dict(BASE_META, score=0.05), settings), 0)

    def test_invalid_weight_sum_rejected(self):
        with self.assertRaises(ValueError):
            local_quality_score(flat_image(), BASE_META, {"weights": {"detection": 10}})


if __name__ == "__main__":
    unittest.main()




