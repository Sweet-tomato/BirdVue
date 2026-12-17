"""Per-frame detector gate tests (no model inference)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from bird_cli import frame_gate_decision  # noqa: E402


def local(scores):
    return {"frameFocus": [{"score": score} for score in scores]}


class FrameGateTests(unittest.TestCase):
    def test_disabled_keeps_all_frames(self):
        status = frame_gate_decision(local([0.5, 0.0, 0.1]), {"enabled": False})
        self.assertEqual(status["indexes"], [0, 1, 2])

    def test_keeps_only_detected_frames(self):
        status = frame_gate_decision(local([0.5, 0.0, 0.1]), {"enabled": True, "minimumFrameScore": 0.05})
        self.assertEqual(status["indexes"], [0, 2])

    def test_single_detected_frame(self):
        status = frame_gate_decision(local([0.0, 0.2, 0.0]), {"enabled": True, "minimumFrameScore": 0.05})
        self.assertEqual(status["indexes"], [1])

    def test_no_detected_frame(self):
        status = frame_gate_decision(local([0.0, 0.01, 0.04]), {"enabled": True, "minimumFrameScore": 0.05})
        self.assertEqual(status["indexes"], [])

    def test_threshold_override(self):
        status = frame_gate_decision(local([0.1, 0.3]), {"enabled": True, "minimumFrameScore": 0.35})
        self.assertEqual(status["indexes"], [])


    def test_squirrel_hint_passes_all_frames(self):
        data = {
            "frameFocus": [{"score": 0.0}, {"score": 0.0}, {"score": 0.0}],
            "sceneRouter": {"birdScore": 0.1, "squirrelScore": 0.8},
        }
        status = frame_gate_decision(data, {"enabled": True})
        self.assertEqual(status["indexes"], [0, 1, 2])
        self.assertEqual(status["reason"], "intruder_passthrough")

    def test_intruder_hint_sends_all_frames_even_with_bird_detection(self):
        data = {
            "frameFocus": [{"score": 0.8}, {"score": 0.0}, {"score": 0.0}],
            "sceneRouter": {"birdScore": 0.1, "squirrelScore": 0.8},
        }
        status = frame_gate_decision(data, {"enabled": True})
        self.assertEqual(status["indexes"], [0, 1, 2])
        self.assertEqual(status["reason"], "intruder_passthrough")

    def test_squirrel_hint_below_margin_keeps_dropped(self):
        data = {
            "frameFocus": [{"score": 0.0}],
            "sceneRouter": {"birdScore": 0.48, "squirrelScore": 0.5},
        }
        status = frame_gate_decision(data, {"enabled": True})
        self.assertEqual(status["indexes"], [])
        self.assertEqual(status["reason"], "no_bird_frames")

    def test_allow_squirrel_can_be_disabled(self):
        data = {
            "frameFocus": [{"score": 0.0}],
            "sceneRouter": {"birdScore": 0.1, "squirrelScore": 0.9},
        }
        status = frame_gate_decision(data, {"enabled": True, "allowSquirrel": False})
        self.assertEqual(status["indexes"], [])
        self.assertEqual(status["reason"], "no_bird_frames")
    def test_snake_below_raised_threshold_is_dropped(self):
        data = {
            "frameFocus": [{"score": 0.0}],
            "sceneRouter": {"birdScore": 0.05, "intruderCategory": "snake", "intruderScores": {"snake": 0.23}},
        }
        settings = {"enabled": True, "intruderMinimumScores": {"snake": 0.26, "opossum": 0.26}}
        status = frame_gate_decision(data, settings)
        self.assertEqual(status["indexes"], [])
        self.assertEqual(status["reason"], "no_bird_frames")

    def test_snake_above_raised_threshold_passes(self):
        data = {
            "frameFocus": [{"score": 0.0}, {"score": 0.0}],
            "sceneRouter": {"birdScore": 0.05, "intruderCategory": "snake", "intruderScores": {"snake": 0.27}},
        }
        settings = {"enabled": True, "intruderMinimumScores": {"snake": 0.26, "opossum": 0.26}}
        status = frame_gate_decision(data, settings)
        self.assertEqual(status["indexes"], [0, 1])
        self.assertEqual(status["reason"], "intruder_passthrough")

    def test_opossum_uses_category_threshold(self):
        data = {
            "frameFocus": [{"score": 0.0}],
            "sceneRouter": {"birdScore": 0.05, "intruderCategory": "opossum", "intruderScores": {"opossum": 0.24}},
        }
        settings = {"enabled": True, "intruderMinimumScores": {"snake": 0.26, "opossum": 0.26}}
        status = frame_gate_decision(data, settings)
        self.assertEqual(status["indexes"], [])


if __name__ == "__main__":
    unittest.main()
