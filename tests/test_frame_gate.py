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


if __name__ == "__main__":
    unittest.main()
