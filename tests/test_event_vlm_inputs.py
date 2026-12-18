"""Event-frame VLM input tests (no model weights required)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from PIL import Image  # noqa: E402

import bird_cli  # noqa: E402


COLORS = [(90, 140, 70), (200, 60, 60), (60, 60, 200)]


def _frame(path, color):
    Image.new("RGB", (400, 400), color).save(path)


def _gate(reason, indexes):
    return {"enabled": True, "indexes": indexes, "reason": reason}


class EventVlmInputsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        base = Path(self.folder.name)
        # PNG keeps the flat colours exact, so a frame is identified by its pixel.
        self.paths = [base / f"frame{index}.png" for index in range(3)]
        for path, color in zip(self.paths, COLORS):
            _frame(path, color)
        self.meta = [
            {"score": 0.5, "box": [100, 100, 300, 300], "focusReason": "small_or_distant_bird"},
            {"score": 0.9, "box": [100, 100, 300, 300], "focusReason": "small_or_distant_bird"},
            {"score": 0.3, "box": None},
        ]
        self.local = {"frameFocus": self.meta}

    def _inputs(self, config, gate):
        return bird_cli._event_vlm_inputs(
            config, self.paths[0], self.paths[1:], gate, self.local
        )

    def test_disabled_returns_nothing(self):
        for gate in (_gate("bird_frames", [0, 1]), _gate("no_bird_frames", [])):
            self.assertEqual(
                self._inputs({"multiFrame": {"sendAllFramesToVlm": False}}, gate),
                (None, []),
            )

    def test_sends_best_frame_plus_strongest_other(self):
        images, crops = self._inputs(
            {"multiFrame": {"sendAllFramesToVlm": True}}, _gate("bird_frames", [0, 1, 2])
        )
        self.assertEqual([image.getpixel((0, 0)) for image in images], COLORS[:2])
        self.assertEqual(len(crops), 2)

    def test_intruder_passthrough_keeps_every_frame(self):
        images, _ = self._inputs(
            {"multiFrame": {"sendAllFramesToVlm": True}},
            _gate("intruder_passthrough", [0, 1, 2]),
        )
        self.assertEqual(len(images), 3)
        self.assertEqual(
            [image.getpixel((0, 0)) for image in images], COLORS
        )

    def test_duplicate_frame_path_rejected(self):
        with self.assertRaises(ValueError):
            bird_cli._event_vlm_inputs(
                {"multiFrame": {"sendAllFramesToVlm": True}},
                self.paths[0],
                [self.paths[0]],
                _gate("bird_frames", [0, 1]),
                self.local,
            )


if __name__ == "__main__":
    unittest.main()
