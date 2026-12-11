"""Cross-event frame guard tests."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import bird_cli  # noqa: E402


class EventIsolationTests(unittest.TestCase):
    def test_same_directory_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            bird_cli.assert_same_event_frames(base / "frame0.jpg", [base / "frame1.jpg"])

    def test_cross_directory_raises(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with self.assertRaises(ValueError):
                bird_cli.assert_same_event_frames(
                    Path(first) / "frame0.jpg", [Path(second) / "frame1.jpg"]
                )


if __name__ == "__main__":
    unittest.main()
