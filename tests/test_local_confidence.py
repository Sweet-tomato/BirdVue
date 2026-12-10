"""Local-direct confidence fallback tests (no model inference)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from bird_cli import local_identified_report  # noqa: E402


def local_result(calibration):
    return {
        "qualityScore": 80,
        "risk": {"calibration": calibration},
        "selectedCandidate": {"scientificName": "Setophaga palmarum", "commonName": "Palm Warbler"},
    }


class LocalDirectConfidenceTests(unittest.TestCase):
    def test_target_precision_fallback(self):
        report = local_identified_report(local_result({"targetPrecision": 0.95}))
        self.assertEqual(report["confidence"], 0.95)

    def test_selected_precision_wins(self):
        report = local_identified_report(
            local_result({"targetPrecision": 0.95, "selectedPrecision": 0.9})
        )
        self.assertEqual(report["confidence"], 0.9)

    def test_missing_calibration_stays_zero(self):
        report = local_identified_report(local_result({}))
        self.assertEqual(report["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
