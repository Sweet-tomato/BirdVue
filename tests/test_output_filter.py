"""Output quality filter contract tests (no model / no network)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from output_filter import dirty_result_reasons  # noqa: E402

SETTINGS = {
    "enabled": True,
    "lowConfidenceSpeciesThreshold": 0.5,
    "highConfidenceGenusThreshold": 0.5,
}


def result(name, confidence, categories="Some species"):
    return {
        "report": {
            "name": name,
            "categories": categories,
            "confidence": confidence,
        }
    }


class OutputFilterTests(unittest.TestCase):
    def test_low_confidence_species_dropped(self):
        reasons = dirty_result_reasons(result("House Sparrow", 0.35), SETTINGS)
        self.assertEqual([item["rule"] for item in reasons], ["low_confidence_species"])

    def test_species_at_threshold_kept(self):
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.5), SETTINGS), [])
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.9), SETTINGS), [])

    def test_low_confidence_genus_kept(self):
        self.assertEqual(
            dirty_result_reasons(result("Uncertain Poecile species", 0.4, "Poecile"), SETTINGS),
            [],
        )

    def test_high_confidence_genus_dropped(self):
        reasons = dirty_result_reasons(result("Uncertain Baeolophus species", 0.85, "Baeolophus"), SETTINGS)
        self.assertEqual([item["rule"] for item in reasons], ["high_confidence_genus"])

    def test_generic_results_kept(self):
        for name in ("Unknown", "Unknown Bird", "No Bird"):
            self.assertEqual(dirty_result_reasons(result(name, 0.95), SETTINGS), [])

    def test_disabled_keeps_everything(self):
        settings = dict(SETTINGS, enabled=False)
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.1), settings), [])
        self.assertEqual(dirty_result_reasons(result("Uncertain Pica species", 0.9), settings), [])


if __name__ == "__main__":
    unittest.main()
