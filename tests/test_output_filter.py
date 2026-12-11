"""Output quality filter contract tests (no model / no network)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from output_filter import dirty_result_reasons  # noqa: E402

SETTINGS = {
    "enabled": True,
    "dropPersonAlways": True,
    "lowConfidenceSpeciesThreshold": 0.5,
    "highConfidenceGenusThreshold": 0.5,
}

AVILIST_BIRDS = {"Squirrel Cuckoo", "Snakebird", "Rat Falcon"}


def resolver(name):
    return {"stableId": "avibase-test"} if name in AVILIST_BIRDS else None


def result(name, confidence, person=False, categories="Some species", **flags):
    report = {
        "name": name,
        "categories": categories,
        "confidence": confidence,
        "person": person,
    }
    report.update(flags)
    return {"report": report}


class OutputFilterTests(unittest.TestCase):
    def test_low_confidence_species_dropped(self):
        reasons = dirty_result_reasons(result("House Sparrow", 0.35), SETTINGS, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["low_confidence_species"])

    def test_species_at_threshold_kept(self):
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.5), SETTINGS, resolver), [])
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.9), SETTINGS, resolver), [])

    def test_low_confidence_genus_kept(self):
        self.assertEqual(
            dirty_result_reasons(
                result("Uncertain Poecile species", 0.4, categories="Poecile"),
                SETTINGS,
                resolver,
            ),
            [],
        )

    def test_high_confidence_genus_dropped(self):
        reasons = dirty_result_reasons(
            result("Uncertain Baeolophus species", 0.85, categories="Baeolophus"),
            SETTINGS,
            resolver,
        )
        self.assertEqual([item["rule"] for item in reasons], ["high_confidence_genus"])

    def test_generic_results_kept(self):
        for name in ("Unknown", "Unknown Bird"):
            self.assertEqual(dirty_result_reasons(result(name, 0.95), SETTINGS, resolver), [])

    def test_no_bird_result_dropped(self):
        settings = dict(SETTINGS, dropNoBirdResults=True)
        reasons = dirty_result_reasons(result("No Bird", 0.95), settings, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["no_bird_result"])

    def test_disabled_keeps_everything(self):
        settings = dict(SETTINGS, enabled=False)
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.1), settings, resolver), [])
        self.assertEqual(dirty_result_reasons(result("Uncertain Pica species", 0.9), settings, resolver), [])
        self.assertEqual(dirty_result_reasons(result("Squirrel", 0.9), settings, resolver), [])

    def test_person_does_not_drop_event(self):
        for name in ("No Bird", "Unknown Bird", "House Sparrow"):
            self.assertEqual(
                dirty_result_reasons(result(name, 0.95, person=True), SETTINGS, resolver), []
            )

    def test_non_bird_names_dropped(self):
        for name in ("Snake", "Rat", "Food Thief", "老鼠", "蛇"):
            reasons = dirty_result_reasons(result(name, 0.9), SETTINGS, resolver)
            self.assertEqual([item["rule"] for item in reasons], ["non_bird_name"], name)

    def test_squirrel_name_kept(self):
        for name in ("Squirrel", "Eastern Gray Squirrel", "松鼠", "偷吃贼", "thief"):
            self.assertEqual(
                dirty_result_reasons(result(name, 0.9, squirrel=True), SETTINGS, resolver), [], name
            )

    def test_thief_without_animal_flag_dropped(self):
        reasons = dirty_result_reasons(result("thief", 0.9), SETTINGS, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["thief_without_animal_flag"])

    def test_low_confidence_thief_dropped(self):
        reasons = dirty_result_reasons(result("thief", 0.3, squirrel=True), SETTINGS, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["low_confidence_thief"])

    def test_no_bird_frames_rule(self):
        settings = dict(SETTINGS, dropNoBirdFrames=True)
        payload = {
            "report": {"name": "No Bird", "confidence": 0.95},
            "meta": {"decisionSource": "local_detection_gate_no_bird"},
        }
        self.assertEqual(
            [item["rule"] for item in dirty_result_reasons(payload, settings)],
            ["no_bird_frames"],
        )
        other = {"report": {"name": "No Bird", "confidence": 0.95}, "meta": {"decisionSource": "doubao_risk_review"}}
        self.assertEqual(dirty_result_reasons(other, settings), [])
    def test_low_confidence_unknown_dropped(self):
        reasons = dirty_result_reasons(result("Unknown Bird", 0.25), SETTINGS, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["low_confidence_unknown"])
        reasons = dirty_result_reasons(result("Unknown", 0.0), SETTINGS, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["low_confidence_unknown"])

    def test_confident_unknown_kept_and_no_bird_dropped(self):
        self.assertEqual(dirty_result_reasons(result("Unknown Bird", 0.9), SETTINGS, resolver), [])
        settings = dict(SETTINGS, dropNoBirdResults=True)
        self.assertEqual(
            [item["rule"] for item in dirty_result_reasons(result("No Bird", 0.1), settings, resolver)],
            ["no_bird_result"],
        )

    def test_bird_names_with_animal_words_kept(self):
        for name in AVILIST_BIRDS:
            self.assertEqual(dirty_result_reasons(result(name, 0.9), SETTINGS, resolver), [], name)


    def test_open_set_escape_exempt_from_confidence(self):
        settings = dict(SETTINGS, exemptOpenSetEscape=True)
        payload = {
            "report": {"name": "Chloebia gouldiae", "confidence": 0.4},
            "meta": {"decisionSource": "doubao_open_set_escape_review"},
        }
        self.assertEqual(dirty_result_reasons(payload, settings, resolver), [])

if __name__ == "__main__":
    unittest.main()

