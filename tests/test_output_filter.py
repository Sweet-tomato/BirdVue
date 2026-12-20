"""Output quality filter contract tests (no model / no network)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import output_filter  # noqa: E402
from output_filter import clean_result_species_name, dirty_result_reasons  # noqa: E402

SETTINGS = {
    "enabled": True,
    "dropPersonAlways": True,
    "lowConfidenceSpeciesThreshold": 0.5,
}

AVILIST_BIRDS = {"Squirrel Cuckoo", "Snakebird", "Rat Falcon"}


def resolver(name):
    return {"stableId": "avibase-test"} if name in AVILIST_BIRDS else None


def result(name, confidence, person=False, categories="Some species", meta=None, **flags):
    report = {
        "name": name,
        "categories": categories,
        "confidence": confidence,
        "person": person,
    }
    report.update(flags)
    payload = {"report": report}
    if meta is not None:
        payload["meta"] = meta
    return payload


class OutputFilterTests(unittest.TestCase):
    def test_low_confidence_species_dropped(self):
        reasons = dirty_result_reasons(result("House Sparrow", 0.35), SETTINGS, resolver)
        self.assertEqual([item["rule"] for item in reasons], ["low_confidence_species"])

    def test_species_at_threshold_kept(self):
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.5), SETTINGS, resolver), [])
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.9), SETTINGS, resolver), [])

    def test_low_confidence_genus_kept(self):
        payload = result(
            "Uncertain Poecile species", 0.4, categories="Poecile",
            meta={"review": {"decision": "genus"}},
        )
        self.assertEqual(dirty_result_reasons(payload, SETTINGS, resolver), [])
        # dirty_result_reasons is pure; clearing is the caller's explicit step.
        self.assertEqual(payload["report"]["name"], "Uncertain Poecile species")
        clean_result_species_name(payload, SETTINGS)
        self.assertEqual(payload["report"]["name"], "")
        self.assertEqual(payload["report"]["categories"], "")

    def test_high_confidence_genus_kept_name_cleared(self):
        payload = result(
            "Uncertain Baeolophus species", 0.85, categories="Baeolophus",
            meta={"review": {"decision": "genus"}},
        )
        self.assertEqual(dirty_result_reasons(payload, SETTINGS, resolver), [])
        clean_result_species_name(payload, SETTINGS)
        self.assertEqual(payload["report"]["name"], "")
        self.assertEqual(payload["report"]["categories"], "")

    def test_generic_results_kept(self):
        for name in ("Unknown", "Unknown Bird"):
            self.assertEqual(dirty_result_reasons(result(name, 0.95), SETTINGS, resolver), [])

    def test_no_bird_result_kept(self):
        # dropNoBirdResults was removed from the contract; frame-gate
        # suppression is governed by dropNoBirdFrames instead.
        settings = dict(SETTINGS, dropNoBirdResults=True)
        reasons = dirty_result_reasons(result("No Bird", 0.95), settings, resolver)
        self.assertEqual(reasons, [])

    def test_disabled_keeps_everything(self):
        settings = dict(SETTINGS, enabled=False)
        self.assertEqual(dirty_result_reasons(result("House Sparrow", 0.1), settings, resolver), [])
        self.assertEqual(dirty_result_reasons(result("Uncertain Pica species", 0.9), settings, resolver), [])
        self.assertEqual(dirty_result_reasons(result("Squirrel", 0.9), settings, resolver), [])

    def test_person_drops_event(self):
        for name in ("No Bird", "Unknown Bird", "House Sparrow"):
            reasons = dirty_result_reasons(result(name, 0.95, person=True), SETTINGS, resolver)
            self.assertEqual([item["rule"] for item in reasons], ["person_present"], name)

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
    def test_low_confidence_unknown_kept_name_cleared(self):
        payload = result("Unknown Bird", 0.25)
        self.assertEqual(dirty_result_reasons(payload, SETTINGS, resolver), [])
        self.assertEqual(payload["report"]["name"], "Unknown Bird")
        clean_result_species_name(payload, SETTINGS)
        self.assertEqual(payload["report"]["name"], "")
        payload = result("Unknown", 0.0)
        self.assertEqual(dirty_result_reasons(payload, SETTINGS, resolver), [])
        clean_result_species_name(payload, SETTINGS)
        self.assertEqual(payload["report"]["name"], "")

    def test_confident_unknown_kept_and_no_bird_kept(self):
        self.assertEqual(dirty_result_reasons(result("Unknown Bird", 0.9), SETTINGS, resolver), [])
        settings = dict(SETTINGS, dropNoBirdResults=True)
        self.assertEqual(
            dirty_result_reasons(result("No Bird", 0.1), settings, resolver),
            [],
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

    def test_animal_word_substrings_do_not_require_registry(self):
        # "cat" in Cattle/Catbird, "snake" in Snakebird, "mouse" in Mousebird
        # are not whole tokens; an unavailable registry must stay neutral.
        unavailable = lambda name: output_filter.RESOLVER_UNAVAILABLE
        for name in ("Cattle Egret", "Gray Catbird", "Snakebird", "Mousebird"):
            payload = result(name, 0.9)
            self.assertEqual(
                dirty_result_reasons(payload, SETTINGS, unavailable), [], name
            )

    def test_registry_unavailable_keeps_non_generic_name(self):
        payload = result("Cattle Egret", 0.9)
        self.assertEqual(
            dirty_result_reasons(
                payload, SETTINGS, lambda name: output_filter.RESOLVER_UNAVAILABLE
            ),
            [],
        )

    def test_open_set_exemption_is_limited_to_confidence(self):
        payload = result(
            "Snake", 0.9,
            meta={"decisionSource": "doubao_open_set_escape_review"},
        )
        self.assertEqual(
            [item["rule"] for item in dirty_result_reasons(payload, SETTINGS, resolver)],
            ["non_bird_name"],
        )

    def test_real_bird_with_animal_flag_uses_species_rule(self):
        payload = result("Squirrel Cuckoo", 0.4, squirrel=True)
        self.assertEqual(
            [item["rule"] for item in dirty_result_reasons(payload, SETTINGS, resolver)],
            ["low_confidence_species"],
        )

    def test_unknown_missing_confidence_is_cleared(self):
        payload = result("Unknown Bird", None)
        self.assertEqual(dirty_result_reasons(payload, SETTINGS, resolver), [])
        clean_result_species_name(payload, SETTINGS)
        self.assertEqual(payload["report"]["name"], "")

if __name__ == "__main__":
    unittest.main()
