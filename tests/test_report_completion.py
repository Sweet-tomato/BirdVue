"""Model-minimal report completion tests (no model / no API)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import doubao_report  # noqa: E402

MODEL_REPORT = {
    "qualityScore": 80,
    "canIdentify": True,
    "describe": "x",
    "categories": "Toxostoma curvirostre",
    "alias": "",
    "name": "Curve-billed Thrasher",
    "person": False,
    "confidence": 0.8,
}


class ReportCompletionTests(unittest.TestCase):
    def test_bird_result_fills_remaining_fields(self):
        report = doubao_report.complete_report(dict(MODEL_REPORT))
        self.assertEqual(set(report), set(doubao_report.REQUIRED_FIELDS))
        self.assertTrue(report["bird"])
        self.assertFalse(report["animal"])
        self.assertFalse(report["squirrel"])
        self.assertFalse(report["person"])
        self.assertEqual(report["gender"], "Unknown")

    def test_thief_keeps_flags_set_by_decision(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, canIdentify=False, name="thief", categories="thief",
            bird=False, animal=True, squirrel=True,
            describe="No bird is visible; only a squirrel is present.",
        ))
        self.assertFalse(report["bird"])
        self.assertFalse(report["animal"])
        self.assertTrue(report["squirrel"])

    def test_thief_without_specific_flag_stays_flagless(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, canIdentify=False, name="thief", categories="thief",
            describe="An animal is visible.",
        ))
        self.assertFalse(report["squirrel"])
        self.assertFalse(report["snake"])
        self.assertFalse(report["animal"])

    def test_health_status_consistent_with_normal_description(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, healthStatus=8001,
            healthIssues=[], healthDescription="The bird appears to be in normal visible condition.",
        ))
        self.assertEqual(report["healthStatus"], 8000)
        self.assertEqual(report["healthIssues"], [])

    def test_health_status_follows_injury_description(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, healthStatus=8000,
            healthIssues=[8013], healthDescription="The bird has an injured leg.",
        ))
        self.assertEqual(report["healthStatus"], 8002)

    def test_health_status_keeps_sick_description(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, healthStatus=8001,
            healthIssues=[8010], healthDescription="The bird looks sick with ruffled feathers.",
        ))
        self.assertEqual(report["healthStatus"], 8001)

    def test_health_status_ignores_negated_injury_wording(self):
        # This is the exact normal description used by the API example.
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, healthStatus=8000, healthIssues=[],
            healthDescription="No visible signs of injury, sickness, or distress.",
        ))
        self.assertEqual(report["healthStatus"], 8000)
        self.assertEqual(report["healthIssues"], [])

    def test_health_status_does_not_match_abnormal_as_normal(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, healthStatus=8001, healthIssues=[],
            healthDescription="The bird shows abnormal posture and is not healthy.",
        ))
        self.assertEqual(report["healthStatus"], 8001)

    def test_health_status_handles_negated_clause_then_positive_injury(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT, healthStatus=8000, healthIssues=[],
            healthDescription="No signs of injury, but the bird has an injured leg.",
        ))
        self.assertEqual(report["healthStatus"], 8002)

    def test_review_schema_has_thief_decision_and_animal_type(self):
        schema = doubao_report.review_schema(80)
        self.assertIn("thief", schema["properties"]["review"]["properties"]["decision"]["enum"])
        self.assertEqual(
            set(schema["properties"]["review"]["properties"]["animalType"]["enum"]),
            {"squirrel", "snake", "rat", "raccoon", "opossum", None},
        )
        self.assertIn("animalType", schema["properties"]["review"]["required"])

    def test_bird_keeps_co_visible_animal_flags(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT,
            animal=True,
            squirrel=True,
            describe="A bird and a squirrel share the feeder.",
        ))
        self.assertTrue(report["bird"])
        self.assertTrue(report["animal"])
        self.assertTrue(report["squirrel"])

    def test_no_bird_result(self):
        report = doubao_report.complete_report(
            dict(MODEL_REPORT, canIdentify=False, name="No Bird", categories="Non-bird")
        )
        self.assertFalse(report["bird"])
        self.assertFalse(report["animal"])

    def test_schema_requires_every_field(self):
        schema = doubao_report.boss_schema(80)
        self.assertEqual(set(schema["properties"]), set(doubao_report.REQUIRED_FIELDS))
        self.assertEqual(schema["required"], doubao_report.REQUIRED_FIELDS)

    def test_model_can_supply_optional_detail_fields(self):
        report = doubao_report.complete_report(dict(
            MODEL_REPORT,
            gender="Male",
            plumage="Breeding",
            colorTags=[2009, 2007],
            healthDescription="Looks healthy.",
        ))
        self.assertEqual(report["gender"], "Male")
        self.assertEqual(report["colorTags"], [2009, 2007])
        self.assertEqual(set(report), set(doubao_report.REQUIRED_FIELDS))


if __name__ == "__main__":
    unittest.main()
