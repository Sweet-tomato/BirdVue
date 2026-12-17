"""Domestic morph evidence gate relaxation tests."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import doubao_report  # noqa: E402


class DomesticMorphTests(unittest.TestCase):
    def call(self, **overrides):
        kwargs = dict(
            report={"confidence": 0.8, "describe": "A white domestic finch", "healthDescription": ""},
            review={"notes": "matches white morph"},
            support_count=3, color_support_count=1, conflict_count=0,
            head_visible=True, quality_score=80, decision="candidate", enabled=True,
        )
        kwargs.update(overrides)
        return doubao_report.domestic_morph_exception(**kwargs)

    def test_white_morph_allowed_with_shared_features(self):
        self.assertTrue(self.call())

    def test_non_white_allowed_only_with_specific_evidence(self):
        self.assertFalse(self.call(
            report={"confidence": 0.8, "describe": "A brown bird", "healthDescription": ""},
            review={"notes": "brown bird"},
        ))

    def test_conflict_blocks_exception(self):
        self.assertFalse(self.call(conflict_count=1))

    def test_low_confidence_blocks_exception(self):
        self.assertFalse(self.call(report={"confidence": 0.5, "describe": "A white domestic finch"}))

    def test_low_quality_blocks_exception(self):
        self.assertFalse(self.call(quality_score=40))


if __name__ == "__main__":
    unittest.main()
