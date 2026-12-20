# -*- coding: utf-8 -*-
"""Defensive VLM review validation tests (no model / no API)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import doubao_report  # noqa: E402


FEATURES = [
    "bill", "eye_ring", "crest", "face_head_pattern",
    "wing_marks", "tail_shape", "body_color", "eye_skin",
]


def candidate_slots():
    return [
        {"rank": 1, "stableId": "s1", "scientificName": "Alpha beta",
         "commonName": "Alpha", "family": "F", "familyEnglishName": "Family",
         "genus": "Alpha"},
        {"rank": 2, "stableId": "s2", "scientificName": "Gamma delta",
         "commonName": "Gamma", "family": "F", "familyEnglishName": "Family",
         "genus": "Gamma"},
    ]


def features(statuses=None):
    statuses = statuses or ["supports"] * 8
    return [
        {
            "feature": name,
            "status": status,
            "diagnosticity": "species_specific" if status == "supports" else "unobservable",
            "distinguishesFromCandidateRanks": [2] if status == "supports" else [],
            "detail": "",
        }
        for name, status in zip(FEATURES, statuses)
    ]


def local_result(*, force_allows_unknown=True):
    return {
        "qualityScore": 90,
        "birdFocus": {"box": [1, 1, 10, 10], "score": 0.9, "originalTop1": {"stableId": "s1"},
                      "focusTop1": {"stableId": "s1"}},
        "globalBioCLIP": {"regionAdjustedTop5": [
            {"stableId": "s1", "adjustedSimilarity": 0.6},
            {"stableId": "s2", "adjustedSimilarity": 0.5},
        ]},
        "pipelineConfig": {
            "reviewMinimumSupportingFeatures": 3,
            "reviewForceCandidate": True,
            "reviewForceAllowsUnknown": force_allows_unknown,
        },
    }


def report():
    return {
        "qualityScore": 90, "canIdentify": True, "name": "Alpha",
        "categories": "Alpha beta", "alias": "", "confidence": 0.9,
        "bird": True, "animal": False, "person": False,
        "squirrel": False, "snake": False, "raccoon": False,
        "rattus": False, "opossum": False, "flock": False,
    }


class ReviewDecisionNormalizationTests(unittest.TestCase):
    def test_non_candidate_with_rank_is_ignored_not_fatal(self):
        review = {
            "decision": "no_bird", "candidateRank": 1, "notes": "",
            "observedFeatures": features(["unobservable"] * 8),
        }
        out, rev = doubao_report.enforce_candidate_decision(
            report(), review, candidate_slots(), 90, 3,
            local_result=local_result(), force_candidate=True,
        )
        self.assertEqual(rev["decision"], "no_bird")
        self.assertIsNone(rev["candidateRank"])
        self.assertEqual(rev["originalCandidateRank"], 1)
        self.assertEqual(out["name"], "No Bird")

    def test_out_of_range_candidate_rank_degrades_to_reject_all(self):
        review = {
            "decision": "candidate", "candidateRank": 9, "notes": "",
            "observedFeatures": features(),
        }
        out, rev = doubao_report.enforce_candidate_decision(
            report(), review, candidate_slots(), 90, 3,
            local_result=local_result(), force_candidate=True,
        )
        self.assertEqual(rev["decision"], "reject_all")
        self.assertIsNone(rev["candidateRank"])
        self.assertEqual(out["name"], "Unknown Bird")
        self.assertIn("candidateRank=9", rev["notes"])

    def test_conflicting_forced_candidate_rejected_even_when_unknown_disallowed(self):
        # 1 support, 7 conflicts. Turning forceAllowsUnknown off must not remove
        # the conflict gate.
        statuses = ["supports"] + ["conflicts"] * 7
        for allow_unknown in (True, False):
            with self.subTest(allow_unknown=allow_unknown):
                review = {
                    "decision": "candidate", "candidateRank": 1, "notes": "",
                    "observedFeatures": features(statuses),
                }
                out, rev = doubao_report.enforce_candidate_decision(
                    report(), review, candidate_slots(), 90, 3,
                    local_result=local_result(force_allows_unknown=allow_unknown),
                    force_candidate=True,
                )
                self.assertEqual(rev["decision"], "reject_all")
                self.assertEqual(out["name"], "Unknown Bird")


if __name__ == "__main__":
    unittest.main()
