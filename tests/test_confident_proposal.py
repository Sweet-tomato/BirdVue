"""Confident open-set proposal contract tests (no model / no Doubao calls)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import doubao_report  # noqa: E402

REGISTRY_MANIFEST = (
    Path(__file__).resolve().parent.parent / "models" / "bioclip25" / "birds" / "asset_manifest.json"
)
needs_registry = unittest.skipUnless(
    REGISTRY_MANIFEST.is_file(), "AviList asset manifest not present (models/ is not in the repo)"
)

SETTINGS = {
    "allowConfidentProposal": True,
    "proposalMinimumVisibleFeatures": 2,
    "proposalMinimumQuality": 50,
    "proposalConfidenceCap": 0.5,
    "proposalOverrideCandidate": True,
    "proposalOverrideMinEvidence": 3,
    "proposalOverrideConfidenceCap": 0.4,
    "proposalGeoBypassMinEvidence": 3,
    "proposalMinimumConfidence": 0.6,
    "proposalVagrantMinEvidence": 3,
    "maximumProposals": 1,
}

SLOTS = [
    {"rank": 1, "stableId": "avibase-B483CC1C", "scientificName": "Acridotheres grandis", "family": "Sturnidae"},
    {"rank": 2, "stableId": "avibase-1EFA9BD0", "scientificName": "Lophura swinhoii", "family": "Phasianidae"},
]

REPORT = {
    "canIdentify": True,
    "bird": True,
    "animal": True,
    "categories": "Acridotheres grandis",
    "name": "Great Myna",
    "alias": "",
    "confidence": 0.92,
    "qualityScore": 95,
}

JUNGLE = {
    "scientificName": "Acridotheres fuscus",
    "confidence": 0.9,
    "commonName": "Jungle Myna",
    "observedFeatureEvidence": ["white wing patch", "yellow bill", "dark underparts"],
    "contradictedCandidateRanks": [1],
}


def review(decision="candidate", rank=1, proposal=None, features=None):
    payload = {
        "decision": decision,
        "candidateRank": rank,
        "selectedStableId": SLOTS[rank - 1]["stableId"] if decision == "candidate" and rank else None,
        "notes": "",
    }
    if proposal is not None:
        proposal.setdefault("confidence", 0.9)
        payload["outsideCandidates"] = [proposal]
    return payload


class ConfidentProposalTests(unittest.TestCase):
    @needs_registry
    def test_candidate_override_by_same_family_proposal(self):
        rep = dict(REPORT)
        rev = review("candidate", 1, JUNGLE)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, SETTINGS)
        self.assertTrue(status["approved"])
        self.assertEqual(status["reason"], "confident_proposal_overrode_candidate")
        self.assertTrue(status["overrodeCandidate"])
        self.assertEqual(rep["categories"], "Acridotheres fuscus")
        self.assertEqual(rep["name"], "Jungle Myna")
        self.assertLessEqual(rep["confidence"], 0.4)
        self.assertEqual(rev["openSetProposal"]["overrodeCandidate"]["stableId"], "avibase-B483CC1C")

    @needs_registry
    def test_candidate_kept_when_family_differs(self):
        rep = dict(REPORT)
        proposal = dict(JUNGLE, scientificName="Pica serica", commonName="Oriental Magpie")
        rev = review("candidate", 1, proposal)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, SETTINGS)
        self.assertFalse(status["approved"])
        self.assertIn(
            "proposal_family_differs_from_selected_candidate",
            [item["reason"] for item in status["rejections"]],
        )
        self.assertEqual(rep["categories"], "Acridotheres grandis")

    @needs_registry
    def test_candidate_kept_when_selected_rank_not_contradicted(self):
        rep = dict(REPORT)
        proposal = dict(JUNGLE, contradictedCandidateRanks=[2])
        rev = review("candidate", 1, proposal)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, SETTINGS)
        self.assertFalse(status["approved"])
        self.assertIn(
            "selected_candidate_not_contradicted",
            [item["reason"] for item in status["rejections"]],
        )

    @needs_registry
    def test_candidate_kept_when_evidence_too_thin(self):
        rep = dict(REPORT)
        proposal = dict(JUNGLE, observedFeatureEvidence=["white wing patch", "yellow bill"])
        rev = review("candidate", 1, proposal)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, SETTINGS)
        self.assertFalse(status["approved"])
        self.assertIn(
            "insufficient_visible_feature_evidence",
            [item["reason"] for item in status["rejections"]],
        )

    @needs_registry
    def test_reject_all_proposal_accepted_outside_family(self):
        rep = dict(REPORT, canIdentify=False, categories="Unknown", name="Unknown Bird", confidence=0.3)
        proposal = {
            "scientificName": "Chloebia gouldiae",
            "commonName": "Gouldian Finch",
            "observedFeatureEvidence": ["red face", "blue nape", "green back"],
            "contradictedCandidateRanks": [1, 2],
        }
        rev = review("reject_all", None, proposal)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, SETTINGS)
        self.assertTrue(status["approved"])
        self.assertEqual(status["reason"], "confident_proposal_accepted")
        self.assertFalse(status["overrodeCandidate"])
        self.assertEqual(rep["categories"], "Chloebia gouldiae")

    @needs_registry
    def test_unresolvable_name_rejected(self):
        rep = dict(REPORT)
        proposal = {
            "scientificName": "Nonexistent birbname",
            "commonName": "Nonexistent bird",
            "observedFeatureEvidence": ["white wing patch", "yellow bill", "dark underparts"],
            "contradictedCandidateRanks": [1],
        }
        rev = review("candidate", 1, proposal)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, SETTINGS)
        self.assertFalse(status["approved"])
        self.assertIn(
            "species_not_in_registry",
            [item["reason"] for item in status["rejections"]],
        )

    def test_override_disabled_keeps_candidate(self):
        settings = dict(SETTINGS, proposalOverrideCandidate=False)
        rep = dict(REPORT)
        rev = review("candidate", 1, JUNGLE)
        status = doubao_report.accept_confident_proposal(rep, rev, SLOTS, 95, settings)
        self.assertFalse(status["approved"])
        self.assertEqual(status["reason"], "first_pass_candidate_kept")

    @needs_registry
    def test_geo_filter_bypass_marks_proposal(self):
        rep = dict(REPORT, canIdentify=False, categories="Unknown", name="Unknown Bird", confidence=0.3)
        proposal = {
            "scientificName": "Chloebia gouldiae",
            "commonName": "Gouldian Finch",
            "observedFeatureEvidence": ["red face", "blue nape", "green back"],
            "contradictedCandidateRanks": [1, 2],
        }
        rev = review("reject_all", None, proposal)
        status = doubao_report.accept_confident_proposal(
            rep, rev, SLOTS, 95, SETTINGS, geo_filter_applied=True
        )
        self.assertTrue(status["approved"])
        self.assertTrue(status["geoFilterBypassed"])
        self.assertTrue(rev["openSetProposal"]["geoFilterBypassed"])

    @needs_registry
    def test_geo_filter_bypass_needs_more_evidence(self):
        rep = dict(REPORT, canIdentify=False, categories="Unknown", name="Unknown Bird", confidence=0.3)
        proposal = {
            "scientificName": "Chloebia gouldiae",
            "commonName": "Gouldian Finch",
            "observedFeatureEvidence": ["red face", "blue nape"],
            "contradictedCandidateRanks": [1],
        }
        rev = review("reject_all", None, proposal)
        status = doubao_report.accept_confident_proposal(
            rep, rev, SLOTS, 95, SETTINGS, geo_filter_applied=True
        )
        self.assertFalse(status["approved"])
        self.assertIn(
            "insufficient_visible_feature_evidence",
            [item["reason"] for item in status["rejections"]],
        )


class ProposalRankGateTests(unittest.TestCase):
    """B proposals must sit inside the local BioCLIP top-N rank."""

    @staticmethod
    def _entry(name):
        from bird_cli import resolve_species_entry

        entry = resolve_species_entry(name)
        if entry is None:
            raise unittest.SkipTest(f"{name} not in AviList registry")
        return entry

    def _status(self, rank_map):
        rep = dict(REPORT, canIdentify=False, categories="Unknown", name="Unknown Bird", confidence=0.3)
        proposal = {
            "scientificName": "Chloebia gouldiae",
            "commonName": "Gouldian Finch",
            "observedFeatureEvidence": ["red face", "blue nape", "green back"],
            "contradictedCandidateRanks": [1, 2],
        }
        rev = review("reject_all", None, proposal)
        settings = dict(SETTINGS, proposalMaximumBioCLIPRank=10)
        return doubao_report.accept_confident_proposal(
            rep,
            rev,
            SLOTS,
            95,
            settings,
            proposal_maximum_rank=10,
            bioclip_rank_by_id=rank_map,
        )

    @needs_registry
    def test_rank_inside_limit_approved(self):
        entry = self._entry("Chloebia gouldiae")
        status = self._status({entry["stableId"]: 8})
        self.assertTrue(status["approved"], status)
        self.assertEqual(status["acceptedCandidate"]["bioCLIPRank"], 8)

    @needs_registry
    def test_rank_outside_limit_rejected(self):
        entry = self._entry("Chloebia gouldiae")
        status = self._status({entry["stableId"]: 12})
        self.assertFalse(status["approved"])
        self.assertIn(
            "proposal_outside_bioclip_top_rank",
            [item["reason"] for item in status["rejections"]],
        )

    @needs_registry
    def test_vagrant_outside_local_pool_approved(self):
        # Not present in the local (geo-filtered) pool: treated as a vagrant,
        # skips the local rank gate but needs 3 evidence items and confidence.
        status = self._status({})
        self.assertTrue(status["approved"], status)
        self.assertEqual(status["acceptedCandidate"]["rankScope"], "vagrant")

    @needs_registry
    def test_low_proposal_confidence_rejected(self):
        entry = self._entry("Chloebia gouldiae")
        rep = dict(REPORT, canIdentify=False, categories="Unknown", name="Unknown Bird", confidence=0.3)
        proposal = {
            "scientificName": "Chloebia gouldiae",
            "commonName": "Gouldian Finch",
            "confidence": 0.4,
            "observedFeatureEvidence": ["red face", "blue nape", "green back"],
            "contradictedCandidateRanks": [1, 2],
        }
        rev = review("reject_all", None, proposal)
        settings = dict(SETTINGS, proposalMaximumBioCLIPRank=10)
        status = doubao_report.accept_confident_proposal(
            rep, rev, SLOTS, 95, settings,
            proposal_maximum_rank=10,
            bioclip_rank_by_id={entry["stableId"]: 8},
        )
        self.assertFalse(status["approved"])
        self.assertIn(
            "proposal_confidence_below_threshold",
            [item["reason"] for item in status["rejections"]],
        )

    @needs_registry
    def test_missing_proposal_confidence_rejected(self):
        entry = self._entry("Chloebia gouldiae")
        rep = dict(REPORT, canIdentify=False, categories="Unknown", name="Unknown Bird", confidence=0.3)
        proposal = {
            "scientificName": "Chloebia gouldiae",
            "commonName": "Gouldian Finch",
            "observedFeatureEvidence": ["red face", "blue nape", "green back"],
            "contradictedCandidateRanks": [1, 2],
        }
        rev = review("reject_all", None, proposal)
        rev["outsideCandidates"][0].pop("confidence", None)
        status = doubao_report.accept_confident_proposal(
            rep, rev, SLOTS, 95, dict(SETTINGS, proposalMaximumBioCLIPRank=10),
            proposal_maximum_rank=10,
            bioclip_rank_by_id={entry["stableId"]: 8},
        )
        self.assertFalse(status["approved"])
        self.assertIn(
            "missing_or_invalid_proposal_confidence",
            [item["reason"] for item in status["rejections"]],
        )


if __name__ == "__main__":
    unittest.main()
