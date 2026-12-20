# -*- coding: utf-8 -*-
"""Hard geographic filter invariants with synthetic registry/asset (no models)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import bird_cli  # noqa: E402


def build_model(row_count):
    species = []
    by_index = {}
    for index in range(row_count):
        stable_id = f"s{index}"
        row = {
            "index": index, "stableId": stable_id,
            "scientificName": f"Species {index}", "commonName": f"Bird {index}",
            "order": "Order", "family": "Family", "familyEnglishName": "Family",
            "genus": "Genus", "modelScientificName": f"Species {index}",
            "matchMethod": "unit",
        }
        species.append(row)
        by_index[index] = row
    return types.SimpleNamespace(
        _taxonomy_by_index=by_index,
        _valid_taxonomy_indices=np.arange(row_count, dtype=np.int64),
        _supplemental_registry={"species": [], "count": 0},
        _pipeline_config={},
    )


def build_config(root, asset_ids, *, min_pool=20):
    asset = {
        "schemaVersion": 1, "crs": "EPSG:4326", "taxonomyVersion": "test",
        "source": {"name": "unit", "license": "unit", "commercialUseApproved": True},
        "cells": [{
            "id": "cell-test", "bounds": [0.0, 0.0, 1.0, 1.0],
            "species": {stable_id: {"yearRound": 1.0} for stable_id in asset_ids},
        }],
    }
    path = Path(root) / "grid.json"
    path.write_text(json.dumps(asset), encoding="utf-8")
    return {
        "_path": str(Path(root) / "pipeline_config.json"),
        "taxonomy": {"version": "test"},
        "review": {"maxCandidates": 5},
        "geographicPrior": {
            "enabled": True, "filterMode": "hard", "minPoolSpecies": min_pool,
            "maxBonus": 0.0, "dataFile": "grid.json",
            "expectedSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "openSetEscape": {
            "enabled": True, "maximumBioCLIPRank": 50,
        },
    }


def view_scores(row_count):
    values = np.linspace(0.9, 0.1, row_count, dtype=np.float32)
    return bird_cli._ViewScores(
        baseline_global_scores=values,
        baseline_supplemental_scores=np.zeros(0, dtype=np.float32),
        original_scores=values.copy(),
        supplemental_original_scores=np.zeros(0, dtype=np.float32),
        focus_scores=None,
        supplemental_focus_scores=None,
    )


class GeographicHardFilterTests(unittest.TestCase):
    def test_raw_pool_large_but_effective_pool_too_small_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = build_model(6)
            asset_ids = ["s0", "s1", *[f"missing{i}" for i in range(24)]]
            config = build_config(tmp, asset_ids)
            observation = {
                "enabled": True, "crs": "WGS84", "source": "device",
                "latitude": 0.5, "longitude": 0.5,
            }
            original = view_scores(6)
            scores, geo = bird_cli._apply_geographic_hard_filter(
                (None, model), original, observation, config
            )
        self.assertIsNone(geo.allowed_species_ids)
        self.assertFalse(geo.status["applied"])
        self.assertEqual(geo.status["reason"], "effective_pool_too_small")
        self.assertEqual(geo.status["effectivePoolSpecies"], 2)
        # Scores are untouched, not replaced by -1.0 sentinels.
        self.assertTrue(np.allclose(scores.baseline_global_scores, original.baseline_global_scores))

    def test_effective_pool_ge_min_masks_nonlocal_and_filters_open_set_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = build_model(22)
            asset_ids = [f"s{index}" for index in range(20)]
            config = build_config(tmp, asset_ids)
            observation = {
                "enabled": True, "crs": "WGS84", "source": "device",
                "latitude": 0.5, "longitude": 0.5,
            }
            scores, geo = bird_cli._apply_geographic_hard_filter(
                (None, model), view_scores(22), observation, config
            )
            self.assertEqual(geo.allowed_species_ids, set(asset_ids))
            self.assertTrue(geo.status["applied"])
            self.assertTrue(geo.status["hardFiltering"])
            self.assertEqual(geo.status["effectivePoolSpecies"], 20)
            self.assertEqual(float(scores.baseline_global_scores[20]), -1.0)
            self.assertAlmostEqual(float(scores.baseline_global_scores[0]), 0.9, places=6)
            fine = types.SimpleNamespace(
                global_scores=scores.baseline_global_scores,
                supplemental_scores=scores.baseline_supplemental_scores,
            )
            open_set = bird_cli._build_open_set_pool(
                (None, model), config, fine, "unified_score_topk", geo_filter=geo
            )
        pool_ids = [row["stableId"] for row in open_set.pool]
        self.assertTrue(pool_ids)
        self.assertTrue(set(pool_ids) <= set(asset_ids))
        self.assertEqual([row["rank"] for row in open_set.pool], list(range(1, len(pool_ids) + 1)))

    def test_review_shortlist_status_is_consistent_for_hard_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = build_model(22)
            asset_ids = [f"s{index}" for index in range(20)]
            config = build_config(tmp, asset_ids)
            observation = {
                "enabled": True, "crs": "WGS84", "source": "device",
                "latitude": 0.5, "longitude": 0.5,
            }
            scores, geo = bird_cli._apply_geographic_hard_filter(
                (None, model), view_scores(22), observation, config
            )
            raw_rows = bird_cli.candidate_rows(
                scores.baseline_global_scores, model._taxonomy_by_index,
                model._valid_taxonomy_indices, 5,
            )
            candidate_sets = types.SimpleNamespace(
                primary_raw_rows=raw_rows, supplemental_raw_rows=[],
            )
            merged = types.SimpleNamespace(merge_mode="unified_score_topk")
            fine = types.SimpleNamespace(
                global_scores=scores.baseline_global_scores,
                supplemental_scores=scores.baseline_supplemental_scores,
            )
            shortlist = bird_cli._select_review_shortlist(
                (None, model), config, observation, candidate_sets, merged, fine, geo
            )
        status = shortlist.geographic_status
        self.assertTrue(status["applied"])
        self.assertEqual(status["reason"], "hard_filter")
        self.assertEqual(status["mode"], "review_retrieval_hard_filter")
        self.assertEqual(status["filterMode"], "hard")
        self.assertTrue(status["hardFiltering"])
        self.assertTrue(status["filter"]["applied"])
        self.assertEqual(status["filter"]["effectivePoolSpecies"], 20)
        self.assertFalse(status["visualScoresUnchanged"])


if __name__ == "__main__":
    unittest.main()
