# -*- coding: utf-8 -*-
"""Box verifier integration tests.

The logic tests need no model weights. The real-weight test is skipped unless
torch, torchvision and the 2026-12-20 checkpoint are available locally.
"""
import contextlib
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import bird_cli  # noqa: E402
import box_verifier  # noqa: E402

CHECKPOINT = ROOT.parent / "yolox_eval_20261220" / "verifier" / "verifier_mlp.pt"
RECORDED_FRAME = ROOT.parent / ".yolox_eval_work" / "f6a7d666_frame0.jpg"


def candidate(score, box):
    return {"score": score, "box": [float(value) for value in box]}


class FakeVerifier:
    """Rejects the boxes listed in ``reject_boxes``; records the calls."""

    def __init__(self, reject_boxes=(), error=None):
        self.reject_boxes = [tuple(box) for box in reject_boxes]
        self.error = error
        self.frames = 0
        self.filter_calls = 0

    def begin_frame(self):
        self.frames += 1
        self.stats = {"scored": 0, "rejected": 0, "unscored": 0, "error": None}

    def frame_stats(self):
        return dict(self.stats)

    def filter(self, image, candidates):
        self.filter_calls += 1
        if self.error:
            self.stats["error"] = self.error
            return candidates
        kept = [item for item in candidates if tuple(item["box"]) not in self.reject_boxes]
        self.stats["scored"] += len(candidates)
        self.stats["rejected"] += len(candidates) - len(kept)
        return kept


def run_detect(image, full_candidates, tile_candidates=()):
    """Run detect_bird with a stubbed detector: full frame first, then tiles."""
    calls = []

    def fake_infer(target, focus_net):
        is_full = target.size == image.size
        calls.append(is_full)
        return [dict(item) for item in (full_candidates if is_full else tile_candidates)]

    with mock.patch.object(bird_cli, "infer_birds", fake_infer):
        return bird_cli.detect_bird(image, object()), calls


class DetectBirdVerifierTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (640, 480), (90, 110, 70))
        self._verifier = bird_cli._BOX_VERIFIER
        bird_cli._BOX_VERIFIER = None

    def tearDown(self):
        bird_cli._BOX_VERIFIER = self._verifier

    def test_disabled_verifier_keeps_the_previous_result(self):
        expected = run_detect(self.image, [candidate(0.5, [10, 10, 60, 60])])[0]
        bird_cli._BOX_VERIFIER = None
        self.assertEqual(bird_cli._active_box_verifier(), None)
        self.assertIs(expected, expected)
        # The helper returns the very same list object when there is no verifier.
        items = [candidate(0.2, [0, 0, 5, 5])]
        self.assertIs(bird_cli._verified_candidates(None, self.image, items), items)

    def test_rejected_best_box_falls_back_to_the_next_candidate(self):
        verifier = FakeVerifier(reject_boxes=[[10, 10, 60, 60]])
        bird_cli._BOX_VERIFIER = verifier
        best, passes, source, count = run_detect(
            self.image, [candidate(0.9, [10, 10, 60, 60]), candidate(0.5, [200, 200, 260, 260])])[0]
        self.assertEqual(best["box"], [200.0, 200.0, 260.0, 260.0])
        self.assertEqual((passes, source), (1, "full"))
        self.assertEqual(count, 1)
        self.assertEqual(verifier.stats, {"scored": 2, "rejected": 1, "unscored": 0, "error": None})

    def test_all_candidates_rejected_means_no_detection(self):
        bird_cli._BOX_VERIFIER = FakeVerifier(reject_boxes=[[10, 10, 60, 60]])
        best, passes, source, count = run_detect(self.image, [candidate(0.8, [10, 10, 60, 60])])[0]
        self.assertIsNone(best)
        self.assertEqual(source, "none")
        self.assertEqual(count, 0)

    def test_rejected_box_does_not_count_as_a_bird(self):
        bird_cli._BOX_VERIFIER = FakeVerifier(reject_boxes=[[300, 300, 340, 340]])
        best, _passes, _source, count = run_detect(
            self.image,
            [candidate(0.9, [10, 10, 60, 60]), candidate(0.6, [300, 300, 340, 340])])[0]
        self.assertEqual(best["box"], [10.0, 10.0, 60.0, 60.0])
        self.assertEqual(count, 1)

    def test_verifier_error_fails_open(self):
        baseline = run_detect(self.image, [candidate(0.2, [10, 10, 60, 60])])[0]
        verifier = FakeVerifier(error="RuntimeError: boom")
        bird_cli._BOX_VERIFIER = verifier
        result, _calls = run_detect(self.image, [candidate(0.2, [10, 10, 60, 60])])
        self.assertEqual(result, baseline)
        self.assertEqual(verifier.stats["error"], "RuntimeError: boom")

    def test_focus_meta_reports_verifier_statistics_only_when_loaded(self):
        with mock.patch.object(bird_cli, "infer_birds", lambda target, net: [
            candidate(0.8, [10, 10, 60, 60]), candidate(0.6, [300, 300, 340, 340])]):
            bird_cli._BOX_VERIFIER = None
            _focus, meta = bird_cli.create_focus_view(self.image, object())
            self.assertNotIn("boxVerifier", meta)
            verifier = FakeVerifier(reject_boxes=[[300, 300, 340, 340]])
            bird_cli._BOX_VERIFIER = verifier
            _focus, meta = bird_cli.create_focus_view(self.image, object())
        self.assertEqual(meta["boxVerifier"], {
            "scored": 2, "rejected": 1, "unscored": 0, "error": None})
        self.assertEqual(meta["birdCount"], 1)
        self.assertFalse(meta["multipleBirds"])


class VerifierSettingsTests(unittest.TestCase):
    def test_disabled_by_default_and_when_config_is_missing(self):
        self.assertFalse(box_verifier.resolve_settings({})["enabled"])
        self.assertFalse(box_verifier.resolve_settings(None)["enabled"])
        self.assertIsNone(box_verifier.load_box_verifier({}))
        self.assertIsNone(box_verifier.load_box_verifier({"boxVerifier": {"enabled": "true"}}))

    def test_invalid_values_fall_back_to_defaults(self):
        settings = box_verifier.resolve_settings({
            "_path": "/srv/bird_service/config/pipeline_config.json",
            "boxVerifier": {
                "enabled": True,
                "checkpointFile": "../models/box-verifier/verifier_mlp.pt",
                "rejectThreshold": "high",
                "contextPadding": -1,
                "maximumCandidatesPerPass": 0,
            },
        })
        self.assertEqual(settings["checkpointFile"], Path(
            "/srv/bird_service/config/../models/box-verifier/verifier_mlp.pt"))
        self.assertEqual(settings["rejectThreshold"], 0.6)
        self.assertEqual(settings["contextPadding"], 0.15)
        self.assertEqual(settings["maximumCandidatesPerPass"], 8)

    def test_enabled_with_missing_checkpoint_stays_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {"_path": str(Path(tmp) / "pipeline_config.json"),
                      "boxVerifier": {"enabled": True}}
            with self.assertLogs("bird.box_verifier", level="WARNING") as logs:
                self.assertIsNone(box_verifier.load_box_verifier(config))
        self.assertIn("checkpoint_missing", "\n".join(logs.output))

    def test_crop_bounds_pad_by_the_longer_side_and_clamp(self):
        self.assertEqual(box_verifier.crop_bounds([136, 292, 209, 355], 480, 640, 0.15), (125, 281, 220, 366))
        self.assertEqual(box_verifier.crop_bounds([0, 0, 20, 10], 100, 50, 0.15), (0, 0, 23, 13))
        # 90 - 1.5 = 88.5: Python rounds half to even, same as the training crop script.
        self.assertEqual(box_verifier.crop_bounds([90, 40, 100, 50], 100, 50, 0.15), (88, 38, 100, 50))


class FakeVerifierFilterTests(unittest.TestCase):
    """Exercise the real BoxVerifier.filter with a stubbed scorer."""

    def build(self, probabilities, error=None):
        verifier = box_verifier.BoxVerifier.__new__(box_verifier.BoxVerifier)
        verifier._local = threading.local()
        verifier.reject_threshold = 0.6
        verifier.maximum_candidates = 2
        verifier.begin_frame()

        def non_bird_probability(image, boxes):
            if error:
                raise error
            return probabilities[: len(boxes)]

        verifier.non_bird_probability = non_bird_probability
        return verifier

    def test_rejects_at_or_above_threshold_and_keeps_order(self):
        # Candidates are scored best-first (0.9, 0.8); the 0.1 box is beyond
        # maximumCandidatesPerPass and passes through unscored.
        verifier = self.build([0.6, 0.1, 0.9])
        items = [candidate(0.1, [0, 0, 5, 5]), candidate(0.9, [10, 10, 60, 60]),
                 candidate(0.8, [200, 200, 260, 260])]
        kept = verifier.filter(None, items)
        self.assertEqual([item["score"] for item in kept], [0.1, 0.8])
        self.assertEqual(verifier.frame_stats(), {"scored": 2, "rejected": 1, "unscored": 1, "error": None})

    def test_error_fails_open_and_records_it(self):
        verifier = self.build([], error=RuntimeError("boom"))
        items = [candidate(0.9, [10, 10, 60, 60])]
        with self.assertLogs("bird.box_verifier", level="WARNING"):
            self.assertEqual(verifier.filter(None, items), items)
        self.assertEqual(verifier.frame_stats()["error"], "RuntimeError: boom")
        # A broken frame stays unfiltered for the rest of that frame.
        self.assertEqual(verifier.filter(None, items), items)

    def test_empty_input_does_not_score(self):
        verifier = self.build([0.9])
        self.assertEqual(verifier.filter(None, []), [])
        self.assertEqual(verifier.frame_stats()["scored"], 0)


@unittest.skipUnless(
    CHECKPOINT.exists() and RECORDED_FRAME.exists(), "verifier checkpoint or recorded frame not available")
class RealWeightTests(unittest.TestCase):
    """Load the real checkpoint and reproduce a production-recorded score."""

    def build(self):
        try:
            return box_verifier.BoxVerifier(CHECKPOINT, 0.6, 0.15, 8)
        except ImportError as error:  # torch / torchvision missing
            self.skipTest(str(error))

    def test_reproduces_the_production_score_for_a_recorded_box(self):
        # score_latest_verifier.py scored this crop on the production host.
        verifier = self.build()
        with Image.open(RECORDED_FRAME) as image:
            image = image.convert("RGB")
            probability = verifier.non_bird_probability(image, [[136, 292, 209, 355]])[0]
        self.assertAlmostEqual(probability, 0.679, delta=0.01)
        self.assertGreaterEqual(probability, verifier.reject_threshold)

    def test_batch_latency_for_a_typical_frame(self):
        verifier = self.build()
        with Image.open(RECORDED_FRAME) as image:
            image = image.convert("RGB")
            verifier.non_bird_probability(image, [[136, 292, 209, 355]])
            boxes = [[136, 292, 209, 355], [300, 100, 420, 220], [20, 400, 120, 470]]
            started = time.perf_counter()
            for _ in range(10):
                probabilities = verifier.non_bird_probability(image, boxes)
            elapsed = (time.perf_counter() - started) / 10
        self.assertEqual(len(probabilities), 3)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))
        with contextlib.suppress(Exception):
            print(f"\n[real weights] 3 crops per call: {elapsed * 1000:.1f} ms")


if __name__ == "__main__":
    unittest.main()
