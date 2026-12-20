# -*- coding: utf-8 -*-
"""Focus-crop fusion policy tests (no model weights needed)."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import bird_cli  # noqa: E402


CONFIG = {
    "focusPolicy": {
        "enabled": True,
        "multipleBirdsUseFocusOnly": False,
        "highScoreFocusWeight": 0.65,
        "midScoreFocusWeight": 0.45,
        "lowScoreFocusWeight": 0.25,
    }
}
OLD_CONFIG = {"focusPolicy": {"enabled": False}}


class FakeModel:
    _inference_device = "cpu"

    def __init__(self, config):
        self._pipeline_config = config

    def encode_image(self, tensor):
        # The two views are deliberately orthogonal so the blend is observable.
        return torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)


def preprocess(_view):
    return torch.zeros(3, 8, 8, dtype=torch.float32)


class FocusPolicyTests(unittest.TestCase):
    def test_weight_tracks_detection_score_bands(self):
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.5}, CONFIG), (0.65, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.35}, CONFIG), (0.65, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.2}, CONFIG), (0.45, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.15}, CONFIG), (0.45, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.1}, CONFIG), (0.25, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.0}, CONFIG), (0.25, False))

    def test_multiple_birds_no_longer_forces_crop_only_by_default(self):
        meta = {"score": 0.08, "multipleBirds": True}
        self.assertEqual(bird_cli.resolve_focus_fusion(meta, CONFIG), (0.25, False))

    def test_disabled_or_missing_policy_preserves_legacy_behavior(self):
        meta = {"score": 0.08, "multipleBirds": True}
        self.assertEqual(bird_cli.resolve_focus_fusion(meta, OLD_CONFIG), (1.0, True))
        self.assertEqual(bird_cli.resolve_focus_fusion(meta, {}), (1.0, True))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.5}, {}), (0.65, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": 0.08}, {}), (0.55, False))

    def test_multiple_birds_crop_only_is_opt_in(self):
        config = {"focusPolicy": {**CONFIG["focusPolicy"], "multipleBirdsUseFocusOnly": True}}
        meta = {"score": 0.08, "multipleBirds": True}
        self.assertEqual(bird_cli.resolve_focus_fusion(meta, config), (1.0, True))

    def test_invalid_or_missing_values_fall_back_safely(self):
        self.assertEqual(bird_cli.resolve_focus_fusion(None, None), (0.55, False))
        self.assertEqual(bird_cli.resolve_focus_fusion({"score": "bad"}, CONFIG), (0.25, False))
        self.assertEqual(
            bird_cli.resolve_focus_fusion(
                {"score": 0.5},
                {"focusPolicy": {"enabled": True, "highScoreFocusWeight": "not-a-number"}},
            ),
            (0.65, False),
        )
        self.assertEqual(
            bird_cli.resolve_focus_fusion(
                {"score": 0.5},
                {"focusPolicy": {"enabled": True, "highScoreFocusWeight": 2}},
            ),
            (1.0, False),
        )


class FocusFusionIntegrationTests(unittest.TestCase):
    def test_encode_frame_embedding_blends_multiple_birds_by_default(self):
        meta = {"score": 0.08, "multipleBirds": True}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
            cached = {
                str(path.resolve()): {
                    "focus": Image.new("RGB", (4, 4), (1, 2, 3)),
                    "focusMeta": meta,
                }
            }
            feature, returned_meta = bird_cli.encode_frame_embedding(
                path, torch, preprocess, FakeModel(CONFIG), None, True, cached
            )
        self.assertIs(returned_meta, meta)
        # 0.75 * [1, 0] + 0.25 * [0, 1], then L2-normalized.
        self.assertAlmostEqual(float(feature[0]), 0.9486833, places=5)
        self.assertAlmostEqual(float(feature[1]), 0.3162278, places=5)

    def test_encode_frame_embedding_crop_only_is_opt_in(self):
        meta = {"score": 0.08, "multipleBirds": True}
        config = {"focusPolicy": {**CONFIG["focusPolicy"], "multipleBirdsUseFocusOnly": True}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
            cached = {
                str(path.resolve()): {
                    "focus": Image.new("RGB", (4, 4), (1, 2, 3)),
                    "focusMeta": meta,
                }
            }
            feature, _ = bird_cli.encode_frame_embedding(
                path, torch, preprocess, FakeModel(config), None, True, cached
            )
        self.assertAlmostEqual(float(feature[0]), 0.0, places=6)
        self.assertAlmostEqual(float(feature[1]), 1.0, places=6)

    def test_encode_views_blends_multiple_birds_by_default(self):
        meta = {"score": 0.08, "multipleBirds": True}
        detection = SimpleNamespace(
            original=Image.new("RGB", (8, 8), (10, 20, 30)),
            focus=Image.new("RGB", (4, 4), (1, 2, 3)),
            focus_meta=meta,
        )
        runtime = (torch, FakeModel(CONFIG), preprocess, None, 1.0)
        encoding = bird_cli._encode_views(runtime, detection)
        self.assertEqual(encoding.focus_weight, 0.25)
        self.assertAlmostEqual(float(encoding.image_embedding[0]), 0.9486833, places=5)
        self.assertAlmostEqual(float(encoding.image_embedding[1]), 0.3162278, places=5)

    def test_legacy_switch_keeps_crop_only_behavior(self):
        meta = {"score": 0.08, "multipleBirds": True}
        detection = SimpleNamespace(
            original=Image.new("RGB", (8, 8), (10, 20, 30)),
            focus=Image.new("RGB", (4, 4), (1, 2, 3)),
            focus_meta=meta,
        )
        runtime = (torch, FakeModel(OLD_CONFIG), preprocess, None, 1.0)
        encoding = bird_cli._encode_views(runtime, detection)
        self.assertEqual(encoding.focus_weight, 1.0)
        self.assertAlmostEqual(float(encoding.image_embedding[0]), 0.0, places=6)
        self.assertAlmostEqual(float(encoding.image_embedding[1]), 1.0, places=6)


class CropModelPathTests(unittest.TestCase):
    def test_relative_path_resolves_from_config_directory(self):
        config = {
            "_path": "/srv/bird_service/config/pipeline_config.json",
            "model": {"cropModelFile": "../models/yolox_s.onnx"},
        }
        self.assertEqual(
            bird_cli.resolve_crop_model_path(config),
            Path("/srv/bird_service/config/../models/yolox_s.onnx"),
        )

    def test_absolute_path_is_used_as_is(self):
        absolute = Path.cwd() / "models" / "yolox_s.onnx"
        config = {"model": {"cropModelFile": str(absolute)}}
        self.assertEqual(bird_cli.resolve_crop_model_path(config), absolute)

    def test_missing_value_keeps_historical_default(self):
        self.assertEqual(bird_cli.resolve_crop_model_path({}), bird_cli.CROP_MODEL_PATH)
        self.assertEqual(bird_cli.resolve_crop_model_path(None), bird_cli.CROP_MODEL_PATH)

    def test_detection_threshold_defaults_and_clamps(self):
        self.assertEqual(bird_cli.resolve_detection_threshold({}), bird_cli.DETECTION_THRESHOLD)
        self.assertEqual(bird_cli.resolve_detection_threshold({"model": {"detectionThreshold": 0.55}}), 0.55)
        self.assertEqual(bird_cli.resolve_detection_threshold({"model": {"detectionThreshold": 2}}), 0.99)
        self.assertEqual(bird_cli.resolve_detection_threshold({"model": {"detectionThreshold": "bad"}}), bird_cli.DETECTION_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
