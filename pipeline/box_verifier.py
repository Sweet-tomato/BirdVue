"""Bird / non-bird verifier for YOLOX candidate boxes.

The detector also fires on perches, cage wire, seed trays and leaves. This
module scores every candidate crop with a small frozen ResNet18 + MLP and
drops the crops that are not a bird, so the detection threshold can stay low
(wide recall) without letting those false boxes through.

Everything is opt-in: ``boxVerifier.enabled`` is false by default, and a
missing dependency (torch, torchvision, the checkpoint) leaves the verifier
unavailable. In both cases the detection pipeline behaves exactly as before.

Crop geometry and preprocessing follow the scripts that trained the model
(``crop_verifier_dataset.py`` / ``score_latest_verifier.py``): 15% context
padding around the box, squash-resize to 224x224, ImageNet normalisation.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

log = logging.getLogger("bird.box_verifier")

DEFAULT_SETTINGS = {
    "enabled": False,
    "checkpointFile": "../models/box-verifier/verifier_mlp.pt",
    # OOF-calibrated on the 2026-12-20 audit; >= threshold means "not a bird".
    "rejectThreshold": 0.6,
    "contextPadding": 0.15,
    # Only the best-scoring candidates are scored; the rest pass through.
    "maximumCandidatesPerPass": 8,
}


def _number(value, default, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if value != value or value < low or value > high:
        return default
    return value


def resolve_settings(config):
    """Return validated ``boxVerifier`` settings; anything invalid falls back."""
    raw = (config or {}).get("boxVerifier") or {}
    if not isinstance(raw, dict):
        raw = {}
    maximum = int(_number(raw.get("maximumCandidatesPerPass"), 8, 1, 64))
    return {
        "enabled": raw.get("enabled") is True,
        "checkpointFile": resolve_checkpoint_path(config),
        "rejectThreshold": _number(
            raw.get("rejectThreshold"), DEFAULT_SETTINGS["rejectThreshold"], 0.01, 0.99),
        "contextPadding": _number(
            raw.get("contextPadding"), DEFAULT_SETTINGS["contextPadding"], 0.0, 1.0),
        "maximumCandidatesPerPass": maximum,
    }


def resolve_checkpoint_path(config):
    """Resolve ``boxVerifier.checkpointFile``; relative paths follow the config file."""
    value = ((config or {}).get("boxVerifier") or {}).get("checkpointFile")
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    config_path = Path((config or {}).get("_path") or Path.cwd() / "pipeline_config.json")
    return config_path.parent / path


def crop_bounds(box, width, height, padding):
    """Box with ``padding`` of context on each side, clamped to the image."""
    x1, y1, x2, y2 = (float(value) for value in box)
    pad = padding * max(1.0, x2 - x1, y2 - y1)
    return (
        max(0, int(round(x1 - pad))), max(0, int(round(y1 - pad))),
        min(width, int(round(x2 + pad))), min(height, int(round(y2 + pad))),
    )


class BoxVerifier:
    """Scores candidate boxes; ``filter`` returns the candidates that are birds.

    Scoring never raises: on any error the candidates are returned unfiltered
    and the error is recorded in the frame statistics (fail open, so a broken
    verifier cannot turn every frame into "no bird").
    """

    def __init__(self, checkpoint_path, reject_threshold, context_padding,
                 maximum_candidates):
        import torch
        import torch.nn as nn
        from torchvision import models

        self._torch = torch
        self._lock = threading.Lock()
        self._local = threading.local()
        self.reject_threshold = float(reject_threshold)
        self.context_padding = float(context_padding)
        self.maximum_candidates = int(maximum_candidates)
        # The checkpoint is a trusted file produced by our own training job.
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        backbone = models.resnet18(weights=None)
        backbone.load_state_dict(checkpoint["backbone"])
        backbone.fc = nn.Identity()
        backbone.eval()
        mlp = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
        mlp.load_state_dict(checkpoint["mlp"])
        mlp.eval()
        # Kept separate: the features must be standardised (mean/std learned at
        # training time) between the backbone and the MLP.
        self._backbone = backbone
        self._mlp = mlp
        self._mean = torch.tensor(checkpoint["mean"], dtype=torch.float32)
        self._std = torch.tensor(checkpoint["std"], dtype=torch.float32)

    def begin_frame(self):
        """Reset the per-frame statistics; call once before the first ``filter``."""
        self._local.stats = {"scored": 0, "rejected": 0, "unscored": 0, "error": None}

    def frame_stats(self):
        return dict(getattr(self._local, "stats", None) or {})

    def non_bird_probability(self, image, boxes):
        """Return one "is not a bird" probability per box (same order)."""
        from PIL import Image
        from torchvision import transforms

        torch = self._torch
        width, height = image.size
        resize = transforms.Resize((224, 224))
        to_tensor = transforms.ToTensor()
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        tensors = []
        for box in boxes:
            crop = image.crop(crop_bounds(box, width, height, self.context_padding))
            tensors.append(normalize(to_tensor(resize(crop.convert("RGB")))))
        batch = torch.stack(tensors)
        with self._lock, torch.inference_mode():
            features = self._backbone(batch)
            logits = self._mlp((features - self._mean) / self._std).reshape(-1)
            return torch.sigmoid(logits).tolist()

    def filter(self, image, candidates):
        """Return the candidates judged to be a bird (the same dict objects)."""
        if not candidates:
            return candidates
        stats = self.frame_stats()
        if stats.get("error"):
            return candidates
        ordered = sorted(candidates, key=lambda item: float(item.get("score") or 0), reverse=True)
        scored = ordered[: self.maximum_candidates]
        unscored = ordered[self.maximum_candidates:]
        try:
            probabilities = self.non_bird_probability(image, [item["box"] for item in scored])
        except Exception as error:  # noqa: BLE001 - a broken verifier must not block detection
            log.warning("box_verifier_failed error=%s: %s", type(error).__name__, error)
            self._local.stats = {**stats, "error": f"{type(error).__name__}: {error}"}
            return candidates
        rejected = {id(item) for item, probability in zip(scored, probabilities)
                     if probability >= self.reject_threshold}
        self._local.stats = {
            "scored": stats.get("scored", 0) + len(scored),
            "rejected": stats.get("rejected", 0) + len(rejected),
            "unscored": stats.get("unscored", 0) + len(unscored),
            "error": None,
        }
        return [item for item in candidates if id(item) not in rejected]


def load_box_verifier(config):
    """Build the verifier from config, or return None (with a log line) when off/unavailable."""
    settings = resolve_settings(config)
    if not settings["enabled"]:
        return None
    checkpoint = settings["checkpointFile"]
    if not checkpoint or not Path(checkpoint).exists():
        log.warning("box_verifier_unavailable reason=checkpoint_missing path=%s", checkpoint)
        return None
    try:
        verifier = BoxVerifier(
            checkpoint, settings["rejectThreshold"], settings["contextPadding"],
            settings["maximumCandidatesPerPass"],
        )
    except Exception as error:  # noqa: BLE001 - detection must still run without the verifier
        log.warning("box_verifier_unavailable reason=%s: %s", type(error).__name__, error)
        return None
    log.info("box_verifier_ready threshold=%s padding=%s maxCandidates=%s",
             verifier.reject_threshold, verifier.context_padding, verifier.maximum_candidates)
    return verifier
