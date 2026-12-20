import argparse
import json
import os
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from image_prototype_retrieval import (
    fuse_review_candidates,
    score_prototype_candidates,
)
from single_image_fine_grained import (
    aggregate_scores,
    apply_visual_consensus_guard,
    build_detail_views,
    parse_settings as parse_fine_grained_settings,
)
from species_identification_cards import resolve_card_settings
from knowledge_graph_runtime import resolve_knowledge_graph_settings

from box_verifier import load_box_verifier
from doubao_report import create_boss_report, report_defaults
from pipeline_config import load_pipeline_config
from scene_prompts import ROUTER_PROMPTS
from taxonomy_registry import (
    candidate_rows,
    load_region_priors,
    load_taxonomy_registry,
    model_scientific_name,
    validate_region,
    validate_taxonomy_alignment,
)


if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


ROOT = Path(__file__).resolve().parent
HEAD_PATH = ROOT / "models" / "unified_linear_head_406_full.pt"
CONFIG_PATH = ROOT / "pipeline_config.json"
BIOCLIP_MODEL_PATH = ROOT / "models" / "bioclip-2.5-vit-h14" / "open_clip_model.safetensors"
BIRD_DATA_PATH = ROOT / "models" / "bioclip25" / "birds"
BIOCLIP_PYTHON_PATH = str(ROOT)
CROP_MODEL_PATH = ROOT.parent / "models" / "bird-crop-yolox-tiny.onnx"
SUPPLEMENTAL_SPECIES_PATH = ROOT / "avilist_v2025b_supplemental_species.json"
SUPPLEMENTAL_EMBEDDINGS_PATH = ROOT / "avilist_v2025b_supplemental_embeddings.npy"
# 仅保护 cv2.dnn.Net 的 setInput/forward（不是线程安全的）；
# BioCLIP 图像编码（torch / ONNX Runtime）可并发，改用信号量限制并发度。
_MODEL_LOCK = threading.Lock()
MODEL_CONCURRENCY = max(1, int(os.environ.get("BIRD_MODEL_CONCURRENCY", "4")))
_MODEL_SEMAPHORE = threading.BoundedSemaphore(MODEL_CONCURRENCY)
TOP_K = 5
DETECTION_INPUT_SIZE = 416
BIRD_CLASS_ID = 14
DETECTION_THRESHOLD = 0.05
# ZOOM_LEVELS can collapse to identical tile geometry (e.g. 640x480 ->
# 416x416 tiles in both levels). Reusing those forwards keeps the candidate
# list, `passes`, the break condition and the final best bit-identical.
DETECT_DEDUP = os.environ.get("BIRD_DETECT_DEDUP", "1").strip().lower() \
    not in {"0", "false", "no", "off"}
FULL_FRAME_ACCEPT = 0.35
NMS_THRESHOLD = 0.45
FOCUS_MAX_OCCUPANCY = 0.35
FOCUS_CONTEXT_FACTOR = 2.0
ZOOM_LEVELS = ((0.55, 0.20), (0.34, 0.20))
FOCUS_MID_SCORE_THRESHOLD = 0.15
DEFAULT_FOCUS_POLICY = {
    "enabled": False,
    "multipleBirdsUseFocusOnly": False,
    "highScoreFocusWeight": 0.65,
    "midScoreFocusWeight": 0.45,
    "lowScoreFocusWeight": 0.25,
}
# 框验证器（boxVerifier.enabled）：为 None 时检测链路保持启用前的行为。
_BOX_VERIFIER = None
ROUTER_SQUIRREL_MARGIN = 0.06
ROUTER_SQUIRREL_SCORE = 0.50
ROUTER_WEAK_BIRD_DETECTION = 0.10
SQUIRREL_PASSTHROUGH_SCORE = 0.15
SQUIRREL_PASSTHROUGH_MARGIN = 0.05





def load_supplemental_catalog(species_path=SUPPLEMENTAL_SPECIES_PATH, embeddings_path=SUPPLEMENTAL_EMBEDDINGS_PATH):
    species_path = Path(species_path)
    embeddings_path = Path(embeddings_path)
    if not species_path.is_file() or not embeddings_path.is_file():
        raise FileNotFoundError(
            "AviList 补充候选资产不完整："
            f"species={species_path.is_file()}, embeddings={embeddings_path.is_file()}"
        )
    payload = json.loads(species_path.read_text(encoding="utf-8"))
    embeddings = np.load(embeddings_path, allow_pickle=False).astype(np.float32)
    species = payload.get("species") or []
    expected_count = int(payload.get("count", -1))
    expected_dimension = int(payload.get("embeddingDimension", -1))
    if embeddings.ndim != 2 or embeddings.shape != (expected_count, expected_dimension):
        raise ValueError(
            "AviList 补充候选元数据/向量不对齐："
            f"metadata=({expected_count}, {expected_dimension}), embeddings={embeddings.shape}."
        )
    if len(species) != expected_count:
        raise ValueError(
            f"AviList 补充候选条目数不对齐：metadata={expected_count}, species={len(species)}."
        )
    stable_ids = [item.get("stableId") for item in species]
    if any(not stable_id for stable_id in stable_ids) or len(set(stable_ids)) != len(stable_ids):
        raise ValueError("AviList 补充候选包含空或重复 stableId。")
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    return payload, embeddings





def clean_path(value):
    cleaned = "".join(character for character in value if unicodedata.category(character) != "Cf")
    return Path(cleaned.strip().strip('"').strip("'"))


def load_asset_manifest(config):
    """Load the asset manifest declared by the config, if any.

    Returns ``(manifest, manifest_path)`` or ``(None, None)`` for legacy
    manifest-less configs.
    """
    manifest_value = (config.get("model") or {}).get("assetManifestFile")
    if not manifest_value:
        return None, None
    manifest_path = Path(manifest_value)
    if not manifest_path.is_absolute():
        manifest_path = Path(config["_path"]).parent / manifest_path
    if not manifest_path.is_file():
        raise FileNotFoundError(f"资产清单不存在：{manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8")), manifest_path


def resolve_manifest_file(manifest, manifest_path, key):
    """Resolve one ``files.<key>`` entry of the asset manifest to a path."""
    entry = (manifest.get("files") or {}).get(key)
    if not entry or not entry.get("path"):
        return None
    path = Path(entry["path"])
    if not path.is_absolute():
        path = manifest_path.parent / path
    return path


_SPECIES_NAME_INDEX = None


def resolve_species_entry(name):
    """Resolve an eBird common name or binomial to the AviList registry row.

    Used to validate species names proposed by the review model when they are
    outside the supplied candidate shortlist. Unknown names return ``None`` so
    the caller can reject them instead of emitting an unverified species.
    """
    global _SPECIES_NAME_INDEX

    key = " ".join(str(name or "").split())
    if not key:
        return None
    if _SPECIES_NAME_INDEX is None:
        candidates = [
            os.environ.get("BIRD_CONFIG"),
            str(ROOT.parent / "config" / "pipeline_config.json"),
            str(CONFIG_PATH),
        ]
        config_path = next((item for item in candidates if item and Path(item).is_file()), None)
        if config_path is None:
            return None
        config = load_pipeline_config(config_path)
        manifest, manifest_path = load_asset_manifest(config)
        species_path = resolve_manifest_file(manifest, manifest_path, "primaryRegistry")
        payload = json.loads(Path(species_path).read_text(encoding="utf-8"))
        index = {}
        for item in payload.get("species") or []:
            for field in ("scientificName", "modelScientificName", "commonName", "englishName"):
                value = item.get(field)
                if value:
                    index.setdefault(" ".join(str(value).split()).casefold(), item)
        _SPECIES_NAME_INDEX = index
    return _SPECIES_NAME_INDEX.get(key.casefold())


def resolve_model_weights(config, manifest=None, manifest_path=None):
    """Resolve the BioCLIP checkpoint the same way the runtime does.

    The asset manifest is the single source of truth for the weight path and
    architecture; the hard-coded path is only a fallback for manifest-less
    configs.
    """
    model_config = config.get("model") or {}
    fallback_architecture = str(model_config.get("architecture") or "ViT-H-14")
    if manifest is None:
        manifest, manifest_path = load_asset_manifest(config)
    if manifest is None:
        return BIOCLIP_MODEL_PATH, fallback_architecture
    model_entry = manifest.get("model") or {}
    weights_value = model_entry.get("weightsPath")
    if not weights_value:
        raise ValueError(f"资产清单缺少 model.weightsPath：{manifest_path}")
    weights_path = Path(weights_value)
    if not weights_path.is_absolute():
        weights_path = manifest_path.parent / weights_path
    architecture = str(model_entry.get("architecture") or fallback_architecture)
    return weights_path, architecture


def resolve_crop_model_path(config):
    """Resolve the YOLOX ONNX path from ``model.cropModelFile``.

    Relative paths are relative to the pipeline config file. Missing config
    falls back to the historical bundled tiny model path, so an old config
    keeps working.
    """
    value = ((config or {}).get("model") or {}).get("cropModelFile")
    if not value:
        return CROP_MODEL_PATH
    path = Path(value)
    if path.is_absolute():
        return path
    config_path = Path((config or {}).get("_path") or CONFIG_PATH)
    return config_path.parent / path


def resolve_detection_threshold(config):
    """Read an optional model.detectionThreshold, defaulting to the historical 0.05."""
    value = ((config or {}).get("model") or {}).get("detectionThreshold", DETECTION_THRESHOLD)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = DETECTION_THRESHOLD
    return max(0.01, min(0.99, value))


def load_runtime(config_path=CONFIG_PATH):
    config = load_pipeline_config(config_path)
    global DETECTION_THRESHOLD
    DETECTION_THRESHOLD = resolve_detection_threshold(config)
    from bioclip25_runtime import validate_config_dependencies
    validate_config_dependencies(config)
    open_clip_python = (config.get("model") or {}).get("openClipPythonPath")
    if open_clip_python:
        open_clip_python = Path(open_clip_python)
        if not open_clip_python.is_absolute():
            open_clip_python = Path(config["_path"]).parent / open_clip_python
    sys.path.insert(0, str(open_clip_python or BIOCLIP_PYTHON_PATH))
    import cv2
    import open_clip
    import torch

    asset_manifest, manifest_path = load_asset_manifest(config)
    model_weights_path, model_architecture = resolve_model_weights(
        config, asset_manifest, manifest_path
    )

    if not model_weights_path.exists():
        raise FileNotFoundError(f"BioCLIP模型不存在：{model_weights_path}")

    head_config = config.get("experimentalClassifierHead") or {}
    head_data = None
    head = None
    classes = []
    if head_config.get("enabled"):
        if not HEAD_PATH.exists():
            raise FileNotFoundError(f"分类头不存在：{HEAD_PATH}")
        head_data = torch.load(HEAD_PATH, map_location="cpu", weights_only=False)
        classes = [str(name) for name in head_data["classes"]]
        head = torch.nn.Linear(int(head_data["embedding_dimension"]), len(classes))
        head.load_state_dict(head_data["state_dict"])
        head.eval()

    config_root = Path(config["_path"]).parent
    registry_path = resolve_manifest_file(asset_manifest, manifest_path, "primaryRegistry")
    if registry_path is None:
        registry_path = config_root / config["taxonomy"]["registryFile"]
    priors_path = config_root / config["region"]["priorsFile"]
    if not registry_path.is_file():
        raise FileNotFoundError(f"AviList 注册表不存在：{registry_path}")
    if not priors_path.is_file():
        raise FileNotFoundError(f"地域先验配置不存在：{priors_path}")

    taxa_path = resolve_manifest_file(asset_manifest, manifest_path, "birdTaxa")
    primary_embeddings_path = resolve_manifest_file(
        asset_manifest, manifest_path, "primaryEmbeddings"
    )
    supplemental_species_path = resolve_manifest_file(
        asset_manifest, manifest_path, "supplementalRegistry"
    )
    supplemental_embeddings_path = resolve_manifest_file(
        asset_manifest, manifest_path, "supplementalEmbeddings"
    )
    supplemental_from_manifest = (
        supplemental_species_path is not None and supplemental_embeddings_path is not None
    )
    taxa_path = taxa_path or BIRD_DATA_PATH / "bird_taxa.json"
    primary_embeddings_path = primary_embeddings_path or BIRD_DATA_PATH / "bird_embeddings.npy"
    supplemental_species_path = supplemental_species_path or SUPPLEMENTAL_SPECIES_PATH
    supplemental_embeddings_path = supplemental_embeddings_path or SUPPLEMENTAL_EMBEDDINGS_PATH

    taxa = json.loads(taxa_path.read_text(encoding="utf-8"))
    global_labels = [model_scientific_name(entry[0]) for entry in taxa]
    common_names = {
        scientific_name: entry[1] or scientific_name
        for scientific_name, entry in zip(global_labels, taxa)
    }
    global_text = np.load(primary_embeddings_path, allow_pickle=False).astype(np.float32)
    global_text /= np.maximum(np.linalg.norm(global_text, axis=1, keepdims=True), 1e-12)

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_architecture, pretrained=str(model_weights_path), device="cpu"
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_architecture)
    prompt_rows = [(category, prompt) for category, prompts in ROUTER_PROMPTS.items() for prompt in prompts]
    with torch.inference_mode():
        model._scene_router_text = torch.nn.functional.normalize(
            model.encode_text(tokenizer([prompt for _, prompt in prompt_rows])), dim=-1
        )
    model._scene_router_groups = {
        category: [index for index, (name, _) in enumerate(prompt_rows) if name == category]
        for category in ROUTER_PROMPTS
    }
    registry, taxonomy_by_index, valid_taxonomy_indices = load_taxonomy_registry(registry_path)
    validate_taxonomy_alignment(global_labels, global_text, taxonomy_by_index)
    if registry["version"] != config["taxonomy"]["version"]:
        raise ValueError(
            f"分类配置要求 {config['taxonomy']['version']}，但注册表是 {registry['version']}。"
        )
    supplemental_registry, supplemental_text = load_supplemental_catalog(
        supplemental_species_path, supplemental_embeddings_path
    )
    if supplemental_registry["version"] != config["taxonomy"]["version"]:
        raise ValueError(
            f"分类配置要求 {config['taxonomy']['version']}，"
            f"但补充候选库是 {supplemental_registry['version']}。"
        )
    expected_supplemental_method = config["supplementalCandidates"]["embeddingMethod"]
    if (
        not supplemental_from_manifest
        and supplemental_registry.get("embeddingMethod") != expected_supplemental_method
    ):
        raise ValueError(
            f"补充候选配置要求 {expected_supplemental_method}，"
            f"但资产使用 {supplemental_registry.get('embeddingMethod')}。"
        )
    if supplemental_text.shape[1] != global_text.shape[1]:
        raise ValueError(
            "BioCLIP 主候选/补充候选向量维度不一致："
            f"primary={global_text.shape[1]}, supplemental={supplemental_text.shape[1]}."
        )
    primary_ids = {item["stableId"] for item in registry["species"]}
    overlapping_ids = primary_ids.intersection(
        item["stableId"] for item in supplemental_registry["species"]
    )
    if overlapping_ids:
        raise ValueError(f"AviList 主候选/补充候选 stableId 重叠：{len(overlapping_ids)} 条。")

    from bioclip25_runtime import apply_text_geometry, load_text_overrides

    text_overrides = None
    override_config = config.get("textOverrides") or {}
    if override_config.get("enabled") and asset_manifest is not None:
        override_path = Path(override_config["manifestFile"])
        if not override_path.is_absolute():
            override_path = config_root / override_path
        text_overrides = load_text_overrides(
            override_path,
            asset_manifest=asset_manifest,
            embedding_dimension=global_text.shape[1],
            taxonomy_by_index=taxonomy_by_index,
        )
        global_text[text_overrides["indices"]] = text_overrides["vectors"]
        model._text_override_traits = dict(text_overrides["traitsByStableId"])
    geometry_config = config.get("textGeometry") or {}
    removed_components = int(geometry_config.get("removePrincipalComponents", 0) or 0)
    apply_text_geometry(global_text, removed_components)
    apply_text_geometry(supplemental_text, removed_components)

    model._pipeline_config = config
    model._taxonomy_registry = registry
    model._taxonomy_by_index = taxonomy_by_index
    model._valid_taxonomy_indices = valid_taxonomy_indices
    model._region_priors = load_region_priors(priors_path)
    model._supplemental_registry = supplemental_registry
    model._supplemental_text = supplemental_text
    model._text_overrides = text_overrides
    model._text_geometry = {"removePrincipalComponents": removed_components}
    crop_model_path = resolve_crop_model_path(config)
    focus_net = cv2.dnn.readNetFromONNX(np.fromfile(crop_model_path, dtype=np.uint8)) if crop_model_path.exists() else None
    global _BOX_VERIFIER
    _BOX_VERIFIER = load_box_verifier(config)
    logit_scale = float(head_data["logit_scale"]) if head_data else 1.0
    return torch, model, preprocess, head, logit_scale, classes, global_labels, common_names, global_text, focus_net


def overlap(box_a, box_b):
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def positions(full, tile, overlap_ratio):
    if tile >= full:
        return [0]
    step = max(1, round(tile * (1 - overlap_ratio)))
    values = list(range(0, full - tile + 1, step))
    if values[-1] != full - tile:
        values.append(full - tile)
    return values


def _decode_yolox(rows, width, height, scale):
    """Decode raw YOLOX rows into pre-NMS candidates (vectorized).

    Bit-equivalent to the original per-cell loop: scores multiply in float32
    then widen to float64; coords compute in float64; ``np.fmax``/``np.fmin``
    and ``~(scores < threshold)`` reproduce Python ``max``/``min`` and the
    ``score < threshold`` skip, including their NaN behavior.
    """
    candidates = []
    offset = 0
    for stride in (8, 16, 32):
        size = DETECTION_INPUT_SIZE // stride
        count = size * size
        block32 = rows[offset:offset + count]
        offset += count
        scores = (block32[:, 4] * block32[:, 5 + BIRD_CLASS_ID]).astype(np.float64)
        # 原实现 `if score < THRESHOLD: continue` 对 NaN 不跳过，保持一致。
        keep = np.nonzero(~(scores < DETECTION_THRESHOLD))[0]
        if keep.size == 0:
            continue
        grid_y, grid_x = np.indices((size, size))
        grid_y = grid_y.reshape(-1)[keep]
        grid_x = grid_x.reshape(-1)[keep]
        block = block32[keep].astype(np.float64)
        center_x = (block[:, 0] + grid_x) * stride
        center_y = (block[:, 1] + grid_y) * stride
        box_width = np.exp(np.clip(block[:, 2], -20, 20)) * stride
        box_height = np.exp(np.clip(block[:, 3], -20, 20)) * stride
        x1 = np.fmax(0.0, (center_x - box_width / 2) / scale)
        y1 = np.fmax(0.0, (center_y - box_height / 2) / scale)
        x2 = np.fmin(float(width), (center_x + box_width / 2) / scale)
        y2 = np.fmin(float(height), (center_y + box_height / 2) / scale)
        for i in range(keep.size):
            candidates.append({
                "score": float(scores[keep[i]]),
                "box": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
            })
    return candidates


def infer_birds(image, focus_net):
    import cv2

    width, height = image.size
    scale = min(DETECTION_INPUT_SIZE / width, DETECTION_INPUT_SIZE / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    source = np.asarray(image)
    resized = cv2.resize(source, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((DETECTION_INPUT_SIZE, DETECTION_INPUT_SIZE, 3), 114, dtype=np.uint8)
    canvas[:resized_height, :resized_width] = resized[:, :, ::-1]
    blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0, size=(DETECTION_INPUT_SIZE, DETECTION_INPUT_SIZE), swapRB=False, crop=False)
    with _MODEL_LOCK:
        focus_net.setInput(blob)
        rows = np.asarray(focus_net.forward()).reshape(-1, 85)

    candidates = _decode_yolox(rows, width, height, scale)

    kept = []
    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if all(overlap(candidate["box"], item["box"]) <= NMS_THRESHOLD for item in kept):
            kept.append(candidate)
    return kept


def primary_detection(candidates, width, height):
    frame_area = max(1, width * height)

    def priority(candidate):
        box = candidate["box"]
        box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        return candidate["score"] + min(0.18, np.sqrt(box_area / frame_area) * 1.2)

    return max(candidates, key=priority, default=None)


def resolve_focus_fusion(focus_meta, config=None):
    """Return ``(focus_weight, focus_only)`` for BioCLIP view fusion.

    ``focusPolicy.enabled`` defaults to false so deploying this code alone
    preserves the pre-2026-12-20 behavior. When enabled, the detector's
    ``multipleBirds`` flag is not trusted by default: the 2026-12-19 audit
    found 34/36 flagged frames had fewer than two birds and 17/36 flagged
    frames had an unusable focus crop. Crop-only fusion is therefore opt-in
    via ``focusPolicy.multipleBirdsUseFocusOnly``.

    When enabled, low/mid-score crops get lower weight because their box/crop
    quality is much weaker; the original frame remains the primary view. Both
    the switch and weights can be changed from config without a code rollback.
    """
    meta = focus_meta or {}
    policy = (config or {}).get("focusPolicy") or {}
    try:
        score = float(meta.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if not bool(policy.get("enabled", False)):
        if meta.get("multipleBirds"):
            return 1.0, True
        return (0.65 if score >= FULL_FRAME_ACCEPT else 0.55), False
    if meta.get("multipleBirds") and bool(policy.get("multipleBirdsUseFocusOnly", False)):
        return 1.0, True
    if score >= FULL_FRAME_ACCEPT:
        key = "highScoreFocusWeight"
    elif score >= FOCUS_MID_SCORE_THRESHOLD:
        key = "midScoreFocusWeight"
    else:
        key = "lowScoreFocusWeight"
    try:
        weight = float(policy.get(key, DEFAULT_FOCUS_POLICY[key]))
    except (TypeError, ValueError):
        weight = DEFAULT_FOCUS_POLICY[key]
    return max(0.0, min(1.0, weight)), False


def count_distinct_detections(candidates, threshold=DETECTION_THRESHOLD):
    """Count non-overlapping detections above the score threshold."""
    kept = []
    for candidate in sorted(candidates, key=lambda item: float(item.get("score") or 0), reverse=True):
        if float(candidate.get("score") or 0) < threshold:
            continue
        box = candidate.get("box")
        if not box:
            continue
        duplicate = False
        for other in kept:
            other_box = other["box"]
            width = max(0.0, min(box[2], other_box[2]) - max(box[0], other_box[0]))
            height = max(0.0, min(box[3], other_box[3]) - max(box[1], other_box[1]))
            inter = width * height
            union = ((box[2] - box[0]) * (box[3] - box[1])
                     + (other_box[2] - other_box[0]) * (other_box[3] - other_box[1]) - inter)
            if union > 0 and inter / union > 0.4:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return len(kept)


def _active_box_verifier():
    """当前进程加载的框验证器；未启用或不可用时为 None。"""
    return _BOX_VERIFIER


def _verified_candidates(verifier, image, candidates):
    """Drop candidate boxes the verifier judges to be "not a bird".

    ``None`` verifier returns the same list object, so the detection flow is
    unchanged when the verifier is disabled.
    """
    if verifier is None or not candidates:
        return candidates
    return verifier.filter(image, candidates)


def detect_bird(image, focus_net):
    if focus_net is None:
        return None, 0, "model_unavailable"

    verifier = _active_box_verifier()
    if verifier is not None:
        verifier.begin_frame()
    width, height = image.size
    passes = 1
    full_candidates = _verified_candidates(
        verifier, image, infer_birds(image, focus_net))
    full_best = primary_detection(full_candidates, width, height)
    if full_best and full_best["score"] >= FULL_FRAME_ACCEPT:
        return full_best, passes, "full", count_distinct_detections(full_candidates)

    tiled = []
    seen_tiles = {}
    for fraction, tile_overlap in ZOOM_LEVELS:
        tile_width = min(width, max(DETECTION_INPUT_SIZE, round(width * fraction)))
        tile_height = min(height, max(DETECTION_INPUT_SIZE, round(height * fraction)))
        for top in positions(height, tile_height, tile_overlap):
            for left in positions(width, tile_width, tile_overlap):
                if left == 0 and top == 0 and tile_width == width and tile_height == height:
                    continue
                key = (left, top, tile_width, tile_height)
                cached = seen_tiles.get(key) if DETECT_DEDUP else None
                if cached is not None:
                    # Same pixels -> same network output. Extend with the very
                    # same translated candidates so `tiled`, `passes`, `break`
                    # and the returned best/source stay bit-identical.
                    tiled.extend(cached)
                    passes += 1
                    continue
                tile = image.crop((left, top, left + tile_width, top + tile_height))
                tile_candidates = infer_birds(tile, focus_net)
                passes += 1
                produced = []
                for candidate in tile_candidates:
                    box = candidate["box"]
                    produced.append({
                        "score": candidate["score"],
                        "box": [box[0] + left, box[1] + top, box[2] + left, box[3] + top],
                    })
                tiled.extend(produced)
                if DETECT_DEDUP:
                    seen_tiles[key] = produced
        if any(candidate["score"] >= 0.15 for candidate in tiled):
            break

    # ``full_best`` was verified above; only the tiled boxes are new.
    verified_tiled = _verified_candidates(verifier, image, tiled)
    all_candidates = ([full_best] if full_best else []) + verified_tiled
    best = primary_detection(all_candidates, width, height)
    return (best, passes, "zoom_tiles" if best in verified_tiled else "full" if best else "none",
            count_distinct_detections(all_candidates))


def create_focus_view(image, focus_net):
    started = time.perf_counter()
    detection, passes, source, bird_count = detect_bird(image, focus_net)
    width, height = image.size
    meta = {
        "modelAvailable": focus_net is not None,
        "source": source,
        "passes": passes,
        "score": None,
        "box": None,
        "birdOccupancy": 0.0,
        "focusUsed": False,
        "focusReason": "bird_not_detected",
        "birdCount": bird_count,
        "multipleBirds": bird_count > 1,
    }
    if _BOX_VERIFIER is not None:
        # Only present when the verifier is loaded, so disabled results stay identical.
        meta["boxVerifier"] = _BOX_VERIFIER.frame_stats()
    if not detection:
        meta["latencyMs"] = round((time.perf_counter() - started) * 1000)
        return None, meta

    box = detection["box"]
    box_width = max(1.0, box[2] - box[0])
    box_height = max(1.0, box[3] - box[1])
    occupancy = box_width * box_height / max(1, width * height)
    edge_margin_x = width * 0.02
    edge_margin_y = height * 0.02
    clipped_edges = int(sum((
        box[0] <= edge_margin_x,
        box[1] <= edge_margin_y,
        box[2] >= width - edge_margin_x,
        box[3] >= height - edge_margin_y,
    )))
    meta.update({
        "score": round(float(detection["score"]), 4),
        "box": [round(value) for value in box],
        "boxNorm": [
            round(float(box[0]) / max(1, width), 6),
            round(float(box[1]) / max(1, height), 6),
            round(float(box[2]) / max(1, width), 6),
            round(float(box[3]) / max(1, height), 6),
        ],
        "imageWidth": width,
        "imageHeight": height,
        "birdOccupancy": round(float(occupancy), 4),
        "clippedEdges": clipped_edges,
    })

    if occupancy >= FOCUS_MAX_OCCUPANCY or clipped_edges >= 2:
        meta["focusReason"] = "bird_already_large_or_clipped"
        meta["latencyMs"] = round((time.perf_counter() - started) * 1000)
        return None, meta

    side = max(box_width, box_height) * FOCUS_CONTEXT_FACTOR
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    left = max(0.0, min(width - side, center_x - side / 2))
    top = max(0.0, min(height - side, center_y - side / 2))
    right = min(float(width), left + side)
    bottom = min(float(height), top + side)
    focus = image.crop((round(left), round(top), round(right), round(bottom)))
    meta["focusUsed"] = True
    meta["focusReason"] = "small_or_distant_bird"
    meta["focusBox"] = [round(left), round(top), round(right), round(bottom)]
    meta["latencyMs"] = round((time.perf_counter() - started) * 1000)
    return focus, meta


DEFAULT_LOCAL_QUALITY = {
    "weights": {
        "detection": 25.0,
        "clarity": 25.0,
        "exposure": 15.0,
        "completeness": 15.0,
        "distance": 20.0,
    },
    "detectionRange": [DETECTION_THRESHOLD, FULL_FRAME_ACCEPT],
    "sharpnessRange": [20.0, 200.0],
    "occupancyTarget": 0.3,
}


def _local_quality_settings(settings):
    merged = {
        "weights": dict(DEFAULT_LOCAL_QUALITY["weights"]),
        "detectionRange": list(DEFAULT_LOCAL_QUALITY["detectionRange"]),
        "sharpnessRange": list(DEFAULT_LOCAL_QUALITY["sharpnessRange"]),
        "occupancyTarget": DEFAULT_LOCAL_QUALITY["occupancyTarget"],
    }
    if isinstance(settings, dict):
        weights = settings.get("weights")
        if isinstance(weights, dict):
            for key in merged["weights"]:
                if key in weights:
                    merged["weights"][key] = float(weights[key])
        for key in ("detectionRange", "sharpnessRange"):
            value = settings.get(key)
            if isinstance(value, (list, tuple)) and len(value) == 2:
                merged[key] = [float(value[0]), float(value[1])]
        for key in ("occupancyTarget",):
            if key in settings:
                merged[key] = float(settings[key])
    weights = merged["weights"]
    if any(value < 0 for value in weights.values()):
        raise ValueError("localQuality.weights must be non-negative")
    if abs(sum(weights.values()) - 100.0) > 1e-6:
        raise ValueError("localQuality.weights must sum to 100")
    return merged


def local_quality_score(image, focus_meta, settings=None):
    """Heuristic image-quality score (0-100) used only as a review hint.

    Components (configured under ``localQuality``):
    - detection 25: detector confidence, counted once;
    - clarity 25: Laplacian variance on a downscaled grayscale view;
    - exposure 15: mean-luminance deviation and clipped-pixel ratio;
    - completeness 15: how many image edges the bird box touches;
    - distance 20: bird occupancy, monotonic up to ``occupancyTarget``.

    Weights were calibrated on 300 labelled eval images (150 train / 150
    holdout): holdout AUC 0.736 vs 0.740 for the old formula, without the old
    duplicate detector weighting or the fake ``angle`` term.
    """
    import cv2

    quality = _local_quality_settings(settings)
    weights = quality["weights"]
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    if max(gray.shape) > 512:
        scale = 512 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luminance = float(gray.mean())
    dark_ratio = float((gray <= 18).mean())
    bright_ratio = float((gray >= 237).mean())

    detection_score = float(focus_meta.get("score") or 0)
    detect_low, detect_high = quality["detectionRange"]
    detection_factor = (
        max(0.0, min(1.0, (detection_score - detect_low) / (detect_high - detect_low)))
        if detect_high > detect_low
        else 0.0
    )
    sharp_low, sharp_high = quality["sharpnessRange"]
    clarity_factor = (
        max(0.0, min(1.0, (sharpness - sharp_low) / (sharp_high - sharp_low)))
        if sharp_high > sharp_low
        else 0.0
    )
    mean_penalty = max(0.0, min(1.0, (abs(mean_luminance - 128) - 25) / 90))
    clipping_penalty = max(0.0, min(1.0, (dark_ratio + bright_ratio) / 0.35))
    exposure_factor = max(0.0, min(1.0, 1 - mean_penalty * 0.65 - clipping_penalty * 0.55))
    clipped_edges = int(focus_meta.get("clippedEdges", 4))
    completeness_factor = max(0.0, min(1.0, 1 - clipped_edges * 0.2))
    occupancy = float(focus_meta.get("birdOccupancy") or 0)
    target = max(1e-6, float(quality["occupancyTarget"]))
    distance_factor = max(0.0, min(1.0, occupancy / target))

    total = (
        weights["detection"] * detection_factor
        + weights["clarity"] * clarity_factor
        + weights["exposure"] * exposure_factor
        + weights["completeness"] * completeness_factor
        + weights["distance"] * distance_factor
    )
    return max(0, min(100, round(total)))


def top_rows(scores, labels, common_names):
    order = np.argsort(scores)[::-1][:TOP_K]
    rows = []
    for rank, index in enumerate(order, 1):
        scientific_name = labels[int(index)]
        row = {
            "rank": rank,
            "scientificName": scientific_name,
            "commonName": common_names.get(scientific_name, scientific_name),
            "relativeProbability": round(float(scores[index]), 6),
        }
        rows.append(row)
    return rows


def supplemental_candidate_rows(scores, registry, top_k=TOP_K, region=None, region_priors=None, max_bonus=0.0, geographic_bonuses=None):
    geographic_bonuses = {k: v for k, v in (geographic_bonuses or {}).items() if v != 0}
    scores = np.asarray(scores, dtype=np.float32)
    species = registry["species"]
    if scores.ndim != 1 or len(scores) != len(species):
        raise ValueError(
            f"补充候选分数/物种数不对齐：scores={scores.shape}, species={len(species)}."
        )
    bonuses = {}
    if region and region_priors:
        bonuses = region_priors["regions"][region].get("species", {})
    adjusted = scores.copy()
    if bonuses:
        for index, item in enumerate(species):
            adjusted[index] += max_bonus * float(bonuses.get(item["stableId"], 0.0))

    if geographic_bonuses:
        for index, item in enumerate(species):
            adjusted[index] += geographic_bonuses.get(item["stableId"], 0.0)
    rows = []
    for index in np.argsort(adjusted)[::-1][:top_k]:
        item = species[int(index)]
        raw_score = float(scores[int(index)])
        bonus = max_bonus * float(bonuses.get(item["stableId"], 0.0)) if bonuses else 0.0
        rows.append({
            "rank": len(rows) + 1,
            "stableId": item["stableId"],
            "scientificName": item["scientificName"],
            "commonName": item["commonName"],
            "order": item["order"],
            "family": item["family"],
            "familyEnglishName": item["familyEnglishName"],
            "genus": item["genus"],
            "modelScientificName": item["scientificName"],
            "taxonomyMatchMethod": "avilist_missing_text_prompt_ensemble",
            "candidateSource": "avilist_supplemental_text",
            "scoreSpace": "bioclip_prompt_ensemble_cosine",
            "similarity": round(raw_score, 6),
            "regionBonus": round(bonus, 6),
            "adjustedSimilarity": round(raw_score + bonus + (geographic_bonuses or {}).get(item["stableId"], 0.0), 6),
            **({"geographicBonus": round(geographic_bonuses.get(item["stableId"], 0.0), 6)} if geographic_bonuses else {}),
        })
    return rows


def select_review_candidates(local_result):
    """候选统一入口：所有模块都从这里取复核候选，避免兜底链各写一套。"""
    global_result = (local_result or {}).get("globalBioCLIP") or {}
    return (
        global_result.get("reviewTop5")
        or global_result.get("reviewCandidates")
        or global_result.get("reviewTop3")
        or global_result.get("rawTop5")
        or global_result.get("regionAdjustedTop5")
        or []
    )


def merge_candidate_rows(primary_rows, supplemental_rows, score_key="similarity", limit=TOP_K):
    merged = []
    seen = set()
    for row in sorted(
        [
            *(
                {**item, "candidateSource": item.get("candidateSource", "tree_of_life_precomputed")}
                for item in (primary_rows or [])
            ),
            *(dict(item) for item in (supplemental_rows or [])),
        ],
        key=lambda item: (-float(item[score_key]), item["stableId"]),
    ):
        if row["stableId"] in seen:
            continue
        seen.add(row["stableId"])
        merged.append({**row, "rank": len(merged) + 1})
        if len(merged) == limit:
            break
    return merged


def build_review_shortlist(
    primary_rows,
    supplemental_rows,
    max_candidates=3,
    merge_mode="legacy_conflict_gate",
):
    primary_rows = list(primary_rows or [])
    supplemental_rows = list(supplemental_rows or [])
    default_rows = [
        {**row, "candidateSource": row.get("candidateSource", "tree_of_life_precomputed")}
        for row in primary_rows[:max_candidates]
    ]
    if not primary_rows or not supplemental_rows:
        return default_rows, {
            "conflict": False,
            "reason": "candidate_stream_unavailable",
            "gateStatus": "conservative_unvalidated",
            "autoRoutingEnabled": False,
        }

    primary_scores = [float(row["similarity"]) for row in primary_rows]
    if len(primary_scores) >= 2:
        mean_rank_step = (primary_scores[0] - primary_scores[-1]) / (len(primary_scores) - 1)
        extrapolated_floor = primary_scores[-1] - max(0.0, mean_rank_step)
    else:
        mean_rank_step = 0.0
        extrapolated_floor = primary_scores[0]
    supplemental_top = supplemental_rows[0]
    cross_family = bool(
        primary_rows[0].get("family")
        and supplemental_top.get("family")
        and primary_rows[0]["family"] != supplemental_top["family"]
    )
    competitive = float(supplemental_top["similarity"]) >= extrapolated_floor
    conflict = cross_family and competitive

    if merge_mode == "unified_score_topk":
        selected = merge_candidate_rows(
            primary_rows,
            supplemental_rows,
            score_key="similarity",
            limit=max_candidates,
        )
    elif merge_mode == "legacy_conflict_gate" and conflict:
        selected = [
            {**primary_rows[0], "candidateSource": primary_rows[0].get("candidateSource", "tree_of_life_precomputed")},
            *supplemental_rows[:2],
        ]
    elif merge_mode == "legacy_conflict_gate":
        selected = default_rows
    else:
        raise ValueError(f"Unsupported supplemental merge mode: {merge_mode}")
    seen = set()
    shortlist = []
    for row in selected:
        if row["stableId"] in seen:
            continue
        seen.add(row["stableId"])
        shortlist.append({**row, "rank": len(shortlist) + 1})
        if len(shortlist) == max_candidates:
            break

    return shortlist, {
        "conflict": conflict,
        "reason": (
            "unified_score_topk"
            if merge_mode == "unified_score_topk"
            else "cross_family_competitive_supplement"
            if conflict
            else "no_competitive_cross_family_supplement"
        ),
        "mergeMode": merge_mode,
        "gateStatus": "conservative_unvalidated",
        "autoRoutingEnabled": False,
        "primaryTop1Similarity": round(primary_scores[0], 6),
        "primaryExtrapolatedNextRankFloor": round(extrapolated_floor, 6),
        "primaryMeanRankStep": round(mean_rank_step, 6),
        "supplementalTop1Similarity": round(float(supplemental_top["similarity"]), 6),
        "supplementalTop1Family": supplemental_top.get("family"),
        "primaryTop1Family": primary_rows[0].get("family"),
    }


def route_scene(feature, focus_meta, model):
    prompt_scores = (feature @ model._scene_router_text.T)[0]
    scores = {
        category: float(prompt_scores[indices].mean())
        for category, indices in model._scene_router_groups.items()
    }
    bird_score = scores["bird"]
    squirrel_score = scores.get("squirrel", 0.0)
    intruder_categories = [name for name in scores if name != "bird"]
    intruder_category = (
        max(intruder_categories, key=lambda name: scores[name])
        if intruder_categories
        else "unknown"
    )
    intruder_score = scores.get(intruder_category, 0.0) if intruder_categories else 0.0
    bird_advantage = bird_score - intruder_score
    detection_score = float(focus_meta.get("score") or 0)

    if intruder_score - bird_score >= ROUTER_SQUIRREL_MARGIN:
        if intruder_score >= ROUTER_SQUIRREL_SCORE:
            route = "non_bird"
            reason = f"strong_{intruder_category}_semantic_evidence"
        else:
            route = "uncertain"
            reason = f"weak_{intruder_category}_semantic_evidence"
    elif detection_score >= FULL_FRAME_ACCEPT:
        route = "bird"
        reason = "strong_bird_detection"
    elif detection_score >= ROUTER_WEAK_BIRD_DETECTION and bird_advantage >= -0.015:
        route = "bird"
        reason = "bird_detection_and_semantic_support"
    else:
        route = "uncertain"
        reason = "insufficient_bird_evidence"

    return {
        "route": route,
        "reason": reason,
        "birdScore": round(bird_score, 6),
        "squirrelScore": round(squirrel_score, 6),
        "intruderScore": round(intruder_score, 6),
        "intruderCategory": intruder_category,
        "intruderScores": {name: round(value, 6) for name, value in scores.items() if name != "bird"},
        "birdAdvantage": round(bird_advantage, 6),
        "birdDetectionScore": round(detection_score, 6),
        "thresholds": {
            "squirrelMargin": ROUTER_SQUIRREL_MARGIN,
            "squirrelScore": ROUTER_SQUIRREL_SCORE,
            "strongBirdDetection": FULL_FRAME_ACCEPT,
            "weakBirdDetection": ROUTER_WEAK_BIRD_DETECTION,
        },
    }


def assess_risk(local_result, config):
    policy = config["localDecision"]
    focus = local_result["birdFocus"]
    rows = local_result["globalBioCLIP"]["regionAdjustedTop5"]
    blocking = []
    auxiliary = []
    route = local_result["sceneRouter"]["route"]
    if route != "bird":
        blocking.append("scene_" + route)
    if focus.get("box") is None:
        blocking.append("target_not_detected")
    elif float(focus.get("score") or 0) < float(policy["minimumDetectionScore"]):
        blocking.append("detection_unreliable")
    if int(focus.get("clippedEdges") or 0) > int(policy["maximumClippedEdges"]):
        blocking.append("bird_incomplete_or_clipped")
    if policy.get("requireViewAgreement") and focus.get("viewConsistency") == "conflict":
        blocking.append("original_focus_conflict")
    supplemental_coverage = local_result["globalBioCLIP"].get("supplementalCoverage") or {}
    if supplemental_coverage.get("conflict") and config.get("supplementalCandidates", {}).get(
        "blockOnCrossFamilyConflict", True
    ):
        blocking.append("taxonomy_coverage_cross_family_conflict")

    margin_threshold = policy.get("marginThreshold")
    margin = None
    if len(rows) >= 2:
        margin = float(rows[0]["adjustedSimilarity"] - rows[1]["adjustedSimilarity"])
    if margin_threshold is None:
        blocking.append("margin_threshold_not_calibrated")
    elif margin is None or margin < float(margin_threshold):
        blocking.append("candidate_margin_below_calibrated_threshold")

    top3_families = {row["family"] for row in rows[:3] if row.get("family")}
    if len(top3_families) > 1:
        auxiliary.append("top3_cross_family")
    if float(focus.get("birdOccupancy") or 0) >= 0.55:
        auxiliary.append("bird_large_in_frame")

    return {
        "needsReview": bool(blocking),
        "blockingReasons": blocking,
        "auxiliarySignals": auxiliary,
        "metrics": {
            "candidateMargin": round(margin, 6) if margin is not None else None,
            "marginThreshold": margin_threshold,
            "qualityScore": local_result["qualityScore"],
            "detectionScore": focus.get("score"),
            "birdOccupancy": focus.get("birdOccupancy"),
            "clippedEdges": focus.get("clippedEdges"),
            "supplementalTop1Similarity": supplemental_coverage.get("supplementalTop1Similarity"),
            "supplementalConflictFloor": supplemental_coverage.get("primaryExtrapolatedNextRankFloor"),
        },
        "policyVersion": config["version"],
        "calibration": policy.get("calibration"),
    }


def finalize_local_candidate(local_result, provisional_candidate, config):
    local_result["risk"] = assess_risk(local_result, config)
    if local_result["risk"]["needsReview"]:
        local_result["selectedCandidate"] = None
        local_result["candidateDisposition"] = "diagnostic_only"
    else:
        local_result["selectedCandidate"] = provisional_candidate
        local_result["candidateDisposition"] = "eligible_for_local_decision"
    return local_result


def base_boss_report(quality_score):
    return report_defaults(quality_score)


def uncertain_report(local_result, reason):
    report = base_boss_report(local_result["qualityScore"])
    focus = local_result["birdFocus"]
    route = local_result["sceneRouter"]["route"]
    if route == "bird":
        report["name"] = "Unknown Bird"
        report["bird"] = True
        report["animal"] = False
    elif route == "non_bird":
        report["name"] = "No Bird"
        report["bird"] = False
        report["animal"] = False
        report["describe"] = "The local router indicated a non-bird scene; no bird was identified."
    elif route == "uncertain" and focus.get("box") is None:
        detection_score = float((local_result.get("sceneRouter") or {}).get("birdDetectionScore") or 0)
        if detection_score < ROUTER_WEAK_BIRD_DETECTION:
            report["name"] = "No Bird"
            report["bird"] = False
            report["animal"] = False
            report["describe"] = "No bird was detected; the scene was judged to contain no bird."
    if reason == "target_not_detected" or focus.get("box") is None:
        if report["name"] == "Unknown":
            report["describe"] = "Target presence could not be verified; no species conclusion was made."
    elif report["name"] == "Unknown":
        report["describe"] = "Image evidence was insufficient to confirm presence or species."
    return report


def local_identified_report(local_result):
    candidate = local_result["selectedCandidate"]
    report = base_boss_report(local_result["qualityScore"])
    calibration = local_result["risk"]["calibration"] or {}
    empirical_precision = calibration.get("selectedPrecision")
    if empirical_precision is None:
        # Config only carries targetPrecision today; without the fallback the
        # local-direct confidence was 0.0 and every such result was dropped by
        # the low-confidence dirty filter.
        empirical_precision = calibration.get("targetPrecision")
    report.update({
        "canIdentify": True,
        "describe": "Original and focused BioCLIP views passed the calibrated local decision policy.",
        "categories": candidate["scientificName"],
        "name": candidate["commonName"],
        "bird": True,
        "confidence": round(float(empirical_precision or 0.0), 4),
    })
    return report


def _cached_focus(image_path, frame_detections):
    """取选帧阶段已算好的 focus，避免同一帧重复检测。"""
    if not frame_detections:
        return None, None, False
    entry = frame_detections.get(str(Path(image_path).resolve()))
    if not isinstance(entry, dict) or entry.get("focusMeta") is None:
        # A missing/partial cache entry must fall back to a real detection, not
        # hand focusMeta=None to local_quality_score (AttributeError).
        return None, None, False
    return entry.get("focus"), entry.get("focusMeta"), True


def detect_frame_focus(image_path, focus_net, frame_detections=None):
    """Detect the focus box for an extra frame without encoding its embedding."""
    from PIL import Image, ImageOps

    cached_focus, cached_meta, cached = _cached_focus(image_path, frame_detections)
    if cached:
        return cached_meta
    with Image.open(image_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    _focus, meta = create_focus_view(original, focus_net)
    return meta


def encode_frame_embedding(image_path, torch, preprocess, model, focus_net,
                           use_crop, frame_detections=None):
    """Encode one extra frame of the same event the same way the main frame is."""

    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    cached_focus, cached_meta, cached = _cached_focus(image_path, frame_detections)
    if cached:
        detected_focus, focus_meta = cached_focus, cached_meta
    else:
        detected_focus, focus_meta = create_focus_view(original, focus_net)
    focus = detected_focus if use_crop else None
    views = [original] + ([focus] if focus is not None else [])
    tensor = torch.stack([preprocess(view) for view in views]).to(
        getattr(model, "_inference_device", "cpu")
    )
    with _MODEL_SEMAPHORE, torch.inference_mode():
        features = torch.nn.functional.normalize(model.encode_image(tensor), dim=-1)
        if focus is not None:
            _focus_weight, focus_only = resolve_focus_fusion(
                focus_meta, getattr(model, "_pipeline_config", None) or {}
            )
            if focus_only:
                # Opt-in only: multiple birds in one frame, primary crop only.
                feature = features[1]
            else:
                focus_weight = _focus_weight
                feature = torch.nn.functional.normalize(
                    features[0] * (1 - focus_weight) + features[1] * focus_weight,
                    dim=-1,
                )
        else:
            feature = features[0]
    return feature.cpu().numpy(), focus_meta


@dataclass
class _FocusDetection:
    """读图与聚焦检测的产物。"""

    original: object  # 脱去 EXIF 方向的原图
    focus: object  # 实际参与编码的聚焦裁剪图；未启用裁剪或未检出鸟时为 None
    focus_meta: dict  # 聚焦检测元数据（检测框、得分、原因等）
    quality_score: int  # 本地画质分（0-100）
    fine_grained_settings: dict  # 细粒度细节视图配置


@dataclass
class _ViewEncoding:
    """视图编码融合的产物。"""

    view_features: object  # 各视图（原图、聚焦图）各自的特征向量，形状 [视图数, 维度]
    fused_feature: object  # 原图与聚焦图融合后的单帧特征向量，形状 [1, 维度]
    focus_weight: float  # 融合时聚焦图所占权重；没有聚焦图时为 0
    head_probabilities: object  # 闭集分类头输出的概率分布；未加载分类头时为 None
    image_embedding: object  # 融合特征转成的向量


@dataclass
class _FrameFusion:
    """多帧融合的产物。"""

    image_embedding: object  # 参与检索的帧向量；多帧时为逐维取最大值后的结果
    frame_embeddings: list  # 各帧向量，主帧在最前
    frame_focus: list  # 各帧的聚焦检测元数据，主帧在最前
    fusion_mode: str  # 多帧候选融合方式（multiFrame.candidateFusion）


@dataclass
class _ViewScores:
    """相似度计算的产物：各视图与两个候选库的相似度。"""

    baseline_global_scores: object  # 融合帧向量对主候选库
    baseline_supplemental_scores: object  # 融合帧向量对补充候选库
    original_scores: object  # 原图向量对主候选库
    supplemental_original_scores: object  # 原图向量对补充候选库
    focus_scores: object  # 聚焦图向量对主候选库；没有聚焦图时为 None
    supplemental_focus_scores: object  # 聚焦图向量对补充候选库；没有聚焦图时为 None


@dataclass
class _GeographicFilter:
    """地理硬过滤的产物。"""

    allowed_species_ids: object  # 地点所在网格内有分布记录的物种编号集合；未启用时为 None
    status: dict  # 地理硬过滤的状态说明


@dataclass
class _FineGrained:
    """细粒度细节视图的产物。"""

    detail_trigger_reason: str  # 是否生成细节视图及原因
    should_build_details: bool  # 是否生成了细节视图
    detail_views: list  # 生成的细节视图
    fine_global_scores: object  # 细节视图参与后的主候选库相似度；未生成时为 None
    fine_supplemental_scores: object  # 细节视图参与后的补充候选库相似度；未生成时为 None
    fine_grained_active: bool  # 细节视图相似度是否实际替换了基础相似度
    global_scores: object  # 后续检索实际使用的主候选库相似度
    supplemental_scores: object  # 后续检索实际使用的补充候选库相似度


@dataclass
class _CandidateSets:
    """候选行生成的产物：各种口径下的前几名候选行。"""

    max_bonus: float  # 地区加分上限
    primary_raw_rows: list  # 主候选库，原始相似度
    primary_adjusted_rows: list  # 主候选库，含地区加分
    primary_original_rows: list  # 主候选库，仅原图，含地区加分
    primary_original_raw_rows: list  # 主候选库，仅原图，原始相似度
    primary_focus_rows: list  # 主候选库，仅聚焦图，含地区加分；没有聚焦图时为 None
    primary_focus_raw_rows: list  # 主候选库，仅聚焦图，原始相似度；没有聚焦图时为 None
    supplemental_raw_rows: list  # 补充候选库，原始相似度
    supplemental_rows: list  # 补充候选库，含地区加分
    supplemental_original_raw_rows: list  # 补充候选库，仅原图，原始相似度
    supplemental_original_rows: list  # 补充候选库，仅原图，含地区加分
    supplemental_focus_raw_rows: list  # 补充候选库，仅聚焦图，原始相似度；没有聚焦图时为 None
    supplemental_focus_rows: list  # 补充候选库，仅聚焦图，含地区加分；没有聚焦图时为 None
    fine_grained_rows: list  # 细节视图相似度下的合并候选；没有细节视图时为 None


@dataclass
class _MergedCandidates:
    """候选合并的产物。"""

    merge_mode: str  # 候选合并方式（supplementalCandidates.mergeMode）
    raw_rows: list  # 原始相似度口径的候选
    adjusted_rows: list  # 含地区加分口径的候选
    original_raw_rows: list  # 仅原图、原始相似度口径的候选
    original_rows: list  # 仅原图、含地区加分口径的候选
    focus_raw_rows: list  # 仅聚焦图、原始相似度口径的候选；没有聚焦图时为 None
    focus_rows: list  # 仅聚焦图、含地区加分口径的候选；没有聚焦图时为 None


@dataclass
class _OpenSetCandidatePool:
    """开放集候选池的产物。"""

    settings: dict  # 开放集跳出配置
    pool: list  # 供大模型提出候选之外物种时参考的候选池；未启用时为空


@dataclass
class _ReviewShortlist:
    """复核短名单与地理加成的产物。"""

    review_max_candidates: int  # 短名单最多保留几个候选
    review_candidates: list  # 送给大模型复核的候选短名单
    supplemental_coverage: dict  # 补充候选覆盖情况
    geographic_bonuses: dict  # 地理先验给各物种的加分；没有可用地点时为空
    geographic_status: dict  # 地理加成的状态说明
    resolved_observation: dict  # 最终使用的位置信息（请求位置，否则取配置中的位置）


@dataclass
class _PrototypeRetrieval:
    """原型图库检索的产物。"""

    prototype_config: dict  # 原型图库配置
    prototype_rows: list  # 原型图库检索到的候选行
    prototype_status: dict  # 原型图库的加载状态


@dataclass
class _PrototypeFusion:
    """场景路由与原型融合的产物。"""

    scene_router: dict  # 场景路由结果
    bird_presence_gate: str  # 判定“有鸟”所依据的信号
    review_candidates: list  # 原型候选并入后的复核短名单
    prototype_fusion: dict  # 原型候选并入情况的说明


def _read_image_and_detect_focus(image_path, focus_net, use_crop, frame_detections, config):
    """读图与聚焦检测：取原图，复用或新算聚焦裁剪，并给出本地画质分。"""
    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    cached_focus, cached_meta, cached = _cached_focus(image_path, frame_detections)
    if cached:
        detected_focus, focus_meta = cached_focus, cached_meta
    else:
        detected_focus, focus_meta = create_focus_view(original, focus_net)
    focus = detected_focus if use_crop else None
    if not use_crop and detected_focus is not None:
        focus_meta = {**focus_meta, "focusUsed": False, "focusReason": "disabled_by_option"}
    quality_score = local_quality_score(original, focus_meta, config.get("localQuality"))
    fine_grained_settings = parse_fine_grained_settings(config)

    return _FocusDetection(
        original=original,
        focus=focus,
        focus_meta=focus_meta,
        quality_score=quality_score,
        fine_grained_settings=fine_grained_settings,
    )


def _encode_views(runtime, detection):
    """视图编码融合：原图与聚焦图各编码一次，再融合成单帧向量。"""
    torch, model, preprocess, head, logit_scale = runtime[:5]
    original, focus, focus_meta = detection.original, detection.focus, detection.focus_meta
    views = [original] + ([focus] if focus is not None else [])
    tensor = torch.stack([preprocess(view) for view in views]).to(
        getattr(model, "_inference_device", "cpu")
    )
    with _MODEL_SEMAPHORE, torch.inference_mode():
        view_features = torch.nn.functional.normalize(model.encode_image(tensor), dim=-1)
        focus_weight, focus_only = resolve_focus_fusion(
            focus_meta, getattr(model, "_pipeline_config", None) or {}
        )
        if focus is not None:
            if focus_only:
                # Opt-in only: multiple birds in one frame, primary crop only.
                fused_feature = view_features[1].unsqueeze(0)
            else:
                fused_feature = torch.nn.functional.normalize(
                    view_features[0] * (1 - focus_weight) + view_features[1] * focus_weight,
                    dim=-1,
                ).unsqueeze(0)
        else:
            focus_weight = 0.0
            fused_feature = view_features[0].unsqueeze(0)
        head_probabilities = None
        if head is not None:
            head_logits = logit_scale * head(fused_feature)
            head_probabilities = torch.softmax(head_logits, dim=-1).cpu().numpy()[0]

    image_embedding = fused_feature.cpu().numpy()[0]

    return _ViewEncoding(
        view_features=view_features,
        fused_feature=fused_feature,
        focus_weight=focus_weight,
        head_probabilities=head_probabilities,
        image_embedding=image_embedding,
    )


def _fuse_event_frames(runtime, encoding, detection, config, use_crop, extra_frames, frame_detections):
    """多帧融合：其余事件帧各自编码后，与主帧逐维取最大值。"""
    torch, model, preprocess, focus_net = runtime[0], runtime[1], runtime[2], runtime[-1]
    image_embedding = encoding.image_embedding
    focus_meta = detection.focus_meta
    frame_embeddings = [image_embedding]
    frame_focus = [focus_meta]
    fusion_mode = (config.get("multiFrame") or {}).get("candidateFusion", "embedding_max")
    if fusion_mode not in {"embedding_max", "score_mean", "primary_frame"}:
        raise ValueError("multiFrame.candidateFusion must be embedding_max, score_mean or primary_frame")
    for extra in extra_frames:
        if extra is None:
            continue
        if fusion_mode == "primary_frame":
            # Only the primary frame contributes to the candidate embedding, but
            # every event frame still needs detection metadata for the frame gate
            # and for the VLM event images.
            frame_focus.append(detect_frame_focus(extra, focus_net, frame_detections))
            continue
        extra_feature, extra_focus_meta = encode_frame_embedding(
            extra, torch, preprocess, model, focus_net, use_crop, frame_detections
        )
        frame_embeddings.append(extra_feature)
        frame_focus.append(extra_focus_meta)
    if len(frame_embeddings) > 1:
        # elementwise max keeps the strongest evidence from any frame instead of
        # averaging a good frame with a blurred or rear-view one
        image_embedding = np.max(np.stack(frame_embeddings), axis=0)
        image_embedding = image_embedding / max(
            float(np.linalg.norm(image_embedding)), 1e-12
        )

    return _FrameFusion(
        image_embedding=image_embedding,
        frame_embeddings=frame_embeddings,
        frame_focus=frame_focus,
        fusion_mode=fusion_mode,
    )


def _score_views(runtime, encoding, fusion, detection):
    """相似度计算：融合帧向量、原图向量、聚焦图向量分别对两个候选库算相似度。"""
    model, global_text = runtime[1], runtime[8]
    image_embedding, frame_embeddings = fusion.image_embedding, fusion.frame_embeddings
    focus, view_features = detection.focus, encoding.view_features
    fusion_mode = fusion.fusion_mode
    if len(frame_embeddings) > 1 and fusion_mode == "score_mean":
        frame_matrix = np.stack(frame_embeddings)
        baseline_global_scores = (global_text @ frame_matrix.T).mean(axis=1)
        baseline_supplemental_scores = (model._supplemental_text @ frame_matrix.T).mean(axis=1)
    else:
        baseline_global_scores = global_text @ image_embedding
        baseline_supplemental_scores = model._supplemental_text @ image_embedding
    original_scores = global_text @ view_features[0].cpu().numpy()
    supplemental_original_scores = model._supplemental_text @ view_features[0].cpu().numpy()
    focus_scores = global_text @ view_features[1].cpu().numpy() if focus is not None else None
    supplemental_focus_scores = (
        model._supplemental_text @ view_features[1].cpu().numpy()
        if focus is not None
        else None
    )

    return _ViewScores(
        baseline_global_scores=baseline_global_scores,
        baseline_supplemental_scores=baseline_supplemental_scores,
        original_scores=original_scores,
        supplemental_original_scores=supplemental_original_scores,
        focus_scores=focus_scores,
        supplemental_focus_scores=supplemental_focus_scores,
    )


def _apply_geographic_hard_filter(runtime, view_scores, observation, config):
    """地理硬过滤：有有效地点时，把当地没有分布记录的物种从各路相似度中屏蔽。"""
    model = runtime[1]
    baseline_global_scores = view_scores.baseline_global_scores
    baseline_supplemental_scores = view_scores.baseline_supplemental_scores
    original_scores = view_scores.original_scores
    supplemental_original_scores = view_scores.supplemental_original_scores
    focus_scores = view_scores.focus_scores
    supplemental_focus_scores = view_scores.supplemental_focus_scores
    # Hard geographic filter: when the device supplies a valid location, mask
    # every species without support in the containing distribution cell so the
    # local retrieval stage can only rank the regional avifauna. Missing
    # location / coverage gaps / tiny pools fall back to the full taxonomy.
    from geographic_prior import allowed_species as geographic_allowed_species

    geo_filter_observation = dict(observation or config.get("location") or {})
    geo_filter_ids, geo_filter_status = geographic_allowed_species(
        config.get("geographicPrior") or {},
        geo_filter_observation,
        root=Path(config["_path"]).parent,
        taxonomy_version=config.get("taxonomy", {}).get("version"),
    )
    if geo_filter_ids is not None:
        taxonomy_by_index = model._taxonomy_by_index
        valid_taxonomy_indices = model._valid_taxonomy_indices
        row_count = int(np.asarray(baseline_global_scores).shape[0])
        tax_mask = np.zeros(row_count, dtype=bool)
        allowed_registry_ids = set()
        for index in valid_taxonomy_indices:
            item = taxonomy_by_index.get(int(index))
            if item and str(item.get("stableId")) in geo_filter_ids:
                tax_mask[int(index)] = True
                allowed_registry_ids.add(str(item.get("stableId")))
        supplemental_ids = {
            str(item.get("stableId"))
            for item in (model._supplemental_registry.get("species") or [])
            if str(item.get("stableId")) in geo_filter_ids
        }
        supplemental_mask = np.asarray([
            str(item.get("stableId")) in geo_filter_ids
            for item in (model._supplemental_registry.get("species") or [])
        ], dtype=bool)
        effective_pool = len(allowed_registry_ids | supplemental_ids)
        min_effective = max(
            int((config.get("geographicPrior") or {}).get("minPoolSpecies", 20)),
            int((config.get("review") or {}).get("maxCandidates", 5)),
        )
        geo_filter_status.update({
            "maskedSpecies": int(len(valid_taxonomy_indices) - int(tax_mask.sum())),
            "allowedInRegistry": int(tax_mask.sum()),
            "supplementalAllowed": int(supplemental_mask.sum()),
            "effectivePoolSpecies": int(effective_pool),
        })
        if effective_pool < min_effective:
            # The asset had enough raw ids, but after joining them to the
            # model registries fewer than minPoolSpecies species are usable.
            # Keep the full taxonomy rather than ranking -1.0 sentinels.
            geo_filter_status.update({
                "applied": False,
                "reason": "effective_pool_too_small",
                "hardFiltering": False,
            })
            geo_filter_ids = None
        else:
            geo_filter_status.update({
                "applied": True,
                "reason": "hard_filter",
                "hardFiltering": True,
            })
            baseline_global_scores = np.where(tax_mask, baseline_global_scores, -1.0)
            original_scores = np.where(tax_mask, original_scores, -1.0)
            if focus_scores is not None:
                focus_scores = np.where(tax_mask, focus_scores, -1.0)
            baseline_supplemental_scores = np.where(
                supplemental_mask, baseline_supplemental_scores, -1.0
            )
            supplemental_original_scores = np.where(
                supplemental_mask, supplemental_original_scores, -1.0
            )
            if supplemental_focus_scores is not None:
                supplemental_focus_scores = np.where(
                    supplemental_mask, supplemental_focus_scores, -1.0
                )

    return (
        _ViewScores(
            baseline_global_scores=baseline_global_scores,
            baseline_supplemental_scores=baseline_supplemental_scores,
            original_scores=original_scores,
            supplemental_original_scores=supplemental_original_scores,
            focus_scores=focus_scores,
            supplemental_focus_scores=supplemental_focus_scores,
        ),
        _GeographicFilter(
            allowed_species_ids=geo_filter_ids,
            status=geo_filter_status,
        ),
    )


def _build_fine_grained_detail_views(runtime, detection, view_scores):
    """细粒度细节视图：原图与聚焦图首选不一致时，放大局部再看一遍。"""
    torch, model, preprocess, global_text = runtime[0], runtime[1], runtime[2], runtime[8]
    focus, fine_grained_settings = detection.focus, detection.fine_grained_settings
    baseline_global_scores, baseline_supplemental_scores = (
        view_scores.baseline_global_scores, view_scores.baseline_supplemental_scores
    )
    original_scores, focus_scores = view_scores.original_scores, view_scores.focus_scores
    detail_trigger_reason = "disabled"
    should_build_details = False
    if fine_grained_settings["enabled"] and focus is not None:
        if fine_grained_settings["triggerMode"] == "always":
            should_build_details = True
            detail_trigger_reason = "always"
        else:
            original_top_index = int(np.argmax(original_scores))
            focus_top_index = int(np.argmax(focus_scores))
            should_build_details = original_top_index != focus_top_index
            detail_trigger_reason = (
                "view_conflict" if should_build_details else "view_agreement"
            )
    elif fine_grained_settings["enabled"]:
        detail_trigger_reason = "focus_unavailable"

    detail_views = (
        build_detail_views(
            focus,
            crop_fraction=fine_grained_settings["cropFraction"],
            minimum_side=fine_grained_settings["minimumSide"],
        )
        if should_build_details
        else []
    )
    fine_global_scores = None
    fine_supplemental_scores = None
    if detail_views:
        detail_tensor = torch.stack(
            [preprocess(item["image"]) for item in detail_views]
        ).to(getattr(model, "_inference_device", "cpu"))
        with _MODEL_SEMAPHORE, torch.inference_mode():
            detail_embeddings = torch.nn.functional.normalize(
                model.encode_image(detail_tensor), dim=-1
            ).cpu().numpy()
        fine_global_scores = aggregate_scores(
            baseline_global_scores,
            global_text @ detail_embeddings.T,
            detail_weight=fine_grained_settings["detailWeight"],
            top_views=fine_grained_settings["topViews"],
        )
        fine_supplemental_scores = aggregate_scores(
            baseline_supplemental_scores,
            model._supplemental_text @ detail_embeddings.T,
            detail_weight=fine_grained_settings["detailWeight"],
            top_views=fine_grained_settings["topViews"],
        )
    fine_grained_active = bool(
        detail_views and fine_grained_settings["mode"] == "rerank"
    )
    global_scores = fine_global_scores if fine_grained_active else baseline_global_scores
    supplemental_scores = (
        fine_supplemental_scores
        if fine_grained_active
        else baseline_supplemental_scores
    )

    return _FineGrained(
        detail_trigger_reason=detail_trigger_reason,
        should_build_details=should_build_details,
        detail_views=detail_views,
        fine_global_scores=fine_global_scores,
        fine_supplemental_scores=fine_supplemental_scores,
        fine_grained_active=fine_grained_active,
        global_scores=global_scores,
        supplemental_scores=supplemental_scores,
    )


def _retrieve_prototype_candidates(runtime, encoding, fusion, geo_filter):
    """原型图库检索：用帧向量在实拍图库里找最像的物种。"""
    model = runtime[1]
    image_embedding, view_features = fusion.image_embedding, encoding.view_features
    geo_filter_ids = geo_filter.allowed_species_ids
    prototype_started = time.perf_counter()
    prototype_gallery = getattr(model, "_image_prototype_gallery", None)
    prototype_config = getattr(model, "_image_prototype_config", {}) or {}
    prototype_query_view = prototype_config.get("queryView", "combined")
    if prototype_query_view == "combined":
        prototype_query = image_embedding
    elif prototype_query_view == "original":
        prototype_query = view_features[0].cpu().numpy()
    else:
        raise ValueError(
            f"Unsupported image prototype query view: {prototype_query_view}"
        )
    prototype_rows = score_prototype_candidates(
        prototype_query,
        prototype_gallery,
        top_k=int(prototype_config.get("maxCandidates", TOP_K)),
    )
    if geo_filter_ids is not None:
        # Gallery candidates obey the same hard regional mask as text retrieval.
        prototype_rows = [
            row for row in prototype_rows if row["stableId"] in geo_filter_ids
        ]
    prototype_status = dict(
        getattr(
            model,
            "_image_prototype_status",
            {"available": False, "reason": "not_configured"},
        )
    )
    prototype_status["scoreLatencyMs"] = round(
        (time.perf_counter() - prototype_started) * 1000
    )
    prototype_status["queryView"] = prototype_query_view

    return _PrototypeRetrieval(
        prototype_config=prototype_config,
        prototype_rows=prototype_rows,
        prototype_status=prototype_status,
    )


def _build_candidate_sets(runtime, region, config, view_scores, fine_grained):
    """候选行生成：按原图/聚焦图/融合帧、是否加地区加分、是否用细节视图，各排一次前几名。"""
    model = runtime[1]
    original_scores, supplemental_original_scores = (
        view_scores.original_scores, view_scores.supplemental_original_scores
    )
    focus_scores, supplemental_focus_scores = view_scores.focus_scores, view_scores.supplemental_focus_scores
    global_scores, supplemental_scores = fine_grained.global_scores, fine_grained.supplemental_scores
    fine_global_scores, fine_supplemental_scores = (
        fine_grained.fine_global_scores, fine_grained.fine_supplemental_scores
    )
    max_bonus = float(config["region"]["maxBonus"])
    primary_raw_rows = candidate_rows(
        global_scores, model._taxonomy_by_index, model._valid_taxonomy_indices, TOP_K
    )
    primary_adjusted_rows = candidate_rows(
        global_scores, model._taxonomy_by_index, model._valid_taxonomy_indices, TOP_K,
        region=region, region_priors=model._region_priors, max_bonus=max_bonus,
    )
    primary_original_rows = candidate_rows(
        original_scores, model._taxonomy_by_index, model._valid_taxonomy_indices, TOP_K,
        region=region, region_priors=model._region_priors, max_bonus=max_bonus,
    )
    primary_original_raw_rows = candidate_rows(
        original_scores, model._taxonomy_by_index, model._valid_taxonomy_indices, TOP_K
    )
    primary_focus_rows = candidate_rows(
        focus_scores, model._taxonomy_by_index, model._valid_taxonomy_indices, TOP_K,
        region=region, region_priors=model._region_priors, max_bonus=max_bonus,
    ) if focus_scores is not None else None
    primary_focus_raw_rows = candidate_rows(
        focus_scores, model._taxonomy_by_index, model._valid_taxonomy_indices, TOP_K
    ) if focus_scores is not None else None
    supplemental_raw_rows = supplemental_candidate_rows(
        supplemental_scores, model._supplemental_registry, TOP_K
    )
    supplemental_rows = supplemental_candidate_rows(
        supplemental_scores, model._supplemental_registry, TOP_K,
        region=region, region_priors=model._region_priors, max_bonus=max_bonus,
    )
    supplemental_original_raw_rows = supplemental_candidate_rows(
        supplemental_original_scores, model._supplemental_registry, TOP_K
    )
    supplemental_original_rows = supplemental_candidate_rows(
        supplemental_original_scores, model._supplemental_registry, TOP_K,
        region=region, region_priors=model._region_priors, max_bonus=max_bonus,
    )
    supplemental_focus_raw_rows = supplemental_candidate_rows(
        supplemental_focus_scores, model._supplemental_registry, TOP_K
    ) if supplemental_focus_scores is not None else None
    supplemental_focus_rows = supplemental_candidate_rows(
        supplemental_focus_scores, model._supplemental_registry, TOP_K,
        region=region, region_priors=model._region_priors, max_bonus=max_bonus,
    ) if supplemental_focus_scores is not None else None

    fine_grained_rows = None
    if fine_global_scores is not None:
        fine_primary_rows = candidate_rows(
            fine_global_scores,
            model._taxonomy_by_index,
            model._valid_taxonomy_indices,
            TOP_K,
            region=region,
            region_priors=model._region_priors,
            max_bonus=max_bonus,
        )
        fine_supplemental_rows = supplemental_candidate_rows(
            fine_supplemental_scores,
            model._supplemental_registry,
            TOP_K,
            region=region,
            region_priors=model._region_priors,
            max_bonus=max_bonus,
        )
        fine_grained_rows = merge_candidate_rows(
            fine_primary_rows,
            fine_supplemental_rows,
            score_key="adjustedSimilarity",
        )

    return _CandidateSets(
        max_bonus=max_bonus,
        primary_raw_rows=primary_raw_rows,
        primary_adjusted_rows=primary_adjusted_rows,
        primary_original_rows=primary_original_rows,
        primary_original_raw_rows=primary_original_raw_rows,
        primary_focus_rows=primary_focus_rows,
        primary_focus_raw_rows=primary_focus_raw_rows,
        supplemental_raw_rows=supplemental_raw_rows,
        supplemental_rows=supplemental_rows,
        supplemental_original_raw_rows=supplemental_original_raw_rows,
        supplemental_original_rows=supplemental_original_rows,
        supplemental_focus_raw_rows=supplemental_focus_raw_rows,
        supplemental_focus_rows=supplemental_focus_rows,
        fine_grained_rows=fine_grained_rows,
    )


def _merge_candidates(candidate_sets, config):
    """候选合并：按配置把主候选库与补充候选库的候选行合成一份。"""
    primary_raw_rows, primary_adjusted_rows = (
        candidate_sets.primary_raw_rows, candidate_sets.primary_adjusted_rows
    )
    primary_original_raw_rows, primary_original_rows = (
        candidate_sets.primary_original_raw_rows, candidate_sets.primary_original_rows
    )
    primary_focus_raw_rows, primary_focus_rows = (
        candidate_sets.primary_focus_raw_rows, candidate_sets.primary_focus_rows
    )
    supplemental_raw_rows, supplemental_rows = (
        candidate_sets.supplemental_raw_rows, candidate_sets.supplemental_rows
    )
    supplemental_original_raw_rows, supplemental_original_rows = (
        candidate_sets.supplemental_original_raw_rows, candidate_sets.supplemental_original_rows
    )
    supplemental_focus_raw_rows, supplemental_focus_rows = (
        candidate_sets.supplemental_focus_raw_rows, candidate_sets.supplemental_focus_rows
    )
    merge_mode = config["supplementalCandidates"].get("mergeMode", "legacy_conflict_gate")
    if merge_mode == "unified_score_topk":
        raw_rows = merge_candidate_rows(primary_raw_rows, supplemental_raw_rows)
        adjusted_rows = merge_candidate_rows(
            primary_adjusted_rows,
            supplemental_rows,
            score_key="adjustedSimilarity",
        )
        original_raw_rows = merge_candidate_rows(
            primary_original_raw_rows, supplemental_original_raw_rows
        )
        original_rows = merge_candidate_rows(
            primary_original_rows,
            supplemental_original_rows,
            score_key="adjustedSimilarity",
        )
        focus_raw_rows = (
            merge_candidate_rows(primary_focus_raw_rows, supplemental_focus_raw_rows)
            if primary_focus_raw_rows is not None
            else None
        )
        focus_rows = (
            merge_candidate_rows(
                primary_focus_rows,
                supplemental_focus_rows,
                score_key="adjustedSimilarity",
            )
            if primary_focus_rows is not None
            else None
        )
    elif merge_mode == "legacy_conflict_gate":
        raw_rows = primary_raw_rows
        adjusted_rows = primary_adjusted_rows
        original_raw_rows = primary_original_raw_rows
        original_rows = primary_original_rows
        focus_raw_rows = primary_focus_raw_rows
        focus_rows = primary_focus_rows
    else:
        raise ValueError(f"Unsupported supplemental merge mode: {merge_mode}")

    return _MergedCandidates(
        merge_mode=merge_mode,
        raw_rows=raw_rows,
        adjusted_rows=adjusted_rows,
        original_raw_rows=original_raw_rows,
        original_rows=original_rows,
        focus_raw_rows=focus_raw_rows,
        focus_rows=focus_rows,
    )


def _build_open_set_pool(runtime, config, fine_grained, merge_mode, geo_filter=None):
    """开放集候选池：启用开放集跳出时，取更大的候选范围供大模型提出候选之外的物种。"""
    model = runtime[1]
    global_scores, supplemental_scores = fine_grained.global_scores, fine_grained.supplemental_scores
    open_set_config = dict(config.get("openSetEscape") or {})
    open_set_pool = []
    if bool(open_set_config.get("enabled", False)):
        open_set_pool_size = int(open_set_config.get("maximumBioCLIPRank", 50))
        if not 6 <= open_set_pool_size <= 100:
            raise ValueError(
                "openSetEscape.maximumBioCLIPRank must be between 6 and 100"
            )
        primary_open_set_rows = candidate_rows(
            global_scores,
            model._taxonomy_by_index,
            model._valid_taxonomy_indices,
            open_set_pool_size,
        )
        supplemental_open_set_rows = supplemental_candidate_rows(
            supplemental_scores,
            model._supplemental_registry,
            open_set_pool_size,
        )
        open_set_pool = (
            merge_candidate_rows(
                primary_open_set_rows,
                supplemental_open_set_rows,
                limit=open_set_pool_size,
            )
            if merge_mode == "unified_score_topk"
            else primary_open_set_rows
        )
        allowed_ids = (
            getattr(geo_filter, "allowed_species_ids", None)
            if geo_filter is not None else None
        )
        if allowed_ids is not None:
            # Hard geographic filter: masked rows must not occupy ranks in the
            # open-set pool (otherwise a non-local species could be treated as
            # a local top-10 proposal, and a local species' rank would be
            # diluted by -1.0 sentinels).
            open_set_pool = [
                {**row, "rank": index}
                for index, row in enumerate(
                    (row for row in open_set_pool if row.get("stableId") in allowed_ids),
                    1,
                )
            ]

    return _OpenSetCandidatePool(settings=open_set_config, pool=open_set_pool)


def _select_review_shortlist(runtime, config, observation, candidate_sets, merged, fine_grained, geo_filter):
    """复核短名单与地理加成：先取复核候选，再按地点分布给当地物种加分重排。"""
    model = runtime[1]
    primary_raw_rows, supplemental_raw_rows = (
        candidate_sets.primary_raw_rows, candidate_sets.supplemental_raw_rows
    )
    merge_mode = merged.merge_mode
    global_scores, supplemental_scores = fine_grained.global_scores, fine_grained.supplemental_scores
    geo_filter_status = geo_filter.status
    review_max_candidates = int(config["review"].get("maxCandidates", 3))
    if not 1 <= review_max_candidates <= TOP_K:
        raise ValueError(f"review.maxCandidates must be between 1 and {TOP_K}")
    review_candidates, supplemental_coverage = build_review_shortlist(
        primary_raw_rows,
        supplemental_raw_rows,
        max_candidates=review_max_candidates,
        merge_mode=merge_mode,
    )
    from geographic_prior import geographic_support
    # Request overrides replace, never mutate or partially merge shared location.
    resolved_observation = dict(config.get("location") or {}) if observation is None else dict(observation)
    geo_bonuses, geo_status = geographic_support(
        config.get("geographicPrior") or {}, resolved_observation,
        root=Path(config["_path"]).parent,
        taxonomy_version=config.get("taxonomy", {}).get("version"),
    )
    if geo_bonuses:
        geo_primary = candidate_rows(
            global_scores, model._taxonomy_by_index, model._valid_taxonomy_indices,
            review_max_candidates, geographic_bonuses=geo_bonuses,
        )
        geo_supplemental = supplemental_candidate_rows(
            supplemental_scores, model._supplemental_registry,
            review_max_candidates, geographic_bonuses=geo_bonuses,
        )
        # Before-TopK support can recall a local species outside raw Top5.
        # Keep pure visual rankings/margins and all automatic gates untouched.
        review_candidates = merge_candidate_rows(
            geo_primary, geo_supplemental if merge_mode == "unified_score_topk" else [],
            score_key="adjustedSimilarity", limit=review_max_candidates,
        )
    hard_applied = bool(geo_filter_status.get("applied"))
    if hard_applied:
        # ``geographic_support`` reports the soft-bonus path (applied=false when
        # maxBonus=0). A hard filter is the primary geographic mechanism now,
        # so its status must not be merged as a contradictory "soft, not
        # applied, but hardFiltering=true" object.
        geo_status.update({
            "applied": True,
            "reason": "hard_filter",
            "mode": "review_retrieval_hard_filter",
        })
    elif geo_filter_status.get("reason") in {
        "effective_pool_too_small", "pool_too_small",
    }:
        geo_status["reason"] = geo_filter_status["reason"]
    if geo_filter_status.get("filterMode") == "hard":
        geo_status["mode"] = "review_retrieval_hard_filter"
    geo_status["retrievalScope"] = (
        "global_candidates" if hard_applied else "review_shortlist_only"
    )
    geo_status["visualScoresUnchanged"] = not hard_applied
    geo_status["filterMode"] = geo_filter_status.get("filterMode")
    geo_status["filter"] = {
        "applied": hard_applied,
        "reason": geo_filter_status.get("reason"),
        "cellId": geo_filter_status.get("cellId"),
        "poolSpecies": geo_filter_status.get("poolSpecies"),
        "minPoolSpecies": geo_filter_status.get("minPoolSpecies"),
        "maskedSpecies": geo_filter_status.get("maskedSpecies"),
        "allowedInRegistry": geo_filter_status.get("allowedInRegistry"),
        "supplementalAllowed": geo_filter_status.get("supplementalAllowed"),
        "effectivePoolSpecies": geo_filter_status.get("effectivePoolSpecies"),
    }
    geo_status["hardFiltering"] = hard_applied

    return _ReviewShortlist(
        review_max_candidates=review_max_candidates,
        review_candidates=review_candidates,
        supplemental_coverage=supplemental_coverage,
        geographic_bonuses=geo_bonuses,
        geographic_status=geo_status,
        resolved_observation=resolved_observation,
    )


def _route_scene_and_fuse_prototype(runtime, encoding, detection, shortlist, prototype):
    """场景路由与原型融合：判断画面是不是鸟，并按配置把原型候选并入复核短名单。"""
    model = runtime[1]
    fused_feature = encoding.fused_feature
    focus_meta = detection.focus_meta
    review_candidates, review_max_candidates = (
        shortlist.review_candidates, shortlist.review_max_candidates
    )
    prototype_config, prototype_rows = prototype.prototype_config, prototype.prototype_rows
    scene_router = route_scene(fused_feature, focus_meta, model)
    prototype_bird_gate = prototype_config.get(
        "birdPresenceGate", "scene_router"
    )
    if prototype_bird_gate == "scene_router":
        prototype_bird_present = scene_router.get("route") == "bird"
    elif prototype_bird_gate == "detector":
        prototype_bird_present = (
            float(focus_meta.get("score") or 0) >= DETECTION_THRESHOLD
        )
    elif prototype_bird_gate == "not_non_bird":
        prototype_bird_present = scene_router.get("route") != "non_bird"
    else:
        raise ValueError(
            f"Unsupported image prototype bird-presence gate: {prototype_bird_gate}"
        )
    review_candidates, prototype_fusion = fuse_review_candidates(
        review_candidates,
        prototype_rows,
        max_candidates=review_max_candidates,
        mode=prototype_config.get("mode", "diagnostic"),
        maximum_injected=int(
            prototype_config.get("maximumInjectedCandidates", 1)
        ),
        calibration_status=prototype_config.get(
            "calibrationStatus", "not_calibrated"
        ),
        allowed_stable_ids=prototype_config.get("allowedStableIds") or [],
        minimum_similarity=prototype_config.get("minimumSimilarity"),
        minimum_margin=prototype_config.get("minimumMargin"),
        requires_bird_presence=bool(
            prototype_config.get("requiresBirdPresence", False)
        ),
        bird_present=prototype_bird_present,
    )
    prototype_fusion["birdPresenceGate"] = prototype_bird_gate

    return _PrototypeFusion(
        scene_router=scene_router,
        bird_presence_gate=prototype_bird_gate,
        review_candidates=review_candidates,
        prototype_fusion=prototype_fusion,
    )


def _assemble_local_result(
    image_path, runtime, region, config, extra_frames, started, detection, encoding, fusion,
    fine_grained, candidate_sets, merged, open_set, shortlist, routed, prototype,
):
    """组装 local_result：把前面各阶段的产物按固定键顺序汇成一份字典。"""
    model, classes, common_names = runtime[1], runtime[5], runtime[7]
    original, focus, focus_meta, quality_score = (
        detection.original, detection.focus, detection.focus_meta, detection.quality_score
    )
    fine_grained_settings = detection.fine_grained_settings
    focus_weight, head_probabilities = encoding.focus_weight, encoding.head_probabilities
    frame_embeddings, frame_focus, fusion_mode = (
        fusion.frame_embeddings, fusion.frame_focus, fusion.fusion_mode
    )
    detail_trigger_reason, should_build_details, detail_views, fine_grained_active = (
        fine_grained.detail_trigger_reason, fine_grained.should_build_details,
        fine_grained.detail_views, fine_grained.fine_grained_active,
    )
    max_bonus, fine_grained_rows = candidate_sets.max_bonus, candidate_sets.fine_grained_rows
    primary_raw_rows, primary_adjusted_rows = (
        candidate_sets.primary_raw_rows, candidate_sets.primary_adjusted_rows
    )
    supplemental_raw_rows, supplemental_rows = (
        candidate_sets.supplemental_raw_rows, candidate_sets.supplemental_rows
    )
    merge_mode, raw_rows, adjusted_rows = merged.merge_mode, merged.raw_rows, merged.adjusted_rows
    original_raw_rows, original_rows = merged.original_raw_rows, merged.original_rows
    focus_raw_rows, focus_rows = merged.focus_raw_rows, merged.focus_rows
    open_set_config, open_set_pool = open_set.settings, open_set.pool
    review_max_candidates = shortlist.review_max_candidates
    supplemental_coverage, geo_status = shortlist.supplemental_coverage, shortlist.geographic_status
    resolved_observation = shortlist.resolved_observation
    scene_router, prototype_bird_gate = routed.scene_router, routed.bird_presence_gate
    review_candidates, prototype_fusion = routed.review_candidates, routed.prototype_fusion
    prototype_config, prototype_rows, prototype_status = (
        prototype.prototype_config, prototype.prototype_rows, prototype.prototype_status
    )
    provisional_candidate = {
        **adjusted_rows[0],
        "reason": "region_soft_adjusted_top1" if region and region != "GLOBAL" else "global_bioclip_top1",
        "classifierHeadChangedGlobalTop1": False,
    }
    original_id = original_rows[0]["stableId"]
    focus_id = focus_rows[0]["stableId"] if focus_rows else None
    view_consistency = "agree" if focus_id == original_id else "conflict" if focus_id else "single_view"
    local_result = {
        "image": str(Path(image_path).resolve()),
        "qualityScore": quality_score,
        "sceneRouter": scene_router,
        "provisionalCandidate": provisional_candidate,
        "selectedCandidate": None,
        "candidateDisposition": "pending_risk_assessment",
        "birdFocus": {
            **focus_meta,
            "focusWeight": focus_weight,
            "viewConsistency": view_consistency,
            "originalTop1": original_rows[0],
            "focusTop1": focus_rows[0] if focus_rows else None,
        },
        # Per-frame detection boxes (best frame first). The review stage reuses
        # them to send background-removed close-ups instead of full frames.
        "frameFocus": frame_focus,
        "experimentalClassifierHead": (
            {
                "enabled": True,
                "scope": f"closed_set_{len(classes)}_species",
                "decisionRole": "baseline_only",
                "top5": top_rows(head_probabilities, classes, common_names),
                "warning": "闭集分类头仅保留为对照基线，不参与最终候选重排。",
            }
            if head_probabilities is not None
            else {
                "enabled": False,
                "decisionRole": "disabled",
                "warning": "当前模型未加载兼容的闭集分类头。",
            }
        ),
        "globalBioCLIP": {
            "scope": (
                "avilist_unified_"
                f"{len({item['stableId'] for item in model._taxonomy_registry['species']}) + model._supplemental_registry['count']}"
                "_species"
                if merge_mode == "unified_score_topk"
                else f"avilist_mapped_{model._taxonomy_registry['matchedCount']}_model_rows"
            ),
            "taxonomyVersion": model._taxonomy_registry["version"],
            "rawTop5": raw_rows,
            "regionAdjustedTop5": adjusted_rows,
            "originalRawTop5": original_raw_rows,
            "originalTop5": original_rows,
            "focusRawTop5": focus_raw_rows,
            "focusTop5": focus_rows,
            "supplementalScope": f"avilist_missing_{model._supplemental_registry['count']}_species",
            "primaryRawTop5": primary_raw_rows,
            "primaryRegionAdjustedTop5": primary_adjusted_rows,
            "supplementalRawTop5": supplemental_raw_rows,
            "supplementalRegionAdjustedTop5": supplemental_rows,
            "reviewCandidates": review_candidates,
            "reviewTop5": review_candidates,
            "reviewTop3": review_candidates[:3],
            "openSetCandidatePool": open_set_pool,
            "supplementalCoverage": supplemental_coverage,
        },
        "imagePrototypeRetrieval": {
            **prototype_status,
            "birdPresenceGate": prototype_bird_gate,
            "decisionRole": (
                "review_candidate_expansion"
                if prototype_config.get("mode")
                in {"candidate_injection", "experimental_candidate_injection"}
                else "diagnostic_only"
            ),
            "topCandidates": prototype_rows,
            "fusion": prototype_fusion,
        },
        "singleImageFineGrained": {
            **fine_grained_settings,
            "active": fine_grained_active,
            "reason": (
                "detail_views_reranked_candidates"
                if fine_grained_active
                else "shadow_mode"
                if detail_views
                else "focus_unavailable_or_too_small"
                if detail_trigger_reason == "focus_unavailable" or should_build_details
                else "view_agreement_skipped"
                if detail_trigger_reason == "view_agreement"
                else "disabled"
            ),
            "triggerReason": detail_trigger_reason,
            "detailViews": [
                {"name": item["name"], "box": item["box"]}
                for item in detail_views
            ],
            "top5": fine_grained_rows,
        },
        "region": {
            "enabled": region is not None,
            "code": region,
            "mode": config["region"]["mode"] if region else "off",
            "maxBonus": max_bonus if region else 0.0,
        },
        "pipelineConfig": {
            "version": config["version"],
            "path": config["_path"],
            "reviewMinimumSupportingFeatures": config["review"]["minimumSupportingFeatures"],
            "reviewForceCandidate": bool(config["review"].get("forceCandidate", False)),
            "reviewForceAllowsUnknown": bool(config["review"].get("forceAllowsUnknown", False)),
            "reviewMaxCandidates": review_max_candidates,
            "reviewTimeoutSeconds": config["review"].get("timeoutSeconds"),
            "identificationCards": resolve_card_settings(config),
            "knowledgeGraph": resolve_knowledge_graph_settings(config),
            "openSetEscape": open_set_config,
        },
        "location": resolved_observation,
        "geographicPrior": geo_status,
        "candidateTraits": [
            {
                "stableId": row.get("stableId"),
                "rank": index + 1,
                "scientificName": row.get("scientificName"),
                "traitText": trait,
            }
            for index, row in enumerate(review_candidates)
            if (trait := getattr(model, "_text_override_traits", {}).get(str(row.get("stableId"))))
        ],
        "latencyMs": round((time.perf_counter() - started) * 1000),
    }
    finalize_local_candidate(local_result, provisional_candidate, config)
    if len(frame_focus) > 1:
        local_result["frameFusion"] = {
            "mode": fusion_mode,
            "frames": len(frame_focus),
            "embeddedFrames": len(frame_embeddings),
            "extraFrames": [str(path) for path in extra_frames if path is not None],
        }
    return local_result, original, focus


def analyze_local(image_path, runtime, region=None, use_crop=True,
                  extra_frames=(), observation=None, frame_detections=None):
    """本地识别主链路，返回 ``(local_result, original, focus)``。

    下面的调用顺序就是各个阶段的执行顺序，每个阶段只读取前面阶段的产物：
    读图与聚焦检测 → 视图编码融合 → 多帧融合 → 相似度计算 → 地理硬过滤 →
    细粒度细节视图 → 原型图库检索 → 候选行生成 → 候选合并 → 开放集候选池 →
    复核短名单与地理加成 → 场景路由与原型融合 → 组装 local_result。
    """
    model, focus_net = runtime[1], runtime[-1]
    config = model._pipeline_config
    region = validate_region(region, model._region_priors)
    started = time.perf_counter()
    detection = _read_image_and_detect_focus(image_path, focus_net, use_crop, frame_detections, config)
    encoding = _encode_views(runtime, detection)
    fusion = _fuse_event_frames(
        runtime, encoding, detection, config, use_crop, extra_frames, frame_detections
    )
    view_scores = _score_views(runtime, encoding, fusion, detection)
    view_scores, geo_filter = _apply_geographic_hard_filter(
        runtime, view_scores, observation, config
    )
    fine_grained = _build_fine_grained_detail_views(runtime, detection, view_scores)
    prototype = _retrieve_prototype_candidates(runtime, encoding, fusion, geo_filter)
    candidate_sets = _build_candidate_sets(runtime, region, config, view_scores, fine_grained)
    merged = _merge_candidates(candidate_sets, config)
    open_set = _build_open_set_pool(
        runtime, config, fine_grained, merged.merge_mode, geo_filter=geo_filter
    )
    shortlist = _select_review_shortlist(
        runtime, config, observation, candidate_sets, merged, fine_grained, geo_filter
    )
    routed = _route_scene_and_fuse_prototype(runtime, encoding, detection, shortlist, prototype)
    return _assemble_local_result(
        image_path, runtime, region, config, extra_frames, started, detection, encoding, fusion,
        fine_grained, candidate_sets, merged, open_set, shortlist, routed, prototype,
    )


def assert_same_event_frames(image_path, extra_frames):
    """All VLM frames must come from the same event directory."""
    parent = Path(image_path).resolve().parent
    for extra in extra_frames or ():
        if extra is None:
            continue
        if Path(extra).resolve().parent != parent:
            raise ValueError("cross_event_frames: frames from different event directories")


def _limit_event_frames(selected, frame_focus, reason):
    """Cap event frames sent to the VLM at two.

    The best frame carries most decisions; the third frame was the basis in
    only 3.5% of events. Keep the best frame plus the strongest remaining one
    and leave the dropped frame's scores in the text context. Intruder
    pass-through keeps every frame so a thief cannot hide in the dropped one.
    """
    if len(selected) <= 2 or reason == "intruder_passthrough":
        return list(selected)
    primary = 0 if 0 in selected else selected[0]
    others = sorted(
        (index for index in selected if index != primary),
        key=lambda index: -(
            float((frame_focus[index] or {}).get("score") or 0.0)
            if index < len(frame_focus) else 0.0
        ),
    )
    return sorted([primary, *others[:1]])


def _event_vlm_inputs(config, image_path, extra_frames, frame_gate, local_result):
    """Load the gated event frames and their close-ups for the VLM.

    Returns ``(None, [])`` when the event is not sent frame by frame. Each
    caller maps that to its own argument shape; no decision is made here.
    """
    if not (
        config.get("multiFrame", {}).get("sendAllFramesToVlm", False)
        and extra_frames
        and frame_gate.get("indexes")
    ):
        # The VLM sees only the primary original/focus pair in this path.
        frame_gate["sentIndexes"] = [0]
        return None, []
    from PIL import Image, ImageOps

    paths = [image_path, *[p for p in extra_frames if p is not None]]
    if not 1 <= len(paths) <= 3 or len({str(Path(p).resolve()) for p in paths}) != len(paths):
        raise ValueError("Event VLM input requires 1-3 distinct frame paths")
    selected = _limit_event_frames(
        [index for index in frame_gate["indexes"] if index < len(paths)],
        (local_result.get("frameFocus") or []),
        frame_gate.get("reason"),
    )
    # ``primaryFrameIndex`` is 1-based over what the VLM actually saw, which
    # can be a gated subset (e.g. [0, 2]) rather than the full frame_order.
    frame_gate["sentIndexes"] = list(selected)
    frame_focus = (local_result.get("frameFocus") or [])
    images = []
    for index in selected:
        with Image.open(paths[index]) as raw:
            images.append(ImageOps.exif_transpose(raw).convert("RGB"))
    selected_metas = [frame_focus[index] for index in selected]
    crops = _event_frame_crops(images, {"frameFocus": selected_metas})
    return images, crops


def _gate_or_analyze_local(image_path, runtime, region, use_crop, extra_frames,
                           observation, frame_detections):
    """门禁无鸟时短路返回，否则跑本地 BioCLIP 链。

    返回 ``(local_result, original, focus)``。门禁命中（``local_result`` 已由
    ``build_gate_no_bird_local`` 构造）时 ``original``/``focus`` 为 None。
    """
    config = runtime[1]._pipeline_config
    frames = [image_path, *[p for p in extra_frames if p is not None]]
    local_result = build_gate_no_bird_local(
        image_path, frames, runtime, frame_detections, config.get("frameGate") or {},
    )
    if local_result is None:
        observation_kwargs = {"observation": observation} if observation is not None else {}
        local_result, original, focus = analyze_local(
            image_path, runtime, region=region, use_crop=use_crop, extra_frames=extra_frames,
            frame_detections=frame_detections, **observation_kwargs,
        )
    else:
        original, focus = None, None
    return local_result, original, focus


def prepare_local(image_path, runtime, region=None, use_crop=True,
                  extra_frames=(), observation=None, frame_detections=None):
    """Run the local BioCLIP chain only. The returned object is handed to
    review_prepared() later; Doubao review is the only async stage."""
    started = time.perf_counter()
    assert_same_event_frames(image_path, extra_frames)
    config = runtime[1]._pipeline_config
    local_result, original, focus = _gate_or_analyze_local(
        image_path, runtime, region, use_crop, extra_frames, observation, frame_detections,
    )
    frame_gate = frame_gate_decision(local_result, config.get("frameGate") or {})
    local_result["frameGate"] = frame_gate
    event_images, event_focus_crops = _event_vlm_inputs(
        config, image_path, extra_frames, frame_gate, local_result
    )
    return {
        "localResult": local_result,
        "original": original,
        "focus": focus,
        "eventImages": event_images,
        "eventFocusCrops": event_focus_crops,
        "frameGate": frame_gate,
        "config": config,
        "started": started,
    }


def _tight_crop(image, box, minimum_side=120, pad_ratio=0.18):
    """Crop around the detection box with generous context margin.

    The box only covers what the detector fired on (often just a patch of
    plumage), so a tight crop can cut off bill, tail or head. 18% padding keeps
    the diagnostic parts in frame. Thin subjects (a bird on a twig) can be
    narrow but still tall, so the usable-size check uses the longer side. Small
    crops are upscaled to a legible square-ish size; that adds no detail but
    stops the close-up from occupying only a few visual tokens.
    """
    if image is None or not box or len(box) != 4:
        return None
    from PIL import Image

    width, height = image.size
    left, top, right, bottom = (float(value) for value in box)
    pad_x = max(2.0, (right - left) * pad_ratio)
    pad_y = max(2.0, (bottom - top) * pad_ratio)
    left = max(0, int(left - pad_x))
    top = max(0, int(top - pad_y))
    right = min(width, int(right + pad_x))
    bottom = min(height, int(bottom + pad_y))
    crop_width, crop_height = right - left, bottom - top
    if max(crop_width, crop_height) < minimum_side or min(crop_width, crop_height) < 32:
        return None
    crop = image.crop((left, top, right, bottom))
    longest = max(crop.size)
    if longest < 448:
        scale = 448 / longest
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    return crop


EVENT_CROP_MIN_SCORE = 0.35


def detect_frame_scores(paths, runtime, include_focus=False):
    """Detect the bird in every frame of one event.

    Returns per-frame ``{index, name, box, score, area}``. Used to pick the main
    frame (a detector hit beats a merely sharp frame) and to judge whether a
    per-frame crop is trustworthy enough to send to the review model.

    With ``include_focus=True`` the focus crop and its full metadata are also
    returned so the local stage can reuse the detection instead of running
    YOLO a second time on the same frame.
    """
    from PIL import Image, ImageOps

    focus_net = runtime[-1]

    def detect_one(index, path):
        box = None
        score = None
        focus = None
        focus_meta = None
        try:
            with Image.open(path) as image:
                original = ImageOps.exif_transpose(image).convert("RGB")
            focus, focus_meta = create_focus_view(original, focus_net)
            box = (focus_meta or {}).get("box")
            score = (focus_meta or {}).get("score")
        except Exception:  # noqa: BLE001 - a bad frame must not kill the request
            box, score, focus, focus_meta = None, None, None, None
        area = 0.0
        if box:
            area = max(0.0, float(box[2]) - float(box[0])) * max(
                0.0, float(box[3]) - float(box[1])
            )
        item = {
            "index": index,
            "name": Path(path).name,
            "box": box,
            "score": float(score or 0.0),
            "area": area,
        }
        if include_focus:
            item["focus"] = focus
            item["focusMeta"] = focus_meta
        return item

    if len(paths) > 1:
        # 帧间并行 2 路：JPEG 解码/缩放与 ONNX 前向的 I/O 可重叠，
        # 前向仍由 _MODEL_LOCK 串行，结果与逐帧一致。
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(2, len(paths))) as pool:
            return list(pool.map(lambda pair: detect_one(*pair), enumerate(paths)))
    return [detect_one(index, path) for index, path in enumerate(paths)]


def frame_gate_decision(local_result, settings):
    """Per-frame bird-detection gate.

    ``indexes`` lists the frames whose detector score reaches
    ``minimumFrameScore``; those are the only frames sent to the review model.
    When no frame has a detected bird, the scene router squirrel hint can still
    pass the event through (``allowSquirrel``): the detector only fires on
    birds, so a feeder squirrel visit would otherwise never reach the VLM.
    With neither signal, the caller skips the VLM call (and may drop the event).
    """
    settings = settings or {}
    frame_focus = (local_result or {}).get("frameFocus") or []
    scores = [float((meta or {}).get("score") or 0.0) for meta in frame_focus]
    enabled = bool(settings.get("enabled", False))
    minimum = float(settings.get("minimumFrameScore", DETECTION_THRESHOLD))
    router = (local_result or {}).get("sceneRouter") or {}
    raw_bird = router.get("birdScore")
    bird_score = float(raw_bird) if isinstance(raw_bird, (int, float)) else 0.0
    intruder_scores = router.get("intruderScores")
    if not isinstance(intruder_scores, dict) or not intruder_scores:
        intruder_scores = {
            name: router.get(f"{name}Score")
            for name in ("squirrel", "snake", "rat", "raccoon", "opossum")
        }
        intruder_scores = {
            name: float(value)
            for name, value in intruder_scores.items()
            if isinstance(value, (int, float))
        }
    intruder_category = router.get("intruderCategory")
    if not isinstance(intruder_category, str) or intruder_category not in intruder_scores:
        intruder_category = (
            max(intruder_scores, key=lambda name: intruder_scores[name])
            if intruder_scores
            else "unknown"
        )
    intruder_score = float(intruder_scores.get(intruder_category, 0.0))
    if intruder_category == "squirrel":
        intruder_minimum = float(
            settings.get("squirrelMinimumScore", SQUIRREL_PASSTHROUGH_SCORE)
        )
        intruder_margin = float(
            settings.get("squirrelMargin", SQUIRREL_PASSTHROUGH_MARGIN)
        )
    else:
        intruder_minimum = float(settings.get("intruderMinimumScore", 0.21))
        per_category = settings.get("intruderMinimumScores")
        if (
            isinstance(per_category, dict)
            and isinstance(per_category.get(intruder_category), (int, float))
        ):
            intruder_minimum = float(per_category[intruder_category])
        intruder_margin = float(settings.get("intruderMargin", 0.08))
    squirrel_hint = bool(
        settings.get("allowSquirrel", True)
        and intruder_scores
        and intruder_score >= intruder_minimum
        and intruder_score - bird_score >= intruder_margin
    )
    if not enabled:
        indexes = list(range(len(scores)))
        reason = "disabled"
    else:
        indexes = [index for index, score in enumerate(scores) if score >= minimum]
        if squirrel_hint:
            # The thief may sit in a frame where the bird detector fired nothing
            # (or fired on a different bird); send every frame so the VLM can see it.
            indexes = list(range(len(scores)))
            reason = "intruder_passthrough"
        elif indexes:
            reason = "bird_frames"
        else:
            reason = "no_bird_frames"
    return {
        "enabled": enabled,
        "indexes": indexes,
        "scores": scores,
        "minimumFrameScore": minimum,
        "squirrelHint": squirrel_hint,
        "intruderHint": squirrel_hint,
        "intruderCategory": intruder_category,
        "intruderScore": round(intruder_score, 6),
        "intruderMinimumScore": intruder_minimum,
        "intruderMargin": intruder_margin,
        "reason": reason,
    }


def build_gate_no_bird_local(image_path, frames, runtime, frame_detections, settings=None):
    """Construct a minimal local result when every frame is below the gate.

    The per-frame detector scores are already known from the frame-selection
    stage, so an event with no detected bird does not need BioCLIP, focus
    crops or the candidate chain: the review stage skips the VLM anyway.
    Returns ``None`` when the shortcut must not apply (gate disabled, a frame
    lacks a cached detection, any frame reaches ``minimumFrameScore``, or the
    scene router hints a feeder thief that must still reach the VLM).
    """
    settings = settings or {}
    if not bool(settings.get("enabled", False)) or not frame_detections:
        return None
    minimum = float(settings.get("minimumFrameScore", DETECTION_THRESHOLD))
    metas = []
    for path in frames:
        entry = frame_detections.get(str(Path(path).resolve()))
        if not entry or entry.get("focusMeta") is None:
            return None
        metas.append(entry.get("focusMeta") or {})
    scores = [float(meta.get("score") or 0.0) for meta in metas]
    if any(score >= minimum for score in scores):
        return None

    from PIL import Image, ImageOps

    started = time.perf_counter()
    with Image.open(image_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    scene_router = _gate_no_bird_scene_router(original, runtime, metas[0])
    config = runtime[1]._pipeline_config
    quality_score = local_quality_score(original, metas[0], config.get("localQuality"))
    result = {
        "image": str(Path(image_path).resolve()),
        "qualityScore": quality_score,
        "sceneRouter": scene_router,
        "provisionalCandidate": None,
        "selectedCandidate": None,
        "candidateDisposition": "detection_gate_no_bird",
        "birdFocus": {**metas[0], "focusWeight": 0.0},
        "frameFocus": metas,
        "globalBioCLIP": {
            "reviewCandidates": [],
            "reviewTop5": [],
            "reviewTop3": [],
            "rawTop5": [],
            "regionAdjustedTop5": [],
        },
        "risk": {
            "needsReview": True,
            "blockingReasons": ["scene_uncertain", "target_not_detected"],
            "calibration": {},
        },
        "latencyMs": round((time.perf_counter() - started) * 1000),
    }
    # A thief (squirrel etc.) can sit in a frame where the bird detector never
    # fired; that event must still run the full chain and reach the VLM.
    if frame_gate_decision(result, settings).get("reason") == "intruder_passthrough":
        return None
    return result


def _gate_no_bird_scene_router(original, runtime, focus_meta):
    """Scene-router pass for the no-bird shortcut.

    The shortcut skips candidates and crops, but the router scores decide
    whether the event is really empty or holds a feeder thief, and whether the
    report should be "No Bird" or "Unknown Bird". One image encode only.
    """
    torch, model, preprocess = runtime[0], runtime[1], runtime[2]
    tensor = torch.stack([preprocess(original)]).to(
        getattr(model, "_inference_device", "cpu")
    )
    with _MODEL_SEMAPHORE, torch.inference_mode():
        feature = torch.nn.functional.normalize(model.encode_image(tensor), dim=-1)
    return route_scene(feature, focus_meta, model)


def _event_frame_crops(event_images, local_result, limit=2):
    """Close-ups from different frames of one event.

    Reuses the per-frame detection boxes already produced by the local pass
    (`frameFocus`), so no extra inference runs here. Frames without a usable
    box, or with a low-confidence detector hit, are skipped: a box that only
    covers a patch of plumage would hide the head/bill and mislead the review.
    """
    if not event_images:
        return []
    boxes = (local_result or {}).get("frameFocus") or []
    candidates = []
    for image, meta in zip(event_images, boxes):
        meta = meta or {}
        score = float(meta.get("score") or 0)
        if score < EVENT_CROP_MIN_SCORE:
            continue
        if meta.get("focusReason") == "bird_already_large_or_clipped":
            continue
        crop = _tight_crop(image, meta.get("box"))
        if crop is not None:
            candidates.append((score, crop))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [crop for _, crop in candidates[:limit]]


def _finalize_with_meta(report, doubao_meta, local_result, decision_source,
                        review_mode, review_trigger, frame_gate, started):
    """finalize_decision 后统一写入 review 元信息并返回 output。"""
    output = finalize_decision(report, doubao_meta, local_result, decision_source)
    output["meta"].update({
        "reviewMode": review_mode,
        "reviewTrigger": review_trigger,
        "frameGate": frame_gate,
        "totalLatencyMs": round((time.perf_counter() - started) * 1000),
    })
    return output


def _gate_no_bird_output(local_result, frame_gate, started, review_mode, review_trigger):
    """帧门无鸟时的统一收口：跳过 VLM，返回未确认报告。"""
    report = uncertain_report(local_result, "detection_gate_no_bird")
    doubao_meta = {
        "status": "skipped",
        "reason": "detection_gate_no_bird",
        "latencyMs": 0,
    }
    return _finalize_with_meta(
        report, doubao_meta, local_result, "local_detection_gate_no_bird",
        review_mode, review_trigger, frame_gate, started,
    )


def _run_doubao_review(original, focus, local_result, config, review_trigger,
                       event_kwargs=None, request_id=None):
    """一次豆包复核 + visual consensus guard；失败降级为 uncertain 报告。"""
    review_started = time.perf_counter()
    try:
        report, doubao_meta = create_boss_report(
            original, focus, local_result,
            local_result["qualityScore"], review_trigger=review_trigger,
            **(event_kwargs or {}), request_id=request_id,
        )
        doubao_meta["status"] = "ok"
        decision_source = (
            "doubao_open_set_escape_review"
            if (doubao_meta.get("openSetEscape") or {}).get("approved")
            else f"doubao_{review_trigger}_review"
        )
        report, doubao_meta, guard_status = apply_visual_consensus_guard(
            report, doubao_meta, local_result, config,
        )
        doubao_meta["visualConsensusGuard"] = guard_status
        if guard_status.get("applied"):
            decision_source = f"visual_consensus_guard_after_{review_trigger}_review"
    except Exception as error:  # noqa: BLE001
        report = uncertain_report(local_result, "api_failure")
        doubao_meta = {
            "status": "error",
            "reviewTrigger": review_trigger,
            "errorType": type(error).__name__,
            "error": str(error),
            "latencyMs": round((time.perf_counter() - review_started) * 1000),
        }
        decision_source = f"uncertain_after_{review_trigger}_review_failure"
    return report, doubao_meta, decision_source


def review_prepared(prepared):
    """Run exactly one Doubao forced review on a prepared local result."""
    local_result = prepared["localResult"]
    config = prepared["config"]
    started = prepared["started"]
    frame_gate = prepared["frameGate"]
    if frame_gate.get("enabled") and not frame_gate.get("indexes"):
        return _gate_no_bird_output(local_result, frame_gate, started, "on", "forced")
    event_kwargs = {"event_images": prepared["eventImages"]} if prepared.get("eventImages") else {}
    if event_kwargs and prepared.get("eventFocusCrops"):
        event_kwargs["event_focus_crops"] = prepared["eventFocusCrops"]
    report, doubao_meta, decision_source = _run_doubao_review(
        prepared["original"], prepared["focus"], local_result, config, "forced",
        event_kwargs, request_id=prepared.get("requestId"),
    )

    return _finalize_with_meta(
        report, doubao_meta, local_result, decision_source,
        "on", "forced", frame_gate, started,
    )


def finalize_decision(report, doubao_meta, local_result, decision_source):
    """决策唯一收口：classify 与 review_prepared 共用，禁止再开第三份。

    presence_status 五分支语义为冻结契约，tests/test_golden_decision.py 锁定。
    """
    report_name = str(report.get("name") or "").strip()
    if decision_source == "local_direct":
        presence_status = "bird_confirmed"
    elif doubao_meta.get("status") == "ok" and doubao_meta.get("review", {}).get("decision") == "no_bird":
        presence_status = "non_bird_confirmed"
    elif doubao_meta.get("status") == "ok" and report_name.casefold() in {"squirrel", "松鼠", "偷吃贼", "thief"}:
        presence_status = "non_bird_confirmed"
    elif (
        doubao_meta.get("status") == "ok"
        and report.get("canIdentify") is True
        and report_name not in {"", "No Bird", "Unknown"}
    ):
        presence_status = "bird_confirmed"
    else:
        presence_status = {
            "bird": "bird_hint_unconfirmed",
            "non_bird": "non_bird_hint_unconfirmed",
        }.get(local_result["sceneRouter"]["route"], "uncertain")
    return {
        "report": report,
        "meta": {
            "decisionSource": decision_source,
            "presenceStatus": presence_status,
            "local": local_result,
            "doubao": doubao_meta,
        },
    }


def classify(image_path, runtime, region=None, use_crop=True, review_mode=None,
             extra_frames=(), observation=None, frame_detections=None):
    started = time.perf_counter()
    config = runtime[1]._pipeline_config
    local_result, original, focus = _gate_or_analyze_local(
        image_path, runtime, region, use_crop, extra_frames, observation, frame_detections,
    )
    review_mode = review_mode or config["review"]["defaultMode"]
    if review_mode not in {"auto", "on", "off"}:
        raise ValueError("review_mode 必须是 auto、on 或 off。")
    frame_gate = frame_gate_decision(local_result, config.get("frameGate") or {})
    local_result["frameGate"] = frame_gate
    if frame_gate["enabled"] and not frame_gate["indexes"]:
        return _gate_no_bird_output(local_result, frame_gate, started, review_mode, None)
    event_kwargs = {}
    images, crops = _event_vlm_inputs(
        config, image_path, extra_frames, frame_gate, local_result
    )
    if images:
        event_kwargs["event_images"] = images
        if crops:
            event_kwargs["event_focus_crops"] = crops
    needs_review = local_result["risk"]["needsReview"]
    should_review = review_mode == "on" or (review_mode == "auto" and needs_review)
    review_trigger = "forced" if review_mode == "on" else "risk" if should_review else None

    if should_review:
        report, doubao_meta, decision_source = _run_doubao_review(
            original, focus, local_result, config, review_trigger, event_kwargs,
        )
    elif needs_review:
        reason = local_result["risk"]["blockingReasons"][0]
        report = uncertain_report(local_result, reason)
        doubao_meta = {"status": "skipped", "reason": "review_disabled", "latencyMs": 0}
        decision_source = "local_risk_refusal"
    else:
        report = local_identified_report(local_result)
        doubao_meta = {"status": "skipped", "reason": "local_policy_passed", "latencyMs": 0}
        decision_source = "local_direct"

    return _finalize_with_meta(
        report, doubao_meta, local_result, decision_source,
        review_mode, review_trigger, frame_gate, started,
    )


# ---------------------------------------------------------------------------
# 中间结果的中文呈现
#
# 只用于落库记录和返回给人看的对外副本。代码内部、发给大模型的提示词、
# 缓存键、过滤规则用的仍然是英文对象，这里的转换不回写任何判定逻辑。
# 英文键/取值 → 中文是一张固定对照表：同一个英文永远对应同一句中文；
# 表里没有的取值写成“未收录：xxx”，方便逐条补表，不会悄悄漏掉。

# 键名对照
INTERMEDIATE_KEYS_ZH = {
    # —— 顶层与 output["meta"]
    "meta": "元信息",
    "local": "本地识别中间结果",
    "doubao": "大模型复核记录",
    "decisionSource": "决策来源",
    "presenceStatus": "鸟类出现状态",
    "reviewMode": "复核模式",
    "reviewTrigger": "复核触发方式",
    "enabled": "是否启用",
    "applied": "是否生效",
    "mode": "模式",
    "frameGate": "逐帧检测门禁",
    "status": "状态",
    "reason": "原因",
    "error": "错误信息",
    "errorType": "错误类型",
    "latencyMs": "耗时（毫秒）",
    # —— 本地识别结果
    "image": "图片路径",
    "qualityScore": "画质分",
    "localQualityScore": "大模型评定的画质分",
    "sceneRouter": "场景判定",
    "sceneRoute": "场景判定",
    "provisionalCandidate": "初步候选",
    "selectedCandidate": "最终选定的候选",
    "candidateDisposition": "候选的用途",
    "birdFocus": "鸟在主帧中的位置",
    "frameFocus": "各帧的检测情况",
    "frameFusion": "多帧融合",
    "experimentalClassifierHead": "闭集分类头（仅作对照）",
    "globalBioCLIP": "物种候选检索",
    "imagePrototypeRetrieval": "相似实拍图库检索",
    "singleImageFineGrained": "局部细节再看一遍",
    "region": "地区设置",
    "pipelineConfig": "流程配置",
    "location": "位置信息",
    "geographicPrior": "地理先验",
    "candidateTraits": "候选物种的特征",
    "risk": "把握程度评估",
    # —— 场景判定
    "route": "判定结果",
    "birdDetected": "是否检测到鸟",
    "birdScore": "鸟类语义得分",
    "squirrelScore": "松鼠语义得分",
    "intruderScore": "其它动物语义得分",
    "intruderCategory": "最像的其它动物",
    "intruderScores": "各类其它动物语义得分",
    "birdAdvantage": "鸟类领先幅度",
    "birdDetectionScore": "鸟类检测得分",
    "thresholds": "判定阈值",
    "squirrelMargin": "其它动物领先多少才算数",
    "strongBirdDetection": "判定有鸟的检测得分线",
    "weakBirdDetection": "弱检测的得分下限",
    "minimumFrameScore": "单帧送复核的最低检测得分",
    "intruderMinimumScore": "其它动物语义得分的最低要求",
    "intruderMargin": "其它动物需领先鸟类的幅度",
    "squirrelHint": "是否提示疑似松鼠",
    "intruderHint": "是否提示疑似其它动物",
    "indexes": "送复核的帧序号",
    "scores": "各帧检测得分",
    # —— 鸟的位置（主帧与各帧通用）
    "modelAvailable": "检测模型是否可用",
    "source": "来源",
    "passes": "检测次数",
    "score": "得分",
    "box": "位置框",
    "boxNorm": "归一化位置框（0 到 1）",
    "birdOccupancy": "鸟占画面的比例",
    "focusUsed": "是否使用了聚焦裁剪",
    "focusReason": "是否裁剪的原因",
    "birdCount": "鸟的数量",
    "multipleBirds": "是否有多只鸟",
    "boxVerifier": "框验证器",
    "scored": "验证器打分的候选框数",
    "rejected": "验证器拒绝的候选框数",
    "unscored": "未送验证器的低分候选框数",
    "error": "验证器出错的原因",
    "imageWidth": "图片宽度",
    "imageHeight": "图片高度",
    "clippedEdges": "鸟贴着画面边缘的边数",
    "focusBox": "聚焦裁剪的区域",
    "focusWeight": "聚焦图的权重",
    "viewConsistency": "原图与聚焦图的结论是否一致",
    "originalTop1": "原图的第一名",
    "focusTop1": "聚焦图的第一名",
    # —— 候选行通用
    "rank": "排名",
    "scientificName": "学名",
    "commonName": "英文俗名",
    "stableId": "物种编号",
    "genus": "属",
    "family": "科",
    "familyEnglishName": "科的英文名",
    "order": "目",
    "modelScientificName": "模型使用的学名",
    "taxonomyMatchMethod": "物种对齐方式",
    "candidateSource": "候选来源",
    "scoreSpace": "分数的计算方式",
    "similarity": "相似度",
    "regionBonus": "地区加分",
    "geographicBonus": "地理加分",
    "adjustedSimilarity": "加分后的相似度",
    "relativeProbability": "相对概率",
    "classifierHeadChangedGlobalTop1": "分类头是否改变了第一名",
    "prototypeRank": "实拍图库中的排名",
    "prototypeSimilarity": "与实拍图的相似度",
    "prototypeSupportCount": "支持该物种的实拍图数量",
    "prototypeTop1Similarity": "最相似实拍图的相似度",
    # —— 物种候选检索
    "scope": "范围",
    "taxonomyVersion": "分类版本",
    "rawTop5": "原始相似度前 5 名",
    "regionAdjustedTop5": "地区加分后的前 5 名",
    "originalRawTop5": "仅原图：原始相似度前 5 名",
    "originalTop5": "仅原图：地区加分后的前 5 名",
    "focusRawTop5": "仅聚焦图：原始相似度前 5 名",
    "focusTop5": "仅聚焦图：地区加分后的前 5 名",
    "supplementalScope": "补充候选的范围",
    "primaryRawTop5": "主候选库：原始相似度前 5 名",
    "primaryRegionAdjustedTop5": "主候选库：地区加分后的前 5 名",
    "supplementalRawTop5": "补充候选库：原始相似度前 5 名",
    "supplementalRegionAdjustedTop5": "补充候选库：地区加分后的前 5 名",
    "reviewCandidates": "送给大模型复核的候选",
    "reviewTop5": "复核候选（最多 5 个）",
    "reviewTop3": "复核候选（最多 3 个）",
    "openSetCandidatePool": "开放集候选池",
    "supplementalCoverage": "补充候选的参与情况",
    "conflict": "是否与主候选跨科竞争",
    "gateStatus": "门控状态",
    "autoRoutingEnabled": "是否自动分流",
    "primaryTop1Similarity": "主候选第一名的相似度",
    "primaryExtrapolatedNextRankFloor": "主候选下一名的预估相似度",
    "supplementalConflictFloor": "补充候选要超过的相似度线",
    "primaryMeanRankStep": "主候选相邻名次的平均差距",
    "supplementalTop1Similarity": "补充候选第一名的相似度",
    "primaryTop1Family": "主候选第一名所在的科",
    "mergeMode": "合并方式",
    # —— 闭集分类头
    "decisionRole": "所起的作用",
    "top5": "前 5 名候选（学名）",
    "warning": "提示",
    # —— 相似实拍图库检索
    "available": "是否可用",
    "queryView": "用哪张图去查",
    "manifest": "图库清单文件",
    "schemaVersion": "清单格式版本",
    "speciesCount": "图库里的物种数",
    "trainSampleCount": "图库里的图片数",
    "birdPresenceGate": "以什么判定有鸟",
    "topCandidates": "最相似的实拍候选",
    "fusion": "并入复核候选的情况",
    "birdPresent": "是否确认有鸟",
    "requiresBirdPresence": "是否要求先确认有鸟",
    "calibrationStatus": "校准状态",
    "deploymentStatus": "上线状态",
    "allowedStableIds": "允许并入的物种编号",
    "prototypeMargin": "实拍图相似度的领先幅度",
    "prototypeTop1InTextCandidates": "实拍图第一名是否已在候选中",
    "prototypeTop1StableId": "实拍图第一名的物种编号",
    "textTop1StableId": "物种检索第一名的物种编号",
    "top1Agreement": "两个来源的第一名是否一致",
    # —— 局部细节再看一遍
    "triggerMode": "何时触发",
    "cropFraction": "裁剪比例",
    "minimumSide": "最小边长",
    "detailWeight": "细节视图的权重",
    "topViews": "采用前几个细节视图",
    "active": "是否实际生效",
    "triggerReason": "触发原因",
    "detailViews": "细节视图",
    "name": "名称",
    # —— 地区、流程配置、位置
    "code": "地区代码",
    "maxBonus": "最大加分",
    "version": "版本",
    "path": "配置文件路径",
    "reviewMinimumSupportingFeatures": "复核要求的最少支持特征数",
    "reviewForceCandidate": "强制复核时必须选一个候选",
    "reviewForceAllowsUnknown": "强制复核时允许回答不确定",
    "reviewMaxCandidates": "复核候选的数量上限",
    "reviewTimeoutSeconds": "复核超时时间（秒）",
    "identificationCards": "物种识别卡",
    "knowledgeGraph": "知识图谱",
    "openSetEscape": "允许提出候选之外的物种",
    "crs": "坐标系",
    "assetSha256": "分布数据文件的校验值",
    "license": "数据许可",
    "injectedStableIds": "已并入的物种编号",
    "latitude": "纬度",
    "longitude": "经度",
    # —— 地理先验
    "cellId": "分布网格编号",
    "observationMonth": "观测月份",
    "supportedSpeciesCount": "当地有分布记录的物种数",
    "seasonalApplied": "是否按季节加权",
    "hardFiltering": "是否做了硬过滤",
    "missingRecordPolicy": "缺少分布记录时的处理",
    "raritySupported": "是否支持判断稀有程度",
    "retrievalScope": "加分作用的候选范围",
    "visualScoresUnchanged": "视觉相似度是否保持不变",
    "filterMode": "过滤方式",
    "filter": "硬过滤情况",
    "poolSpecies": "当地物种池的物种数",
    "minPoolSpecies": "启用硬过滤所需的最少物种数",
    "maskedSpecies": "被屏蔽的物种数",
    "allowedInRegistry": "候选库中保留的物种数",
    "traitText": "特征描述",
    # —— 把握程度评估
    "needsReview": "是否需要大模型复核",
    "blockingReasons": "不能直接下结论的原因",
    "auxiliarySignals": "仅供参考的信号",
    "metrics": "关键指标",
    "candidateMargin": "前两名候选的相似度差距",
    "marginThreshold": "差距达到多少才算有把握",
    "detectionScore": "检测得分",
    "policyVersion": "策略版本",
    "calibration": "校准依据",
    "selectedPrecision": "实测的选定准确率",
    "targetPrecision": "目标准确率",
    "note": "说明",
    # —— 大模型复核记录
    "review": "复核结论",
    "decision": "结论",
    "candidateRank": "选中的候选排名",
    "confidence": "把握程度",
    "candidateBioCLIPRank": "候选在物种检索中的排名",
    "observedFeatures": "看到的特征",
    "notes": "备注",
    "animalType": "动物类型",
    "primaryFrameIndex": "作为依据的帧序号",
    "environment": "个体来源",
    "visualConsensusGuard": "与本地视觉证据的一致性检查",
    "approved": "是否通过",
    "eligible": "是否符合条件",
    "proposals": "提出的候选之外的物种",
    "acceptedCandidates": "采纳的候选之外的物种",
    "selectedStableId": "选定物种的编号",
    "originalSelectedStableId": "原本选定物种的编号",
    "evidenceCandidateStableId": "作为依据的物种编号",
    "originalDecision": "原本的结论",
    "originalCandidateRank": "原本选中的候选排名",
    "usage": "token 用量",
    "prompt_tokens": "提示词消耗的 token 数",
    "completion_tokens": "回答消耗的 token 数",
    "total_tokens": "总共消耗的 token 数",
    "input_tokens": "输入消耗的 token 数",
    "output_tokens": "输出消耗的 token 数",
    "input_tokens_details": "输入 token 明细",
    "output_tokens_details": "输出 token 明细",
    "prompt_tokens_details": "提示词 token 明细",
    "cached_tokens": "命中缓存的 token 数",
    "reasoning_tokens": "推理消耗的 token 数",
    "clausesKept": "采用的特征描述",
    "clausesDroppedOffPool": "因不在候选池内而舍弃的特征描述",
    "slotsOmittedOffPool": "因不在候选池内而省略的特征",
    "structuredSlots": "分项特征",
    "fieldOrder": "特征顺序",
    "count": "数量",
    "frames": "帧数",
    "rule": "规则",
    "provisionalSpecies": "初步候选的物种",
    "riskReasons": "不能直接下结论的原因",
    "scene": "场景判定",
    "threshold": "阈值",
    "supplementalTop1Family": "补充候选第一名所在的科",
    # —— 允许提出候选之外的物种（配置项）
    "confirmationMode": "确认方式",
    "maximumBioCLIPRank": "候选池取到第几名",
    "singlePassMaximumInjectedCandidates": "一次调用最多并入几个候选",
    "allowConfidentProposal": "大模型很有把握时是否直接采纳",
    "allowUnreviewedSourceExcerpts": "是否允许引用未经确认的资料",
    "proposalMinimumVisibleFeatures": "提出新物种至少要看到几个特征",
    "proposalMinimumQuality": "提出新物种要求的最低画质分",
    "proposalMinimumConfidence": "提出新物种要求的最低把握",
    "proposalOverrideCandidate": "是否允许新物种取代原有候选",
    "proposalOverrideMinEvidence": "取代原有候选至少需要几个支持特征",
    "proposalGeoBypassMinEvidence": "绕过地理限制至少需要几个支持特征",
    "proposalMaximumBioCLIPRank": "新物种在物种检索中最靠后的名次",
    "prototypeMaximumRank": "实拍图候选最靠后的名次",
    "prototypeMinimumSimilarity": "实拍图候选的最低相似度",
    "extraFrames": "其它帧的路径",
}

# 取值对照（枚举值，全局唯一）
INTERMEDIATE_VALUES_ZH = {
    # —— 决策来源
    "local_direct": "本地直接下结论",
    "local_risk_refusal": "本地把握不足，且没有启用复核",
    "local_detection_gate_no_bird": "各帧都没检测到鸟，直接判定无鸟",
    "local_only": "只做了本地识别（服务未启用大模型）",
    "doubao_forced_review": "大模型强制复核后的结论",
    "doubao_risk_review": "大模型因本地把握不足而复核后的结论",
    "doubao_open_set_escape_review": "大模型复核后认可了候选之外的物种",
    "visual_consensus_guard_after_forced_review": "强制复核的结论与本地视觉证据冲突，已改为不确定",
    "visual_consensus_guard_after_risk_review": "复核的结论与本地视觉证据冲突，已改为不确定",
    "uncertain_after_forced_review_failure": "强制复核调用失败，结论不确定",
    "uncertain_after_risk_review_failure": "复核调用失败，结论不确定",
    # —— 鸟类出现状态
    "bird_confirmed": "已确认有鸟",
    "non_bird_confirmed": "已确认不是鸟",
    "bird_hint_unconfirmed": "像是有鸟，但没能确认",
    "non_bird_hint_unconfirmed": "像是其它动物，但没能确认",
    # —— 复核
    "auto": "本地把握不足时才复核",
    "on": "开启",
    "off": "关闭",
    "live": "生效",
    "forced": "强制复核",
    "risk": "因本地把握不足而复核",
    "local_policy_passed": "本地判定通过，无需复核",
    "review_disabled": "复核未启用",
    "api_failure": "大模型接口调用失败",
    "vlm_open_set_proposal_bioclip_validated": "大模型提出的候选之外物种通过了物种检索校验",
    # —— 大模型状态
    "ok": "成功",
    "skipped": "已跳过",
    "error": "出错",
    "applied": "已生效",
    "empty": "没有内容",
    "not_applicable": "不适用",
    # —— 大模型复核结论
    "candidate": "认可某个候选",
    "reject_all": "候选都不对",
    "no_bird": "画面里没有鸟",
    "thief": "是偷吃的其它动物",
    "genus": "只能确定到属",
    "family": "只能确定到科",
    "species": "能确定到种",
    "domestic": "家养或放生的个体",
    "unknown": "未知",
    # —— 逐帧检测门禁
    "bird_frames": "有检测到鸟的帧，只把这些帧送复核",
    "no_bird_frames": "所有帧都没检测到鸟",
    "intruder_passthrough": "疑似有偷吃的其它动物，所有帧都送复核",
    "squirrel_passthrough": "疑似松鼠，所有帧都送复核",
    "disabled": "未启用",
    # —— 场景判定
    "bird": "鸟",
    "non_bird": "非鸟",
    "uncertain": "不确定",
    "strong_bird_detection": "鸟类检测得分高，判定是鸟",
    "bird_detection_and_semantic_support": "有鸟类检测得分且语义支持，判定是鸟",
    "insufficient_bird_evidence": "鸟的证据不足，无法确定",
    "strong_squirrel_semantic_evidence": "松鼠的语义证据强，判定不是鸟",
    "strong_snake_semantic_evidence": "蛇的语义证据强，判定不是鸟",
    "strong_rat_semantic_evidence": "鼠的语义证据强，判定不是鸟",
    "strong_raccoon_semantic_evidence": "浣熊的语义证据强，判定不是鸟",
    "strong_opossum_semantic_evidence": "负鼠的语义证据强，判定不是鸟",
    "weak_squirrel_semantic_evidence": "松鼠的语义证据偏强，无法确定",
    "weak_snake_semantic_evidence": "蛇的语义证据偏强，无法确定",
    "weak_rat_semantic_evidence": "鼠的语义证据偏强，无法确定",
    "weak_raccoon_semantic_evidence": "浣熊的语义证据偏强，无法确定",
    "weak_opossum_semantic_evidence": "负鼠的语义证据偏强，无法确定",
    "squirrel": "松鼠",
    "snake": "蛇",
    "rat": "鼠",
    "raccoon": "浣熊",
    "opossum": "负鼠",
    # —— 检测与聚焦裁剪
    "full": "整张图检测",
    "zoom_tiles": "分块放大后检测",
    "none": "没有检测到",
    "model_unavailable": "检测模型没有加载",
    "bird_not_detected": "没有检测到鸟，不裁剪",
    "small_or_distant_bird": "鸟较小或较远，已裁剪聚焦",
    "bird_already_large_or_clipped": "鸟已经够大或被画面边缘截断，不裁剪",
    "disabled_by_option": "按参数关闭了聚焦裁剪",
    # —— 原图与聚焦图是否一致
    "agree": "一致",
    "conflict": "冲突",
    "single_view": "只有一张图可比",
    # —— 候选的用途
    "pending_risk_assessment": "等待把握程度评估",
    "diagnostic_only": "仅供查看，不参与结论",
    "eligible_for_local_decision": "可以用来直接下结论",
    "detection_gate_no_bird": "各帧都没检测到鸟",
    # —— 把握程度评估
    "scene_uncertain": "场景无法确定是不是鸟",
    "scene_non_bird": "场景判定不是鸟",
    "scene_bird": "场景判定是鸟",
    "target_not_detected": "没有检测到鸟",
    "detection_unreliable": "检测得分太低，不可靠",
    "bird_incomplete_or_clipped": "鸟不完整或被画面边缘截断",
    "original_focus_conflict": "原图与聚焦图的结论不一致",
    "taxonomy_coverage_cross_family_conflict": "主候选与补充候选分属不同的科且分数接近",
    "margin_threshold_not_calibrated": "候选差距的阈值还没有校准",
    "candidate_margin_below_calibrated_threshold": "前两名候选的差距不够大",
    "top3_cross_family": "前三名候选分属不同的科",
    "bird_large_in_frame": "鸟在画面中占比较大",
    "margin_threshold_from_20261121_batch": "候选差距阈值来自 11 月 21 日批次的校准",
    # —— 候选来源、分数计算方式、物种对齐方式
    "tree_of_life_precomputed": "主候选库（预先算好）",
    "avilist_supplemental_text": "补充候选库（AviList 补充物种）",
    "image_prototype_gallery": "实拍图库",
    "bioclip_prompt_ensemble_cosine": "文本向量余弦相似度",
    "bioclip25_image_image_cosine": "与实拍图的余弦相似度",
    "bioclip25_image_image_cosine_top2_mean": "与最相似两张实拍图的余弦相似度平均值",
    "scientific_name": "按学名对齐",
    "unique_common_name": "按唯一的俗名对齐",
    "avilist_missing_text_prompt_ensemble": "AviList 缺失条目（多条文本提示汇总）",
    "image_prototype_stable_id": "按实拍图库的物种编号对齐",
    # —— 所起的作用
    "baseline_only": "只作对照，不参与结论",
    "review_candidate_expansion": "用来补充复核候选",
    # —— 合并方式 / 多帧融合方式 / 各类模式
    "legacy_conflict_gate": "主候选优先，跨科竞争时带上补充候选",
    "unified_score_topk": "主候选与补充候选按分数统一排序",
    "embedding_max": "各帧向量逐维取最大值",
    "score_mean": "各帧相似度取平均",
    "primary_frame": "只用主帧",
    "rerank": "用细节视图重新排序",
    "shadow": "只记录结果，不参与判定",
    "always": "总是生成",
    "view_conflict": "原图与聚焦图的第一名不同",
    "view_agreement": "原图与聚焦图的第一名相同",
    "focus_unavailable": "没有可用的聚焦图",
    "view_agreement_skipped": "原图与聚焦图结论一致，未触发",
    "detail_views_reranked_candidates": "细节视图参与了候选排序",
    "shadow_mode": "细节视图已生成，仅作记录",
    "focus_unavailable_or_too_small": "没有聚焦图，或鸟太小无法生成细节视图",
    # —— 相似实拍图库
    "loaded": "图库已加载",
    "not_configured": "没有配置图库",
    "gallery_missing": "图库文件缺失",
    "prototype_unavailable": "实拍图库不可用",
    "combined": "原图与聚焦图融合后的图",
    "original": "原图",
    "candidate_injection": "可以把实拍候选并入复核候选",
    "candidate_recall_only": "实拍候选只用于补充参考",
    "scene_router": "以场景判定来确认有鸟",
    "detector": "以检测得分来确认有鸟",
    "not_non_bird": "只要没判定为非鸟，就当作有鸟",
    "global_bioclip_top1": "取物种检索相似度最高的候选",
    "region_soft_adjusted_top1": "取地区加分后相似度最高的候选",
    "experimental_candidate_injection": "实验性：把实拍候选并入复核候选",
    "calibrated_prototype_candidate_injected": "已并入通过校准的实拍候选",
    "experimental_prototype_candidate_injected": "已并入实验性的实拍候选",
    "bird_presence_not_confirmed": "没有确认画面里有鸟",
    "prototype_similarity_below_threshold": "与实拍图的相似度低于要求",
    "prototype_margin_below_threshold": "实拍候选的领先幅度低于要求",
    "prototype_already_in_text_candidates": "实拍候选已经在物种检索候选里",
    "prototype_not_allowlisted": "实拍候选不在允许并入的名单里",
    "injection_disabled": "没有启用并入",
    "calibration_not_approved": "校准结果没有批准",
    "thresholds_not_calibrated": "阈值还没有校准",
    "allowlist_empty": "允许并入的名单是空的",
    "not_calibrated": "还没有校准",
    "approved": "已批准",
    "production_approved": "已批准上线",
    "experimental_not_runtime_approved": "实验性，未批准上线",
    # —— 地理先验
    "missing_or_invalid_wgs84_location": "没有提供有效的经纬度",
    "support_available": "有当地的物种分布数据可用",
    "no_applicable_support": "当地没有可用的物种分布数据",
    "outside_coverage": "地点不在物种分布数据的覆盖范围内",
    "pool_too_small": "当地物种太少，不做限制",
    "ambiguous_cell_coverage": "地点落在多个分布网格上，无法确定",
    "distribution_asset_not_configured": "没有配置物种分布数据",
    "invalid_or_unavailable_asset": "物种分布数据不可用",
    "hard_filter": "硬过滤（屏蔽当地没有的物种）",
    "review_retrieval_soft_support": "只给复核候选加地理加分",
    "global_candidates": "全部候选",
    "review_shortlist_only": "只对复核候选生效",
    "neutral": "不做额外处理",
    "conservative_unvalidated": "保守策略（尚未验证）",
    "unified_unvalidated": "统一排序策略（尚未验证）",
    "hard": "硬过滤",
    "soft": "加分",
    # —— 与本地视觉证据的一致性检查
    "review_matches_visual_consensus": "大模型结论与本地视觉证据一致",
    "review_not_species_candidate": "大模型没有给出可用的物种",
    "original_focus_not_in_consensus": "原图与聚焦图的结论不一致，不做检查",
    "insufficient_visual_votes": "本地视觉证据不足，不做检查",
    "prototype_support_too_small": "支持该物种的实拍图太少",
    "text_prototype_disagree": "物种检索与实拍图库的结论不一致",
    "vlm_species_conflicted_with_visual_consensus": "大模型给出的物种与本地视觉证据冲突",
    "visual_branch_unavailable": "本地视觉证据不可用",
    "validated_open_set_escape": "大模型认可候选之外的物种，不受本地证据限制",
    # —— 物种识别卡 / 知识图谱
    "scene_only": "只看画面",
    "human_approved_identification_cards": "使用人工确认的物种识别卡",
    "human_approved_visual_comparison": "使用人工确认的视觉对比",
    "human_approved_graph_neighbor": "使用人工确认的相近物种",
    "human_approved_runtime_override": "使用人工确认的运行时设定",
    "reference_only_top5_closed_shortlist": "只参考前 5 名候选",
    "auto_source_excerpt": "自动引用资料片段",
    "card_pack_unavailable": "物种识别卡资料不可用",
    "complete_candidate_coverage": "候选都有识别卡",
    "partial_candidate_coverage": "部分候选有识别卡",
    "incomplete_candidate_coverage": "候选大多没有识别卡",
    "unreviewed_source_excerpts_not_allowed": "不允许引用未经确认的资料",
    "approved_one_hop": "使用一步关联的相近物种",
    "no_matching_approved_edges": "没有可用的相近物种关系",
    "edges_file_missing": "相近物种关系文件缺失",
    "invalid_edges_file": "相近物种关系文件无效",
    "not_recorded": "没有记录",
    # —— 输出过滤规则
    "no_bird_result": "结果是“无鸟”",
    "low_confidence_unknown": "结果不确定且把握低",
    "low_confidence_species": "物种结果的把握低于要求",
    "person_present": "画面里有人",
    "non_bird_name": "给出的名称不是鸟类",
    "high_confidence_genus": "只能确定到属",
    "thief_without_animal_flag": "判为偷吃的动物，但没有标记出现动物",
    # —— 其它
    "single_pass_shortlist": "一次调用内完成确认",
    "device": "设备上报",
    "GLOBAL": "不限定地区",
}

# 这些键的值本身不是枚举（物种名、编号、路径、自由文本），原样保留
INTERMEDIATE_PASSTHROUGH_KEYS = {
    "scientificName", "commonName", "modelScientificName", "genus", "family",
    "familyEnglishName", "order", "stableId", "traitText", "image", "path",
    "extraFrames", "manifest", "code", "scope", "supplementalScope", "version",
    "taxonomyVersion", "policyVersion", "schemaVersion", "cellId", "error",
    "notes", "note", "warning", "name", "clausesKept", "clausesDroppedOffPool",
    "observedFeatures", "proposals", "acceptedCandidates", "crs", "model", "id",
    "prefixHash", "cacheKey", "requestId", "promptMode", "top5",
    "primaryTop1Family", "supplementalTop1Family", "assetSha256", "license",
    "injectedStableIds",
}

# 同一个键在不同位置含义不同：这里按"上级键 + 键"指定，优先于上面的单键对照
INTERMEDIATE_NESTED_KEYS_ZH = {
    ("geographicPrior", "source"): "数据来源",  # 自由文本；检测元数据里的 source 才是枚举
}
INTERMEDIATE_NESTED_PASSTHROUGH_KEYS = {("geographicPrior", "source")}

# 耗时与时间戳不写入中文呈现
INTERMEDIATE_OMITTED_KEYS = {
    "capturedAt", "observedAt", "receivedAt", "finishedAt", "updatedAt",
    "createdAt", "startedAt", "timestamp",
}

# 最终大模型返回结果原样返回，不做转换
INTERMEDIATE_SKIPPED_KEYS = {"report"}


def intermediate_in_chinese(value, key=None, parent=None):
    """把一份中间结果转成固定中文，返回新的字典/列表，不修改传入对象。

    ``key`` 是当前值所属的键，``parent`` 是上一级的键：枚举类取值按对照表
    翻译，表里没有的写成“未收录：xxx”；数值、物种名等原样保留。耗时和
    时间戳直接去掉。
    """
    if isinstance(value, dict):
        result = {}
        for item_key, item in value.items():
            if item_key in INTERMEDIATE_SKIPPED_KEYS or item_key in INTERMEDIATE_OMITTED_KEYS:
                continue
            if "latency" in item_key.lower():
                continue
            if (key, item_key) in INTERMEDIATE_NESTED_KEYS_ZH:
                label = INTERMEDIATE_NESTED_KEYS_ZH[(key, item_key)]
            elif item_key in INTERMEDIATE_KEYS_ZH:
                label = INTERMEDIATE_KEYS_ZH[item_key]
            elif isinstance(item_key, str) and item_key.startswith("avibase-"):
                label = item_key  # 以物种编号为键的字典，键原样保留
            elif item_key in INTERMEDIATE_VALUES_ZH:
                label = INTERMEDIATE_VALUES_ZH[item_key]  # 以类别名为键，如 intruderScores
            else:
                label = f"未收录：{item_key}"
            result[label] = intermediate_in_chinese(item, item_key, key)
        return result
    if isinstance(value, list):
        return [intermediate_in_chinese(item, key, parent) for item in value]
    if isinstance(value, str):
        if (
            key in INTERMEDIATE_PASSTHROUGH_KEYS
            or (parent, key) in INTERMEDIATE_NESTED_PASSTHROUGH_KEYS
            or value == ""
            or value.startswith("avibase-")
        ):
            return value  # 物种编号原样保留
        return INTERMEDIATE_VALUES_ZH.get(value, f"未收录：{value}")
    if isinstance(value, bool):
        return "是" if value else "否"
    if value is None:
        return "无"
    return value


def with_chinese_intermediate(payload, block):
    """返回 ``payload`` 的对外副本：原字段原样保留，另附一份中文呈现。

    ``block`` 为空时原样返回 ``payload``，保证旧行为不受影响。
    """
    if not block:
        return payload
    return {**payload, "中间结果": block}


def print_output(output):
    meta = output["meta"]
    print(
        f"[meta] local={meta['local']['latencyMs']}ms, "
        f"doubao={meta['doubao'].get('latencyMs', 0)}ms, "
        f"decision={meta['decisionSource']}, "
        f"review={meta['reviewMode']}",
        file=sys.stderr,
    )
    print(json.dumps(output["report"], ensure_ascii=False, indent=2))


def append_record(path, output):
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        record = with_chinese_intermediate(output, intermediate_in_chinese(output.get("meta")))
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="喂鸟器图像识别实验 CLI")
    parser.add_argument("image", nargs="?", help="图片文件地址；省略后进入连续输入模式")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="流程配置 JSON")
    parser.add_argument("--region", help="地域代码；OFF 关闭。非法代码会明确报错")
    parser.add_argument("--no-crop", action="store_true", help="关闭聚焦裁剪，保留检测框")
    parser.add_argument("--review", choices=("auto", "on", "off"), help="豆包复核策略")
    parser.add_argument(
        "--frames",
        nargs="*",
        default=[],
        help="同一事件的其他帧；与主图逐维最大值融合，其他字段仍以主图为准",
    )
    parser.add_argument("--record-jsonl", help="追加保存完整实验记录")
    args = parser.parse_args()

    print("正在加载 BioCLIP 2、YOLO 和实验分类头……", flush=True)
    runtime = load_runtime(args.config)
    config = runtime[1]._pipeline_config
    region = args.region if args.region is not None else config["region"]["default"]
    region = validate_region(region, runtime[1]._region_priors)
    review_mode = args.review or config["review"]["defaultMode"]
    if args.image:
        image_path = clean_path(args.image)
        if not image_path.is_file():
            raise FileNotFoundError(f"图片不存在：{image_path}")
        output = classify(
            image_path,
            runtime,
            region=region,
            use_crop=not args.no_crop,
            review_mode=review_mode,
            extra_frames=[clean_path(path) for path in args.frames],
        )
        append_record(args.record_jsonl, output)
        print_output(output)
        return

    print("模型已就绪。可连续输入图片；直接回车或输入 q 退出。")
    while True:
        raw_path = input("\n请输入鸟类图片文件地址：\n> ").strip()
        if not raw_path or raw_path.lower() in {"q", "quit", "exit"}:
            print("已退出。")
            return
        image_path = clean_path(raw_path)
        if not image_path.is_file():
            print(f"图片不存在：{image_path}", file=sys.stderr)
            continue
        try:
            output = classify(image_path, runtime, region=region, use_crop=not args.no_crop, review_mode=review_mode)
            append_record(args.record_jsonl, output)
            print_output(output)
        except Exception as error:
            print(f"识别失败：{error}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"执行失败：{error}", file=sys.stderr)
        raise SystemExit(1)
