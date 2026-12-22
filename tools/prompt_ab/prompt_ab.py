#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prompt_ab: A/B 对比豆包复核提示词的命令行工具。

思路：不重写提示词，而是在**生产代码原样构建出的请求**上做变体，
所以对比的是真实链路，而不是一份手抄的提示词。

- capture  通过 doubao_report.create_boss_report 构建请求，在发 HTTP 之前截获
- variant  对截获的请求做声明式改写（系统提示、候选描述、解码参数、图片、顺序）
- run      默认只演练；加 --live 才真正调用接口，结果按键缓存、可续跑、有调用上限
- report   评分：有标签算准确率与配对检验，无标签算弃选率/翻转率/成本/延迟

本工具不修改 BirdVue 代码与配置，不写入任何密钥。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import difflib
import hashlib
import io
import json
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_pipeline():
    """Locate BirdVue/pipeline in either layout this tool is used from.

    <workspace>/prompt_ab/        -> <workspace>/BirdVue/pipeline
    <BirdVue>/tools/prompt_ab/    -> <BirdVue>/pipeline
    """
    for candidate in (HERE.parent / "BirdVue" / "pipeline", HERE.parent.parent / "pipeline"):
        if (candidate / "doubao_report.py").is_file():
            return candidate
    return HERE.parent / "BirdVue" / "pipeline"


PIPELINE = _find_pipeline()
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

BASELINE = "A"
IMAGE_ITEM_TYPES = {"input_image", "output_image"}
# The key that identifies one request: everything except the image bytes, which
# are replaced by their digests so the cache key stays small and stable.
CACHE_KEY_EXCLUDE = {"prompt_cache_key"}


class CaptureError(Exception):
    """The production builder could not produce a request for this event."""


# ---------------------------------------------------------------------------
# Access to the production prompt builder (no HTTP)
# ---------------------------------------------------------------------------

def load_pipeline():
    """Import the production modules; keep one shared import per process."""
    import doubao_report  # noqa: WPS433
    import bird_cli  # noqa: WPS433
    return doubao_report, bird_cli


def _fake_post(registry):
    def post(payload, *_args, **_kwargs):
        registry["payload"] = payload
        raise _Captured()
    return post


class _Captured(Exception):
    pass


def capture_payload(event, doubao_report, *, keep_cache_state=True):
    """Build the review request exactly as production does, without calling the API.

    ``create_boss_report`` is run with its HTTP function replaced by a capturer,
    and its credential lookup replaced by placeholders, so the real key is never
    needed or read. The rest of the function (mode choice, candidates, traits,
    schema, image encoding) runs unchanged.
    """
    from PIL import Image, ImageOps
    import bird_cli

    registry = {}
    saved = (doubao_report.post_responses_request, doubao_report.load_config)
    saved_cache = os.environ.get("DOUBAO_CACHE_STATE")
    doubao_report.post_responses_request = _fake_post(registry)
    doubao_report.load_config = lambda: ("capture-only", "http://invalid.invalid", doubao_report.DEFAULT_MODEL)
    if not keep_cache_state:
        # Do not read or touch the service's explicit-cache state file.
        os.environ["DOUBAO_CACHE_STATE"] = str(Path(tempfile.gettempdir()) / "prompt_ab_capture_ignore.json")
    try:
        try:
            with Image.open(event["images"]["original"]) as raw:
                original = ImageOps.exif_transpose(raw).convert("RGB")
        except Exception as error:  # noqa: BLE001
            raise CaptureError(f"cannot open original image: {error}") from error
        event_images = None
        crops = None
        if event["images"].get("event"):
            loaded = []
            for path in event["images"]["event"]:
                try:
                    with Image.open(path) as raw:
                        loaded.append(ImageOps.exif_transpose(raw).convert("RGB"))
                except Exception as error:  # noqa: BLE001
                    raise CaptureError(f"cannot open event frame {path}: {error}") from error
            event_images = tuple(loaded)
            if event["images"].get("crops"):
                crops = tuple()
                for path in event["images"]["crops"]:
                    with Image.open(path) as raw:
                        crops += (ImageOps.exif_transpose(raw).convert("RGB"),)
            else:
                crops = tuple(bird_cli._event_frame_crops(loaded, event["local"]))
        focus = None
        if event_images is None and event["images"].get("focus"):
            with Image.open(event["images"]["focus"]) as raw:
                focus = ImageOps.exif_transpose(raw).convert("RGB")
        try:
            doubao_report.create_boss_report(
                original, focus, event["local"], int(event.get("qualityScore") or event["local"].get("qualityScore") or 0),
                review_trigger=event.get("reviewTrigger"), event_images=event_images, event_focus_crops=crops,
                request_id=event.get("id"),
            )
        except _Captured:
            return registry["payload"]
        except Exception as error:  # noqa: BLE001
            raise CaptureError(f"{type(error).__name__}: {error}") from error
    finally:
        doubao_report.post_responses_request, doubao_report.load_config = saved
        if saved_cache is None:
            os.environ.pop("DOUBAO_CACHE_STATE", None)
        else:
            os.environ["DOUBAO_CACHE_STATE"] = saved_cache


# ---------------------------------------------------------------------------
# Images: digests for storage / cache keys
# ---------------------------------------------------------------------------

_DATA_URL = re.compile(r"^data:(image/[a-z]+);base64,(.+)$", re.S)


def image_digests(payload):
    """Return the payload with image bytes replaced by sha256 digests, and the digests."""
    digest_of = {}

    def convert(item):
        if not isinstance(item, dict) or item.get("type") not in IMAGE_ITEM_TYPES:
            return item
        url = str(item.get("image_url") or "")
        match = _DATA_URL.match(url)
        if not match:
            return item
        digest = hashlib.sha256(match.group(2).encode("ascii")).hexdigest()[:20]
        digest_of.setdefault(digest, len(digest_of))
        return {**item, "image_url": f"data:{match.group(1)};sha256,{digest}"}

    stored = json.loads(json.dumps(payload, ensure_ascii=False))
    for message in stored.get("input", []):
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [convert(item) for item in content]
    return stored, sorted(digest_of)


def cache_key(stored_payload):
    material = {k: v for k, v in stored_payload.items() if k not in CACHE_KEY_EXCLUDE}
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def image_count(payload):
    return sum(1 for message in payload.get("input", []) if isinstance(message.get("content"), list)
               for item in message["content"] if isinstance(item, dict) and item.get("type") in IMAGE_ITEM_TYPES)


def text_parts(payload):
    """Yield (message_index, content_index, item) for every text item."""
    for m, message in enumerate(payload.get("input", [])):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for c, item in enumerate(content):
            if isinstance(item, dict) and item.get("type") in {"input_text", "output_text", "text"}:
                yield m, c, item


def prompt_chars(payload):
    static = dynamic = user = 0
    for m, c, item in text_parts(payload):
        size = len(str(item.get("text") or ""))
        if m == 0 and c == 0:
            static += size
        elif m == 0:
            dynamic += size
        else:
            user += size
    return {"static": static, "dynamic": dynamic, "user": user, "total": static + dynamic + user}


# ---------------------------------------------------------------------------
# Variant operations (declarative, applied to the captured request)
# ---------------------------------------------------------------------------

def _system_content(payload):
    return payload["input"][0]["content"]


def _find_candidate_json(text):
    """Locate the candidateSlots JSON line inside the dynamic system text."""
    for line in text.split("\n"):
        if line.startswith('{"candidateSlots"') or line.startswith('{"candidateSlots": '):
            try:
                return line, json.loads(line)
            except json.JSONDecodeError:
                continue
    return None, None


def op_strip_traits(payload, _spec, _base):
    hits = 0
    for _m, c, item in text_parts(payload):
        line, data = _find_candidate_json(str(item.get("text") or ""))
        if data is None:
            continue
        for slot in data.get("candidateSlots", []):
            for key in list(slot):
                if key not in {"rank", "scientificName", "commonName", "family", "genus"}:
                    slot.pop(key)
        new_line = json.dumps(data, ensure_ascii=False)
        text = str(item["text"]).replace(line, new_line)
        payload["input"][0]["content"][c] = {**item, "text": text}
        hits += 1
    if not hits:
        raise ValueError("strip_traits: no candidateSlots JSON found in the prompt")
    return payload


def op_rotate_slots(payload, _spec, _base):
    hits = 0
    for _m, c, item in text_parts(payload):
        line, data = _find_candidate_json(str(item.get("text") or ""))
        if data is None:
            continue
        slots = data.get("candidateSlots") or []
        if len(slots) > 1:
            data["candidateSlots"] = slots[1:] + slots[:1]
        payload["input"][0]["content"][c] = {**item, "text": str(item["text"]).replace(line, json.dumps(data, ensure_ascii=False))}
        hits += 1
    if not hits:
        raise ValueError("rotate_slots: no candidateSlots JSON found in the prompt")
    return payload


def op_replace_text(payload, spec, _base):
    needle, replacement = spec["find"], spec["replace"]
    count = 0
    for m, c, item in text_parts(payload):
        text = str(item.get("text") or "")
        if needle in text:
            count += text.count(needle)
            payload["input"][m]["content"][c] = {**item, "text": text.replace(needle, replacement)}
    if count == 0 and not spec.get("optional"):
        raise ValueError(f"replace_text: text not found: {needle[:60]!r}")
    return payload


def op_prepend_system(payload, spec, base):
    text = Path(base, spec["file"]).read_text(encoding="utf-8") if spec.get("file") else spec["text"]
    content = _system_content(payload)
    payload["input"][0]["content"] = [{"type": "input_text", "text": text}] + content
    return payload


def op_append_system(payload, spec, base):
    text = Path(base, spec["file"]).read_text(encoding="utf-8") if spec.get("file") else spec["text"]
    _system_content(payload).append({"type": "input_text", "text": text})
    return payload


def op_replace_system_static(payload, spec, base):
    text = Path(base, spec["file"]).read_text(encoding="utf-8") if spec.get("file") else spec["text"]
    content = _system_content(payload)
    if not content or content[0].get("type") != "input_text":
        raise ValueError("replace_system_static: first system part is not text")
    payload["input"][0]["content"][0] = {**content[0], "text": text}
    return payload


def op_user_prepend(payload, spec, _base):
    payload["input"][1]["content"].insert(0, {"type": "input_text", "text": spec["text"]})
    return payload


def op_image_detail(payload, spec, _base):
    target = spec.get("apply_to", "all")
    seen = 0
    for message in payload["input"][1:]:
        for item in message.get("content", []):
            if isinstance(item, dict) and item.get("type") in IMAGE_ITEM_TYPES:
                seen += 1
                if target == "all" or (target == "first" and seen == 1):
                    item["detail"] = spec["detail"]
    return payload


def op_max_images(payload, spec, _base):
    """Keep at most N images; a text label that only introduces a dropped image goes too."""
    limit = int(spec["count"])
    kept, seen, pending_text = [], 0, []
    for item in payload["input"][1]["content"]:
        if isinstance(item, dict) and item.get("type") in IMAGE_ITEM_TYPES:
            seen += 1
            if seen <= limit:
                kept.extend(pending_text)
                kept.append(item)
            pending_text = []
        elif isinstance(item, dict) and item.get("type") == "input_text":
            pending_text.append(item)
        else:
            kept.append(item)
    kept.extend(pending_text)
    payload["input"][1]["content"] = kept
    return payload


def op_set_param(payload, spec, _base):
    for key, value in spec.items():
        if key == "reasoning":
            payload["reasoning"] = {**payload.get("reasoning", {}), **value}
        else:
            payload[key] = value
    return payload


OPS = {
    "strip_traits": op_strip_traits,
    "rotate_slots": op_rotate_slots,
    "replace_text": op_replace_text,
    "prepend_system": op_prepend_system,
    "append_system": op_append_system,
    "replace_system_static": op_replace_system_static,
    "user_prepend": op_user_prepend,
    "image_detail": op_image_detail,
    "max_images": op_max_images,
    "set_param": op_set_param,
}


def apply_variant(payload, variant, base_dir):
    """Return a transformed copy of ``payload`` for ``variant`` (a dict with ``ops``)."""
    out = json.loads(json.dumps(payload, ensure_ascii=False))
    for op in variant.get("ops", []):
        name, spec = op["op"], {k: v for k, v in op.items() if k != "op"}
        if name not in OPS:
            raise ValueError(f"unknown op {name!r}")
        OPS[name](out, spec, base_dir)
    return out


def load_variants(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    variants = data["variants"] if isinstance(data, dict) else data
    seen = set()
    for variant in variants:
        name = variant["name"]
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,32}", name):
            raise ValueError(f"variant name must be 1-32 safe characters: {name!r}")
        if name in seen or name == BASELINE:
            raise ValueError(f"duplicate or reserved variant name: {name!r}")
        seen.add(name)
    return variants


# ---------------------------------------------------------------------------
# Events and labels
# ---------------------------------------------------------------------------

def load_events(path, ids=None):
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if ids and event["id"] not in ids:
            continue
        events.append(event)
    return events


def load_labels(path):
    """Labels CSV: id, truth_name[, truth_decision][, any slice columns...]."""
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("id"):
                labels[str(row["id"]).strip()] = {k.strip(): (v or "").strip() for k, v in row.items() if k}
    return labels


def extract_events(jobs_root, config_path, out_path):
    """Build an events file from persisted job results (read-only).

    Rebuilds the multi-frame VLM inputs with the production helper
    ``bird_cli._event_vlm_inputs``. Single-image events cannot rebuild their
    detector crop here, so ``focus`` is left empty and the request will lack
    the focus crop image (reported in ``warnings``).
    """
    from PIL import Image
    import bird_cli
    from pipeline_config import load_pipeline_config

    config = load_pipeline_config(config_path)
    config["_path"] = str(config_path)
    rows, warnings = [], []
    for result_file in sorted(Path(jobs_root).glob("**/result.json")):
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            warnings.append(f"{result_file}: not valid JSON, skipped")
            continue
        meta = (result.get("meta") or {})
        local = meta.get("local")
        if not isinstance(local, dict):
            continue
        frames = sorted(p for p in result_file.parent.glob("frame*.jpg"))
        if not frames:
            warnings.append(f"{result_file.parent.name}: no frame files, skipped")
            continue
        primary_name = Path(str(local.get("image") or "")).name
        primary = next((p for p in frames if p.name == primary_name), frames[0])
        extra = [p for p in frames if p != primary]
        gate = dict(local.get("frameGate") or {})
        row = {"id": result_file.parent.name, "local": local,
               "qualityScore": local.get("qualityScore"), "reviewTrigger": (meta.get("doubao") or {}).get("reviewTrigger"),
               "images": {"original": str(primary)}}
        if gate.get("indexes") and (config.get("multiFrame") or {}).get("sendAllFramesToVlm"):
            images, _crops = bird_cli._event_vlm_inputs(config, str(primary), [str(p) for p in extra], gate, local)
            if images:
                row["images"]["event"] = [str(primary)] + [str(p) for p in extra]
                row["images"]["eventSelected"] = list(gate.get("sentIndexes") or [])
                del images
        if not row["images"].get("event"):
            warnings.append(f"{row['id']}: single-image path; detector crop not rebuilt")
        rows.append(row)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows), warnings


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def final_decision(doubao_report, response_text, event):
    """Run the production post-processing on a raw model answer."""
    local = event["local"]
    candidates = doubao_report.candidate_context(local)
    parsed = json.loads(response_text)
    if not isinstance(parsed, dict) or "report" not in parsed or "review" not in parsed:
        raise ValueError("output is missing report/review sections")
    report = doubao_report.sanitize_report(parsed["report"])
    report, review = doubao_report.enforce_candidate_decision(
        report, parsed["review"], candidates["candidateSlots"],
        int(local.get("qualityScore") or 0),
        local["pipelineConfig"]["reviewMinimumSupportingFeatures"],
        local_result=local,
        force_candidate=bool((local.get("pipelineConfig") or {}).get("reviewForceCandidate")),
    )
    report = doubao_report.complete_report(report)
    return {
        "name": str(report.get("name") or ""),
        "categories": str(report.get("categories") or ""),
        "confidence": report.get("confidence"),
        "decision": review.get("decision"),
        "candidateRank": review.get("candidateRank"),
        "proposals": len(review.get("outsideCandidates") or []),
    }


def decision_class(name):
    lowered = str(name or "").strip().casefold()
    if lowered == "unknown bird":
        return "unknown"
    if lowered == "no bird":
        return "no_bird"
    if lowered == "thief":
        return "thief"
    return "species" if lowered else "invalid"


class ResponseStore:
    """Append-only JSONL cache keyed by request digest; safe for concurrent writers."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    self.done.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    continue

    def has(self, key):
        return key in self.done

    def add(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.done.add(record["key"])

    def records(self):
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def live_credentials():
    """Return (api_key, base_url, model) from the service's own env handling, or None."""
    import doubao_report
    try:
        return doubao_report.load_config()
    except RuntimeError:
        return None


def build_tasks(events, variants, base_dir, doubao_report, bird_cli_module, repeats, only):
    tasks = []
    for event in events:
        try:
            base_payload = capture_payload(event, doubao_report)
        except CaptureError as error:
            tasks.append({"event": event["id"], "variant": BASELINE, "error": f"capture: {error}"})
            continue
        for variant in [{"name": BASELINE, "ops": []}] + variants:
            if only and variant["name"] != BASELINE and variant["name"] not in only:
                continue
            if variant.get("when"):
                applies, reason = scenario_applies(variant["when"], event)
                tasks.append({"event": event["id"], "variant": variant["name"], "not_applicable": not applies,
                              "scenario": variant["when"], "scenario_reason": reason})
                if not applies:
                    continue
            try:
                payload = apply_variant(base_payload, variant, base_dir)
            except (ValueError, OSError) as error:
                tasks.append({"event": event["id"], "variant": variant["name"], "error": f"variant: {error}"})
                continue
            stored, digests = image_digests(payload)
            for repeat in range(repeats if variant.get("stochastic") else 1):
                tasks.append({"event": event["id"], "variant": variant["name"], "axis": variant.get("axis", ""),
                              "repeat": repeat, "payload": payload, "stored": stored, "digests": digests,
                              "key": cache_key(stored) + f":{repeat}"})
    return tasks


# ---------------------------------------------------------------------------
# Scenarios: a conditional variant only runs on events that match
# ---------------------------------------------------------------------------

def _frame_metas(local):
    metas = []
    for meta in [local.get("birdFocus")] + list(local.get("frameFocus") or []):
        if isinstance(meta, dict) and (meta.get("score") or 0) >= 0.05 and meta.get("box"):
            metas.append(meta)
    return metas


def scenario_edge_partial(event):
    """Part of the bird is outside the frame: the box touches an image edge and the bird is large."""
    for meta in _frame_metas(event["local"]):
        if int(meta.get("clippedEdges") or 0) >= 1 and float(meta.get("birdOccupancy") or 0) >= 0.20:
            return True, (f"box touches {meta.get('clippedEdges')} image edge(s), bird occupies "
                          f"{float(meta.get('birdOccupancy') or 0):.0%} of the frame")
    return False, "no detected frame is both edge-touching and large"


def _box_region(box, width, height, factor=1.0):
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) / 2 * factor, (y2 - y1) / 2 * factor
    return (max(0, int(cx - hw)), max(0, int(cy - hh)),
            min(width, int(cx + hw)), min(height, int(cy + hh)))


def luminance_stats(image, box):
    """Mean luminance inside the bird box and in the ring around it (0-255), or None."""
    import numpy as np
    from PIL import Image

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = gray.shape
    inner = _box_region(box, width, height)
    outer = _box_region(box, width, height, factor=1.8)
    if inner[2] <= inner[0] or inner[3] <= inner[1] or outer[2] <= outer[0] or outer[3] <= outer[1]:
        return None
    inside = gray[inner[1]:inner[3], inner[0]:inner[2]]
    ring = np.ones((height, width), dtype=bool)
    ring[inner[1]:inner[3], inner[0]:inner[2]] = False
    ring[: outer[1], :] = ring[outer[3]:, :] = False
    ring[:, : outer[0]] = ring[:, outer[2]:] = False
    if inside.size == 0 or not ring.any():
        return None
    return {"box_mean": float(inside.mean()), "ring_mean": float(gray[ring].mean()),
            "box_dark_ratio": float((inside <= 40).mean())}


def scenario_backlit(event):
    """The bird reads as a silhouette: much darker than its surroundings."""
    metas = [m for m in _frame_metas(event["local"]) if m.get("box")]
    if not metas:
        return False, "no detected box to measure"
    from PIL import Image

    try:
        with Image.open(event["images"]["original"]) as raw:
            image = raw.convert("RGB")
    except OSError as error:
        return False, f"cannot open image: {error}"
    meta = max(metas, key=lambda m: float(m.get("score") or 0))
    stats = luminance_stats(image, meta["box"])
    if stats is None:
        return False, "box too small to measure"
    ratio = stats["box_mean"] / max(1.0, stats["ring_mean"])
    applies = ratio <= 0.6 and stats["ring_mean"] >= 100
    reason = (f"bird luminance {stats['box_mean']:.0f} vs surroundings {stats['ring_mean']:.0f} "
              f"(ratio {ratio:.2f}; needs <= 0.60 with bright surroundings)")
    return applies, reason


SCENARIOS = {"edge_partial": scenario_edge_partial, "backlit": scenario_backlit}


def scenario_applies(name, event):
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; known: {sorted(SCENARIOS)}")
    return SCENARIOS[name](event)


def scenario_counts(tasks, variants):
    """Per conditional variant: how many selected events it applies to."""
    counts = {}
    for variant in variants:
        if not variant.get("when"):
            continue
        rows = [t for t in tasks if t.get("variant") == variant["name"] and "not_applicable" in t]
        counts[variant["name"]] = {"applies": sum(1 for t in rows if not t["not_applicable"]),
                                   "events": len(rows)}
    return counts


def execute(task, store, client, max_calls):
    """Call the model for one task (or explain why not). Returns the record."""
    if store.has(task["key"]):
        return {"key": task["key"], "cached": True}
    if client is None:
        return {"key": task["key"], "skipped": "dry-run"}
    if max_calls is not None and client.calls >= max_calls:
        return {"key": task["key"], "skipped": "max_calls"}
    started = time.perf_counter()
    try:
        response = client.post(task["payload"])
        text = response["text"]
        record = {"key": task["key"], "event": task["event"], "variant": task["variant"], "axis": task.get("axis", ""),
                  "repeat": task.get("repeat", 0), "ok": True, "latencyMs": round((time.perf_counter() - started) * 1000),
                  "usage": response.get("usage"), "text": text, "digests": task["digests"],
                  "chars": prompt_chars(task["stored"]), "images": image_count(task["stored"])}
    except Exception as error:  # noqa: BLE001
        record = {"key": task["key"], "event": task["event"], "variant": task["variant"], "axis": task.get("axis", ""),
                  "repeat": task.get("repeat", 0), "ok": False, "latencyMs": round((time.perf_counter() - started) * 1000),
                  "error": f"{type(error).__name__}: {str(error)[:300]}"}
    store.add(record)
    return record


class LiveClient:
    """Thin wrapper over the production HTTP function; counts calls for the spend cap."""

    def __init__(self, doubao_report, credentials, timeout, attempts):
        self.dr, self.credentials, self.timeout, self.attempts = doubao_report, credentials, timeout, attempts
        self.calls = 0
        self.lock = threading.Lock()

    def post(self, payload):
        with self.lock:
            self.calls += 1
        api_key, base_url, _model = self.credentials
        # Explicit prompt caching is not exercised here: every arm pays full price.
        response = self.dr.post_responses_request(payload, api_key, base_url, self.timeout, self.attempts, {"mode": "off"})
        return {"text": self.dr.response_text(response), "usage": response.get("usage")}


def run(tasks, store, client, workers, max_calls):
    results = {"cached": 0, "skipped": 0, "ok": 0, "failed": 0, "capture_or_variant_error": 0,
               "not_applicable": 0}
    real = [t for t in tasks if "payload" in t]
    results["not_applicable"] = sum(1 for t in tasks if t.get("not_applicable"))
    # Scenario rows carry no payload whether or not the event matched; neither is an error.
    scenario_rows = sum(1 for t in tasks if "not_applicable" in t)
    results["capture_or_variant_error"] = len(tasks) - len(real) - scenario_rows
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(execute, task, store, client, max_calls) for task in real]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            if record.get("cached") or record.get("skipped"):
                results["skipped" if record.get("skipped") else "cached"] += 1
            elif record.get("ok"):
                results["ok"] += 1
            else:
                results["failed"] += 1
    return results


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _p50(values):
    return round(statistics.median(values), 1) if values else None


def _bootstrap_delta(pairs, seed=20261222, resamples=2000):
    """95% CI for mean(b_correct - a_correct) over paired results."""
    if len(pairs) < 5:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(resamples):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        deltas.append(sum(b - a for a, b in sample) / len(sample))
    deltas.sort()
    lo, hi = deltas[int(0.025 * resamples)], deltas[int(0.975 * resamples) - 1]
    return [round(lo, 4), round(hi, 4)]


def _mcnemar_p(b, c):
    """Exact two-sided binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math_comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 4)


def math_comb(n, k):
    result = 1
    for i in range(1, k + 1):
        result = result * (n - k + i) // i
    return result


def is_correct(decision, label):
    truth_class = (label.get("truth_decision") or "").strip().casefold()
    truth_name = (label.get("truth_name") or "").strip().casefold()
    klass = decision_class(decision.get("name"))
    if truth_class:
        if truth_class in {"unknown", "no_bird", "thief"}:
            return klass == truth_class
        if truth_class == "species":
            if klass != "species":
                return False
        else:
            return False
    if truth_name:
        if klass != "species":
            return truth_name in {"unknown bird", "no bird", "thief"} and truth_name == str(decision.get("name") or "").casefold()
        return truth_name in {str(decision.get("categories") or "").casefold(), str(decision.get("name") or "").casefold()}
    return klass == truth_class if truth_class else None


def score(store, labels, variants, doubao_report, events_by_id, seed):
    rows = [r for r in store.records() if r.get("ok")]
    failed = [r for r in store.records() if r.get("ok") is False]
    decisions = {}
    for record in rows:
        event = events_by_id.get(record["event"], {})
        try:
            decision = final_decision(doubao_report, record["text"], event)
            decision["ok"] = True
        except Exception as error:  # noqa: BLE001
            decision = {"ok": False, "error": f"{type(error).__name__}: {str(error)[:160]}"}
        decisions[record["key"]] = decision
    per_variant = {}
    for variant in [BASELINE] + [v["name"] for v in variants]:
        records = [r for r in rows if r["variant"] == variant]
        errors = [r for r in failed if r["variant"] == variant]
        decided = [decisions[r["key"]] for r in records]
        contract_ok = [d for d in decided if d.get("ok")]
        classes = [decision_class(d.get("name")) for d in contract_ok]
        labelled = []
        for record in records:
            label = labels.get(record["event"])
            decision = decisions[record["key"]]
            if label and decision.get("ok"):
                correct = is_correct(decision, label)
                if correct is not None:
                    labelled.append((record["event"], correct, label, record.get("repeat", 0)))
        per_variant[variant] = {
            "calls": len(records), "errors": len(errors), "contract_failures": len(decided) - len(contract_ok),
            "valid_rate": round(len(contract_ok) / len(records), 4) if records else None,
            "classes": {k: classes.count(k) for k in ("species", "unknown", "no_bird", "thief", "invalid")},
            "abstain_rate": round(classes.count("unknown") / len(classes), 4) if classes else None,
            "labelled_n": len({e for e, *_ in labelled}),
            "accuracy": round(sum(c for _, c, *_ in labelled) / len(labelled), 4) if labelled else None,
            "labelled": labelled,
            "latency_p50": _p50([r["latencyMs"] for r in records]),
            "prompt_chars": _p50([r["chars"]["total"] for r in records if r.get("chars")]),
            "images": _p50([r["images"] for r in records if r.get("images")]),
            "input_tokens": _p50([(r.get("usage") or {}).get("input_tokens") for r in records if (r.get("usage") or {}).get("input_tokens")]),
            "output_tokens": _p50([(r.get("usage") or {}).get("output_tokens") for r in records if (r.get("usage") or {}).get("output_tokens")]),
            "proposals": sum(d.get("proposals", 0) for d in contract_ok),
        }
    # Conditional variants only run on the events that match their scenario, so the
    # fair reference is the baseline restricted to exactly those events.
    conditional = {v["name"]: v.get("when") for v in variants if v.get("when")}
    base_correct = {e: c for e, c, _l, r in per_variant[BASELINE]["labelled"] if r == 0}
    for variant, scenario in conditional.items():
        events_here = {e for e, _c, _l, _r in per_variant[variant]["labelled"]}
        same = [base_correct[e] for e in events_here if e in base_correct]
        per_variant[variant]["scenario"] = scenario
        per_variant[variant]["same_events_baseline_accuracy"] = (
            round(sum(same) / len(same), 4) if same else None)
    # Paired comparison against the baseline on labelled events (first repeat).
    base = {(e, r): c for e, c, _l, r in per_variant[BASELINE]["labelled"]}
    for variant, metrics in per_variant.items():
        if variant == BASELINE:
            continue
        pairs = [(base[(e, 0)], c) for e, c, _l, r in metrics["labelled"] if r == 0 and (e, 0) in base]
        b = sum(1 for a, c in pairs if not a and c)
        c_ = sum(1 for a, c in pairs if a and not c)
        metrics["paired_n"] = len(pairs)
        metrics["delta_accuracy"] = round((b - c_) / len(pairs), 4) if pairs else None
        metrics["mcnemar_p"] = _mcnemar_p(b, c_) if pairs else None
        metrics["delta_ci95"] = _bootstrap_delta(pairs, seed)
        metrics["mcnemar_p"] = _mcnemar_p(b, c_)
        metrics["baseline_right_variant_wrong"] = c_
        metrics["variant_right_baseline_wrong"] = b
    # Decision flips between each arm and the baseline (no labels needed).
    base_decision = {r["event"]: decisions[r["key"]].get("name") for r in rows if r["variant"] == BASELINE and decisions[r["key"]].get("ok")}
    for variant, metrics in per_variant.items():
        flipped = same = 0
        for record in rows:
            if record["variant"] != variant or record.get("repeat", 0) != 0:
                continue
            decision = decisions[record["key"]]
            if not decision.get("ok") or record["event"] not in base_decision:
                continue
            if decision.get("name") == base_decision[record["event"]]:
                same += 1
            else:
                flipped += 1
        metrics["flip_rate"] = round(flipped / (flipped + same), 4) if flipped + same else None
    # Stability across repeats for stochastic arms.
    for variant, metrics in per_variant.items():
        by_event = {}
        for record in rows:
            decision = decisions[record["key"]]
            if record["variant"] == variant and decision.get("ok"):
                by_event.setdefault(record["event"], []).append(decision.get("name"))
        repeated = [names for names in by_event.values() if len(names) > 1]
        metrics["repeat_agreement"] = round(sum(max(set(n), key=n.count) == n[0] for n in repeated) / len(repeated), 4) if repeated else None
    # Slices: every label column other than id / truth_*.
    slice_columns = sorted({k for label in labels.values() for k in label if k not in {"id", "truth_name", "truth_decision"}})
    slices = {}
    for column in slice_columns:
        table = {}
        for variant, metrics in per_variant.items():
            groups = {}
            for event, correct, label, _r in metrics["labelled"]:
                groups.setdefault(label.get(column) or "?", []).append(correct)
            table[variant] = {value: {"n": len(v), "accuracy": round(sum(v) / len(v), 3)} for value, v in sorted(groups.items())}
        slices[column] = table
    return {"per_variant": per_variant, "slices": slices}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(value):
    return "-" if value is None else f"{value * 100:.1f}%"


def render_report(metrics, title, variant_axes, labels_available):
    lines = [f"# {title}", "",
             "| 变体 | 维度 | 适用场景 | 调用 | 合同有效 | 弃选率 | 准确率(有标签) | 同一批事件上的基线 | Δ准确率 vs A | 95%CI | McNemar p | 翻转率 | 提示词字数p50 | 图片p50 | 输入tok p50 | 输出tok p50 | 延迟p50 ms |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant, m in metrics["per_variant"].items():
        acc = f"{_pct(m['accuracy'])} (n={m['labelled_n']})" if labels_available else "无标签"
        same = "-" if m.get("same_events_baseline_accuracy") is None else f"{_pct(m['same_events_baseline_accuracy'])} (n={m['labelled_n']})"
        delta = "-" if variant == BASELINE else (f"{m['delta_accuracy'] * 100:+.1f}pp" if m.get("delta_accuracy") is not None else "-")
        ci = "-" if not m.get("delta_ci95") else f"[{m['delta_ci95'][0] * 100:+.1f}, {m['delta_ci95'][1] * 100:+.1f}]"
        p = "-" if variant == BASELINE or m.get("mcnemar_p") is None or not m.get("paired_n") else f"{m['mcnemar_p']:.3f}"
        lines.append(f"| {variant} | {variant_axes.get(variant, '')} | {m.get('scenario') or '全部'} | {m['calls']} | {_pct(m['valid_rate'])} | {_pct(m['abstain_rate'])} | {acc} | {same} | {delta} | {ci} | {p} | {_pct(m.get('flip_rate'))} | {m['prompt_chars']} | {m['images']} | {m['input_tokens'] or '-'} | {m['output_tokens'] or '-'} | {m['latency_p50']} |")
    lines.append("")
    lines.append("调用失败数：" + ", ".join(f"{v}={m['errors']}" for v, m in metrics["per_variant"].items()) + "。")
    if any(m.get("scenario") for m in metrics["per_variant"].values()):
        lines.append("带适用场景的变体只在该场景的事件上运行；“同一批事件上的基线”是基线在完全相同的事件上的准确率，应与它比较，而不是与基线整体比较。")
    if not labels_available:
        lines.append("")
        lines.append("未提供标签：只能比较弃选率、翻转率、成本与延迟，不能判断哪个变体更准。")
    for column, table in metrics["slices"].items():
        lines.extend(["", f"## 按标签列 `{column}` 分组的准确率", "", "| 分组 | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)])
        values = sorted({value for per_variant in table.values() for value in per_variant})
        for value in values:
            lines.append(f"| {value} | " + " | ".join(
                (lambda cell: f"{_pct(cell['accuracy'])} (n={cell['n']})" if cell else "-")(per_variant.get(value)) for per_variant in table.values()) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _diff(text_a, text_b, limit=40):
    lines = list(difflib.unified_diff(text_a.splitlines(), text_b.splitlines(), "A", "variant", lineterm="", n=1))
    return "\n".join(lines[:limit]) + ("\n… (diff truncated)" if len(lines) > limit else "")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="prompt_ab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # --events is required for every command except `extract`, which creates it.
    parser.add_argument("--events", help="events.jsonl (see README for the format, or use `extract`)")
    parser.add_argument("--variants", default=str(HERE / "variants.example.json"))
    parser.add_argument("--run-dir", default=str(HERE / "runs" / "latest"))
    parser.add_argument("--ids", nargs="*", help="only these event ids")
    sub = parser.add_subparsers(dest="command", required=True)

    p_show = sub.add_parser("show", help="print the captured prompt for one event, optionally after a variant")
    p_show.add_argument("--event", required=True)
    p_show.add_argument("--variant")
    p_show.add_argument("--text", action="store_true", help="print the full text instead of sizes and a diff")

    p_plan = sub.add_parser("plan", help="list the matrix that `run` would execute (no API calls)")
    p_plan.add_argument("--only", nargs="*", help="only these variants (A is always included)")
    p_plan.add_argument("--repeats", type=int, default=1, help="repeats for variants marked stochastic")

    p_run = sub.add_parser("run", help="execute the matrix; dry-run unless --live")
    p_run.add_argument("--live", action="store_true", help="really call the model (needs the service credentials in the environment)")
    p_run.add_argument("--workers", type=int, default=2)
    p_run.add_argument("--max-calls", type=int, default=50, help="hard cap on billable calls in this invocation")
    p_run.add_argument("--repeats", type=int, default=1, help="repeats for variants marked stochastic")
    p_run.add_argument("--only", nargs="*", help="only these variants (A is always included)")
    p_run.add_argument("--timeout", type=float, default=120.0)
    p_run.add_argument("--attempts", type=int, default=2)

    p_report = sub.add_parser("report", help="score the responses in the run directory")
    p_report.add_argument("--labels", help="labels CSV (id, truth_name[, truth_decision, slices...])")
    p_report.add_argument("--title", default="提示词 A/B 对比")
    p_report.add_argument("--json", action="store_true")

    p_extract = sub.add_parser("extract", help="build an events file from persisted job results (read-only)")
    p_extract.add_argument("--jobs-root", required=True)
    p_extract.add_argument("--config", default=str(PIPELINE.parent / "config" / "pipeline_config.json"))
    p_extract.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    if args.command == "extract":
        count, warnings = extract_events(args.jobs_root, Path(args.config), args.out)
        print(f"wrote {count} events to {args.out}")
        for warning in warnings[:20]:
            print("warning:", warning)
        return 0
    if not args.events:
        parser.error("--events is required (create one with the `extract` command)")

    doubao_report, bird_cli_module = load_pipeline()
    variants = load_variants(args.variants)
    events = load_events(args.events, set(args.ids) if args.ids else None)
    if not events:
        print("no events selected", file=sys.stderr)
        return 2
    events_by_id = {event["id"]: event for event in events}
    base_dir = Path(args.variants).resolve().parent

    if args.command == "show":
        event = next((e for e in events if e["id"] == args.event), None)
        if event is None:
            print(f"event {args.event!r} not found", file=sys.stderr)
            return 2
        payload = capture_payload(event, doubao_report)
        stored, digests = image_digests(payload)
        print(f"event={event['id']} images={len(digests)} chars={prompt_chars(stored)} params="
              + json.dumps({k: payload.get(k) for k in ('model', 'temperature', 'reasoning', 'max_output_tokens')}, ensure_ascii=False))
        if not args.variant:
            for m, c, item in text_parts(stored):
                if args.text:
                    print(f"\n--- input[{m}].content[{c}] ---\n{item.get('text')}")
                else:
                    text = str(item.get("text") or "")
                    print(f"input[{m}].content[{c}]: {len(text)} chars | {text[:160]!r}")
            return 0
        variant = next((v for v in variants if v["name"] == args.variant), None)
        if variant is None:
            print(f"variant {args.variant!r} not found", file=sys.stderr)
            return 2
        if variant.get("when"):
            applies, reason = scenario_applies(variant["when"], event)
            print(f"scenario {variant['when']}: {'applies' if applies else 'does NOT apply'} to this event ({reason})")
        changed = image_digests(apply_variant(payload, variant, base_dir))[0]
        print(f"\nvariant={args.variant} chars={prompt_chars(changed)} "
              + json.dumps({k: changed.get(k) for k in ('temperature', 'reasoning', 'max_output_tokens')}, ensure_ascii=False))
        for (m, c, a), (_m, _c, b) in zip(text_parts(stored), text_parts(changed)):
            if a.get("text") != b.get("text"):
                print(_diff(str(a.get("text")), str(b.get("text"))))
        return 0

    if args.command == "plan":
        tasks = build_tasks(events, variants, base_dir, doubao_report, bird_cli_module, args.repeats, set(args.only or []))
        billable = [t for t in tasks if "payload" in t]
        print(f"events={len(events)} variants={1 + len(variants)} tasks={len(tasks)} billable_calls={len(billable)} "
              f"(repeats apply to stochastic variants only)")
        for variant in [BASELINE] + [v["name"] for v in variants]:
            mine = [t for t in billable if t["variant"] == variant]
            print(f"  {variant:28} calls={len(mine):4} chars_p50={_p50([t['stored'] and prompt_chars(t['stored'])['total'] for t in mine])} "
                  f"images_p50={_p50([image_count(t['stored']) for t in mine])}")
        for name, counts in scenario_counts(tasks, variants).items():
            print(f"  scenario-limited: {name} applies to {counts['applies']}/{counts['events']} events "
                  f"(the other events are skipped for it and cost nothing)")
        for task in tasks:
            if "error" in task:
                print(f"  ! {task['event']} {task['variant']}: {task['error']}")
        return 0

    if args.command == "run":
        only = set(args.only or [])
        tasks = build_tasks(events, variants, base_dir, doubao_report, bird_cli_module, args.repeats, only)
        store = ResponseStore(Path(args.run_dir) / "responses.jsonl")
        client = None
        if args.live:
            credentials = live_credentials()
            if credentials is None:
                print("--live needs the service credentials (ARK_API_KEY / BIRD_ENV_FILE); none found. Nothing was called.", file=sys.stderr)
                return 3
            client = LiveClient(doubao_report, credentials, args.timeout, args.attempts)
        else:
            print("dry-run: no API calls. Re-run with --live to call the model.")
        results = run(tasks, store, client, args.workers, args.max_calls if args.live else None)
        print(json.dumps(results, ensure_ascii=False))
        if client is not None:
            print(f"billable calls this invocation: {client.calls}")
        return 0

    if args.command == "report":
        labels = load_labels(args.labels) if args.labels else {}
        store = ResponseStore(Path(args.run_dir) / "responses.jsonl")
        metrics = score(store, labels, variants, doubao_report, events_by_id, seed=20261222)
        if args.json:
            trimmed = {v: {k: val for k, val in m.items() if k != "labelled"} for v, m in metrics["per_variant"].items()}
            print(json.dumps({"per_variant": trimmed, "slices": metrics["slices"]}, ensure_ascii=False, indent=2))
        else:
            axes = {v["name"]: v.get("axis", "") for v in variants}
            print(render_report(metrics, args.title, axes, bool(labels)))
        return 0
    return 1


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
