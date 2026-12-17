"""Output quality gate: drop dirty identification results before returning them.

Rules (configured under ``outputFilter`` in pipeline_config.json):
- ``person_present``: the report flags a person in frame; the whole event is
  dropped regardless of the species result.
- ``non_bird_name``: the returned name is a non-bird animal label (squirrel,
  snake, rat, thief, ...) and it does not resolve to an AviList bird, so real
  birds such as "Squirrel Cuckoo" are kept.
- ``low_confidence_unknown``: ``Unknown`` / ``Unknown Bird`` result with
  confidence below ``unknownConfidenceThreshold`` keeps the event but clears
  the name, so the device receives an empty label instead of a dropped result.
  ``No Bird`` stays exempt.
- genus / family decisions: keep the event but clear the name, so only
  explicit species labels are returned.
- ``low_confidence_species``: species-level result with confidence below
  ``lowConfidenceSpeciesThreshold``.
- ``no_bird_frames``: the detector gate skipped the VLM call and the event
  should not be returned.
"""
from __future__ import annotations

import re

GENERIC_NAMES = {"", "Unknown", "Unknown Bird", "No Bird"}
UNKNOWN_NAMES = {"Unknown", "Unknown Bird"}

DEFAULT_NON_BIRD_TERMS = [
    "squirrel", "snake", "rat", "mouse", "raccoon", "opossum", "thief",
    "human", "person", "cat", "dog", "hedgehog",
    "松鼠", "蛇", "鼠", "偷吃贼", "浣熊", "负鼠",
]


def _non_bird_terms(settings):
    terms = settings.get("nonBirdNameTerms")
    if isinstance(terms, list) and terms:
        return [str(term).strip().lower() for term in terms if str(term).strip()]
    return DEFAULT_NON_BIRD_TERMS


def _name_has_non_bird_term(name, settings):
    lowered = name.lower()
    tokens = set(re.findall(r"[a-z]+", lowered))
    for term in _non_bird_terms(settings):
        if term in tokens or term in lowered:
            return True
    return False


def _default_resolver(name):
    try:
        from bird_cli import resolve_species_entry
    except Exception:  # noqa: BLE001 - registry unavailable stays neutral
        return None
    try:
        return resolve_species_entry(name)
    except Exception:  # noqa: BLE001
        return None


def _clear_species_name(result, report):
    """清空物种名称及其对外副本。

    调用方在过滤之前已把 name/categories 复制成顶层 commonName/scientificName，
    只改 report.name 会让属名或 "Unknown Bird" 仍然返回给调用方。
    """
    report["name"] = ""
    report["categories"] = ""
    if isinstance(result, dict):
        if "commonName" in result:
            result["commonName"] = ""
        if "scientificName" in result:
            result["scientificName"] = ""


def dirty_result_reasons(result, settings, resolver=None):
    settings = settings or {}
    if not bool(settings.get("enabled", False)):
        return []
    if (
        settings.get("dropNoBirdFrames")
        and ((result or {}).get("meta") or {}).get("decisionSource")
        == "local_detection_gate_no_bird"
    ):
        return [{"rule": "no_bird_frames"}]
    report = (result or {}).get("report") or {}
    name = str(report.get("name") or "").strip()
    confidence = report.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = None
    else:
        confidence = float(confidence)
    if bool(settings.get("dropPersonAlways", True)) and report.get("person") is True:
        return [{"rule": "person_present", "name": name}]
    meta = (result or {}).get("meta") or {}
    review = meta.get("review") if isinstance(meta, dict) else None
    decision = review.get("decision") if isinstance(review, dict) else None
    if decision in {"genus", "family"}:
        # 只到属/科的结果不返回名称，避免非明确物种数据。
        _clear_species_name(result, report)
        return []
    if name not in GENERIC_NAMES and _name_has_non_bird_term(name, settings):
        resolve = resolver or _default_resolver
        if resolve(name) is None:
            return [{"rule": "non_bird_name", "name": name}]
    if name in UNKNOWN_NAMES:
        threshold = float(settings.get("unknownConfidenceThreshold", 0.4))
        if confidence is not None and confidence < threshold:
            # 低置信未确认结果保留事件，只清空名称，不整条丢弃。
            _clear_species_name(result, report)
        return []
    if name in GENERIC_NAMES:
        return []
    if confidence is None:
        return []
    threshold = float(settings.get("lowConfidenceSpeciesThreshold", 0.5))
    if confidence < threshold:
        return [{
            "rule": "low_confidence_species",
            "name": name,
            "confidence": round(confidence, 4),
            "threshold": threshold,
        }]
    return []
