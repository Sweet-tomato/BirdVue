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
- genus / family decisions: keep the event but clear the name (via
  ``clean_result_species_name``), so only explicit species labels are returned.
- thief events: a non-bird/``thief`` name with an animal flag (squirrel,
  snake, raccoon, rattus, opossum) is kept unless confidence is below
  ``lowConfidenceThiefThreshold`` (falls back to the species threshold);
  a bare ``thief`` label with no flag is dropped.
- ``exemptOpenSetEscape``: results from the open-set escape review are
  exempt from the confidence gate.
- ``low_confidence_species``: species-level result with confidence below
  ``lowConfidenceSpeciesThreshold``.
- ``no_bird_frames``: the detector gate skipped the VLM call and the event
  should not be returned.
"""
from __future__ import annotations

import re

GENERIC_NAMES = {"", "Unknown", "Unknown Bird", "No Bird"}
UNKNOWN_NAMES = {"Unknown", "Unknown Bird"}
RESOLVER_UNAVAILABLE = object()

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
        if any(ord(character) > 127 for character in term):
            # Chinese terms have no ASCII word boundaries; keep substring match.
            if term in lowered:
                return True
        elif " " in term:
            if term in lowered:
                return True
        elif term in tokens:
            # Token match only: "cat" must not match "Cattle Egret", and
            # "snake" must not match "Snakebird".
            return True
    return False


def _default_resolver(name):
    try:
        from bird_cli import resolve_species_entry
    except Exception:  # noqa: BLE001 - registry unavailable stays neutral
        return RESOLVER_UNAVAILABLE
    try:
        return resolve_species_entry(name)
    except Exception:  # noqa: BLE001
        return RESOLVER_UNAVAILABLE


def _review_decision(result):
    """读取 meta.review.decision；任一层不是 dict 都返回 None（保持原防御行为）。"""
    meta = (result or {}).get("meta") or {}
    review = meta.get("review") if isinstance(meta, dict) else None
    return review.get("decision") if isinstance(review, dict) else None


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
    exempt_open_set = bool(settings.get("exemptOpenSetEscape")) and (
        (result or {}).get("meta") or {}
    ).get("decisionSource") == "doubao_open_set_escape_review"
    if _review_decision(result) in {"genus", "family"}:
        # 只到属/科的结果不返回名称（由 clean_result_species_name 清空），
        # 本函数保持纯判断，不原地改数据。
        return []
    if name not in GENERIC_NAMES and _name_has_non_bird_term(name, settings):
        flagged = any(
            report.get(flag) is True
            for flag in ("squirrel", "snake", "raccoon", "rattus", "opossum")
        )
        if name.casefold() in {"thief", "偷吃贼"} and not flagged:
            return [{"rule": "thief_without_animal_flag", "name": name}]
        resolve = resolver or _default_resolver
        resolved = resolve(name)
        if resolved is RESOLVER_UNAVAILABLE:
            # The taxonomy registry is not available. Do not turn "unknown
            # whether this is a bird" into a non-bird drop; fall through to the
            # ordinary confidence gate instead.
            pass
        elif resolved is None:
            if flagged:
                thief_threshold = float(settings.get(
                    "lowConfidenceThiefThreshold",
                    settings.get("lowConfidenceSpeciesThreshold", 0.5),
                ))
                effective = 0.0 if confidence is None else confidence
                if effective < thief_threshold:
                    return [{
                        "rule": "low_confidence_thief",
                        "name": name,
                        "confidence": round(effective, 4),
                        "threshold": thief_threshold,
                    }]
                return []
            return [{"rule": "non_bird_name", "name": name}]
    if name in UNKNOWN_NAMES:
        return []
    if name in GENERIC_NAMES:
        return []
    effective_confidence = 0.0 if confidence is None else confidence
    threshold = float(settings.get("lowConfidenceSpeciesThreshold", 0.5))
    if effective_confidence < threshold and not exempt_open_set:
        return [{
            "rule": "low_confidence_species",
            "name": name,
            "confidence": round(effective_confidence, 4),
            "threshold": threshold,
        }]
    return []


def clean_result_species_name(result, settings):
    """清空属/科级与低置信 Unknown 结果的名称（调用方在判断无误后显式调用）。"""
    settings = settings or {}
    if not bool(settings.get("enabled", False)):
        return
    report = (result or {}).get("report") or {}
    if _review_decision(result) in {"genus", "family"}:
        _clear_species_name(result, report)
        return
    name = str(report.get("name") or "").strip()
    if name not in UNKNOWN_NAMES:
        return
    confidence = report.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        _clear_species_name(result, report)
        return
    threshold = float(settings.get("unknownConfidenceThreshold", 0.4))
    if float(confidence) < threshold:
        _clear_species_name(result, report)
