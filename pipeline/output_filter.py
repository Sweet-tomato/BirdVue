"""Output quality gate: drop dirty identification results before returning them.

Rules (configured under ``outputFilter`` in pipeline_config.json):
- ``non_bird_name``: the returned name is a non-bird animal label (squirrel,
  snake, rat, thief, ...) and it does not resolve to an AviList bird, so real
  birds such as "Squirrel Cuckoo" are kept.
- ``low_confidence_unknown``: ``Unknown`` / ``Unknown Bird`` result with
  confidence below ``unknownConfidenceThreshold``; ``No Bird`` stays exempt.
- ``low_confidence_species``: species-level result with confidence below
  ``lowConfidenceSpeciesThreshold``.
- ``high_confidence_genus``: ``Uncertain <Genus> species`` result with
  confidence at or above ``highConfidenceGenusThreshold``.
- ``no_bird_frames``: the detector gate skipped the VLM call and the event
  should not be returned.
"""
from __future__ import annotations

import re

GENERIC_NAMES = {"", "Unknown", "Unknown Bird", "No Bird"}
ALLOWED_ANIMAL_NAMES = {"squirrel", "松鼠", "偷吃贼", "thief"}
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
    animal_key = name.casefold()
    if (
        animal_key in ALLOWED_ANIMAL_NAMES
        or "squirrel" in animal_key
        or "松鼠" in animal_key
        or "偷吃贼" in animal_key
    ):
        # Real birds such as "Squirrel Cuckoo" contain animal words; resolve
        # first and fall through to the species rules instead of treating them
        # as thief output.
        resolve = resolver or _default_resolver
        if resolve(name) is None:
            # Squirrel events are a valid product output: the VLM writes the
            # animal name itself. Keep them even though they are not AviList
            # species, but require an explicit animal flag and a minimum
            # confidence so a fallback "thief" guess is not output.
            specific_flags = ("squirrel", "raccoon", "rattus", "snake", "opossum")
            if not any(report.get(field) is True for field in specific_flags):
                return [{"rule": "thief_without_animal_flag", "name": name}]
            threshold = float(settings.get("thiefMinimumConfidence", 0.5))
            confidence = report.get("confidence")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
                return [{"rule": "low_confidence_thief", "name": name,
                         "confidence": confidence, "threshold": threshold}]
            if float(confidence) < threshold:
                return [{"rule": "low_confidence_thief", "name": name,
                         "confidence": confidence, "threshold": threshold}]
            return []
    if bool(settings.get("dropNoBirdResults", False)) and name == "No Bird":
        return [{"rule": "no_bird_result", "name": name}]
    if name not in GENERIC_NAMES and _name_has_non_bird_term(name, settings):
        resolve = resolver or _default_resolver
        if resolve(name) is None:
            return [{"rule": "non_bird_name", "name": name}]
    open_set_escape = (
        ((result or {}).get("meta") or {}).get("decisionSource")
        == "doubao_open_set_escape_review"
    )
    if open_set_escape and bool(settings.get("exemptOpenSetEscape", True)):
        # Validated open-set proposals carry their own confidence gate and are
        # capped below the species threshold on purpose; do not re-drop them.
        return []
    if name in UNKNOWN_NAMES:
        threshold = float(settings.get("unknownConfidenceThreshold", 0.5))
        if confidence is not None and confidence < threshold:
            return [{
                "rule": "low_confidence_unknown",
                "name": name,
                "confidence": round(confidence, 4),
                "threshold": threshold,
            }]
        return []
    if name in GENERIC_NAMES:
        return []
    if confidence is None:
        return []
    if name.startswith("Uncertain ") and name.endswith(" species"):
        threshold = float(settings.get("highConfidenceGenusThreshold", 0.5))
        if confidence >= threshold:
            return [{
                "rule": "high_confidence_genus",
                "name": name,
                "confidence": round(confidence, 4),
                "threshold": threshold,
            }]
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
