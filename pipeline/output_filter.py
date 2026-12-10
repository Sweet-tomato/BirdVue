"""Output quality gate: drop dirty identification results before returning them.

Rules (configured under ``outputFilter`` in pipeline_config.json):
- ``low_confidence_species``: species-level result with confidence below
  ``lowConfidenceSpeciesThreshold``.
- ``high_confidence_genus``: ``Uncertain <Genus> species`` result with
  confidence at or above ``highConfidenceGenusThreshold``.

Unknown / No Bird results are not filtered by these rules.
"""
from __future__ import annotations

GENERIC_NAMES = {"", "Unknown", "Unknown Bird", "No Bird"}


def dirty_result_reasons(result, settings):
    settings = settings or {}
    if not bool(settings.get("enabled", False)):
        return []
    report = (result or {}).get("report") or {}
    name = str(report.get("name") or "").strip()
    if name in GENERIC_NAMES:
        return []
    confidence = report.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return []
    confidence = float(confidence)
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
