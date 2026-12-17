"""Shared validation for same-genus reference contrast notes.

A usable note must name one visible field, a positive description, a
contrasting description, and the candidate species it is contrasted with:

    bill is red, not yellow as in Turdus mandarinus

The index builder and the runtime both call :func:`parse_contrast` so a stale
or hand-edited index cannot inject malformed notes into the prompt.
"""
from __future__ import annotations

import re

FIELD_ORDER = (
    "crest",
    "head_pattern",
    "bill",
    "iris",
    "wing_marks",
    "body",
    "tail_shape",
    "bare_skin",
    "plumage",
    "face",
    "throat",
    "breast",
    "belly",
    "back",
    "rump",
    "undertail_coverts",
    "underwing",
    "eye-ring",
    "nape",
    "crown",
    "leg",
)

FIELD_RE = re.compile(
    r"\b(" + "|".join(re.escape(field) for field in FIELD_ORDER) + r") is ",
    re.IGNORECASE,
)
TARGET_RE = re.compile(r"[A-Z][a-z]+(?: [a-z]+){0,2}")
TRAILING_RE = re.compile(r"[\s.;,]+$")


def genus_of(name: str) -> str:
    return str(name or "").strip().split(" ", 1)[0].casefold()


def parse_contrast(note: str) -> dict | None:
    """Return ``{field, target, note}`` for a valid contrast note."""
    text = " ".join(str(note or "").split()).strip()
    if not text:
        return None
    match = FIELD_RE.search(text)
    if match is None:
        return None
    text = TRAILING_RE.sub("", text[match.start():])
    lowered = text.casefold()
    if " not " not in lowered or " as in " not in lowered:
        return None
    raw_target = text.rsplit(" as in ", 1)[1].strip()
    raw_target = re.split(r"[,;(]", raw_target, maxsplit=1)[0].strip()
    raw_target = TRAILING_RE.sub("", raw_target)
    if TARGET_RE.fullmatch(raw_target) is None:
        return None
    if raw_target.casefold() not in lowered:
        return None
    return {
        "field": match.group(1).casefold(),
        "target": raw_target,
        "note": text,
    }
