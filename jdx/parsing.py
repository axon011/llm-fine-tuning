"""Turn raw model text into a prediction dict, and say how clean the output was."""

import json
import re

from jdx.schema import FIELDS, LIST_FIELDS, STRING_FIELDS

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_strict(text: str) -> dict | None:
    """The whole output must be one JSON object (a markdown fence around it is tolerated)."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_lenient(text: str) -> dict | None:
    """Strict parse, else the first '{' to the last '}' (the model talked around its JSON)."""
    obj = parse_strict(text)
    if obj is not None:
        return obj
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def is_schema_valid(obj: dict | None) -> bool:
    """All nine keys present, strings where strings belong, lists of strings where lists belong."""
    if obj is None or not all(k in obj for k in FIELDS):
        return False
    if not all(isinstance(obj[k], str) for k in STRING_FIELDS):
        return False
    return all(isinstance(obj[k], list) and all(isinstance(x, str) for x in obj[k])
               for k in LIST_FIELDS)


def coerce_prediction(obj: dict) -> dict:
    """Make a parsed object scorable: missing or wrongly typed fields count as empty.

    A model that returns 'required_skills': 'Python' gets credit for nothing, not a crash.
    """
    out = {}
    for k in STRING_FIELDS:
        v = obj.get(k, "")
        out[k] = v if isinstance(v, str) else ""
    for k in LIST_FIELDS:
        v = obj.get(k, [])
        out[k] = [x for x in v if isinstance(x, str)] if isinstance(v, list) else []
    return out
