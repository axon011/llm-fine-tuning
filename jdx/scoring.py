"""Scorers and bootstrap intervals. Pure Python + numpy, so they run in CI without a GPU.

Rules (also written down in docs/LEARNING.md):
  * Text fields: exact match after normalising case, spaces and edge punctuation = 1, else 0.
  * Empty gold + empty prediction = 1 (the model correctly said "not stated").
    Empty gold + non-empty prediction = 0 (it made something up).
    Non-empty gold + empty prediction = 0 (it missed it).
  * List fields: set F1 over normalised items, with the same empty rule.
  * An output that is not a JSON object scores 0 on every field, even where gold is empty.
  * "Lenient" variants also accept one string containing the other. They are reported next to
    the strict scores, never instead of them.
"""

import re
import unicodedata

import numpy as np

from jdx.parsing import coerce_prediction
from jdx.schema import FIELDS, LIST_FIELDS, STRING_FIELDS


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip(" \t\n.,;:")


def score_string(pred: str, gold: str) -> float:
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def score_string_lenient(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return 1.0
    if not p or not g:
        return 0.0
    return 1.0 if (p in g or g in p) else 0.0


def _items(xs: list[str]) -> set[str]:
    return {n for n in (normalize(x) for x in xs) if n}


def _prf(tp_pred: float, n_pred: int, tp_gold: float, n_gold: int) -> dict:
    precision = tp_pred / n_pred
    recall = tp_gold / n_gold
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def score_list(pred: list[str], gold: list[str]) -> dict:
    """Set precision / recall / F1 over normalised items."""
    p, g = _items(pred), _items(gold)
    if not p and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not p or not g:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    hit = len(p & g)
    return _prf(hit, len(p), hit, len(g))


def _soft_match(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 3 and (a in b or b in a))


def score_list_lenient(pred: list[str], gold: list[str]) -> dict:
    """Like score_list, but an item matches if equal or one contains the other (>= 3 chars)."""
    p, g = _items(pred), _items(gold)
    if not p and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not p or not g:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp_pred = sum(any(_soft_match(x, y) for y in g) for x in p)
    tp_gold = sum(any(_soft_match(x, y) for x in p) for y in g)
    return _prf(tp_pred, len(p), tp_gold, len(g))


def score_example(pred: dict | None, gold: dict) -> dict:
    """Per-field strict and lenient scores for one example.

    Returns {"strict": {field: float}, "lenient": {field: float}, "list_detail": {...}}.
    Both score dicts use the list F1 for list fields. pred=None means no JSON object.
    """
    if pred is None:
        zeros = dict.fromkeys(FIELDS, 0.0)
        return {"strict": dict(zeros), "lenient": dict(zeros),
                "list_detail": {f: {"precision": 0.0, "recall": 0.0, "f1": 0.0}
                                for f in LIST_FIELDS}}
    pred = coerce_prediction(pred)
    strict, lenient, detail = {}, {}, {}
    for f in STRING_FIELDS:
        strict[f] = score_string(pred[f], gold[f])
        lenient[f] = score_string_lenient(pred[f], gold[f])
    for f in LIST_FIELDS:
        s = score_list(pred[f], gold[f])
        strict[f] = s["f1"]
        lenient[f] = score_list_lenient(pred[f], gold[f])["f1"]
        detail[f] = s
    return {"strict": strict, "lenient": lenient, "list_detail": detail}


def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean: resample the examples with replacement.

    Returns (mean, low, high). The interval says how much the mean would move if we had drawn a
    different test set of the same size from the same kind of ads. It does not cover label
    noise, training randomness, or ads unlike these.
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap_diff(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """CI of mean(a - b) for two systems scored on the SAME examples (same resamples)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(d, n_boot=n_boot, seed=seed, alpha=alpha)
