"""Every scorer, including the empty-field rules the first version got wrong."""

import math

import pytest

from jdx.schema import FIELDS
from jdx.scoring import (
    bootstrap_ci,
    normalize,
    paired_bootstrap_diff,
    score_example,
    score_list,
    score_list_lenient,
    score_string,
    score_string_lenient,
)

GOLD = {
    "title": "AI Engineer", "company": "Acme", "location": "Berlin, Germany",
    "work_model": "hybrid", "seniority": "", "required_skills": ["Python", "RAG"],
    "nice_to_have": [], "salary": "", "language": "English",
}


def test_normalize_case_space_punct():
    assert normalize("  AI   Engineer. ") == "ai engineer"


# --- strings ---------------------------------------------------------------------------
def test_string_exact_ignores_case_and_edge_punctuation():
    assert score_string("ai engineer", "AI Engineer.") == 1.0


def test_string_mismatch_is_zero_not_half():
    assert score_string("AI Engineer II", "AI Engineer") == 0.0


def test_empty_gold_empty_pred_is_correct():
    # The first version scored this 0, which made salary look much worse than it was.
    assert score_string("", "") == 1.0


def test_empty_gold_nonempty_pred_is_hallucination():
    assert score_string("remote", "") == 0.0


def test_nonempty_gold_empty_pred_is_a_miss():
    assert score_string("", "remote") == 0.0


def test_lenient_accepts_containment_but_not_empty_vs_nonempty():
    assert score_string_lenient("Berlin", "Berlin, Germany") == 1.0
    assert score_string_lenient("Berlin, Germany", "Berlin") == 1.0
    assert score_string_lenient("", "Berlin") == 0.0
    assert score_string_lenient("Berlin", "") == 0.0
    assert score_string_lenient("", "") == 1.0
    assert score_string_lenient("Munich", "Berlin") == 0.0


# --- lists -----------------------------------------------------------------------------
def test_list_f1_known_value():
    # pred {python, go}, gold {python, rag, sql}: tp=1, P=1/2, R=1/3, F1=0.4
    s = score_list(["Python", "Go"], ["python", "RAG", "SQL"])
    assert s["precision"] == pytest.approx(0.5)
    assert s["recall"] == pytest.approx(1 / 3)
    assert s["f1"] == pytest.approx(0.4)


def test_list_perfect_and_disjoint():
    assert score_list(["a", "b"], ["B", "A"])["f1"] == 1.0
    assert score_list(["a"], ["b"])["f1"] == 0.0


def test_list_empty_rules():
    assert score_list([], [])["f1"] == 1.0          # correctly said "none"
    assert score_list(["x"], [])["f1"] == 0.0       # invented items
    assert score_list([], ["x"])["f1"] == 0.0       # missed everything


def test_list_duplicates_and_blanks_do_not_inflate():
    assert score_list(["Python", "python", " "], ["Python"])["f1"] == 1.0


def test_list_lenient_credits_partial_phrases_only_from_three_chars():
    assert score_list_lenient(["Python 3"], ["Python"])["f1"] == 1.0
    assert score_list_lenient(["Go"], ["Golang"])["f1"] == 0.0   # 'go' is too short to count
    assert score_list_lenient([], [])["f1"] == 1.0


# --- whole examples --------------------------------------------------------------------
def test_perfect_prediction_scores_one_everywhere():
    s = score_example(dict(GOLD), GOLD)
    assert all(v == 1.0 for v in s["strict"].values())
    assert set(s["strict"]) == set(FIELDS)


def test_no_json_scores_zero_even_on_empty_gold_fields():
    s = score_example(None, GOLD)
    assert all(v == 0.0 for v in s["strict"].values())
    assert s["strict"]["salary"] == 0.0   # gold salary is empty; no output is still not credit


def test_wrongly_typed_field_counts_as_empty_not_a_crash():
    pred = dict(GOLD, required_skills="Python", location=None)
    s = score_example(pred, GOLD)
    assert s["strict"]["required_skills"] == 0.0
    assert s["strict"]["location"] == 0.0


# --- bootstrap -------------------------------------------------------------------------
def test_bootstrap_interval_brackets_mean_and_is_seeded():
    vals = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    m, lo, hi = bootstrap_ci(vals, n_boot=2000, seed=3)
    assert m == pytest.approx(0.7)
    assert lo <= m <= hi
    assert bootstrap_ci(vals, n_boot=2000, seed=3) == (m, lo, hi)


def test_bootstrap_constant_values_have_zero_width():
    m, lo, hi = bootstrap_ci([1.0] * 20, n_boot=500)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)


def test_bootstrap_empty_is_nan():
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def test_wider_interval_with_fewer_examples():
    rng_vals = [0, 1] * 50
    w_big = bootstrap_ci(rng_vals, n_boot=2000)
    w_small = bootstrap_ci(rng_vals[:10], n_boot=2000)
    assert (w_small[2] - w_small[1]) > (w_big[2] - w_big[1])


def test_paired_diff_detects_a_consistent_gap():
    a = [1.0] * 30
    b = [0.0] * 30
    m, lo, hi = paired_bootstrap_diff(a, b, n_boot=500)
    assert m == 1.0 and lo == 1.0 and hi == 1.0
