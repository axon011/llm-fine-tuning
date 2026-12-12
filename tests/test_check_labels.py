"""The label checker must flag an invented skill and a seniority that breaks the rule."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "data"))
from check_labels import check_example, norm, seniority_by_rule  # noqa: E402

AD = """Senior Backend Engineer
Acme
Berlin, Germany

We need 6+ years of Python and Node.js experience. Nice to have: Kubernetes.
Salary: 90,000 - 120,000 EUR. Hybrid, 3 days in the office.
"""
GOOD = {
    "title": "Senior Backend Engineer", "company": "Acme", "location": "Berlin, Germany",
    "work_model": "hybrid", "seniority": "senior", "required_skills": ["Python", "NodeJS"],
    "nice_to_have": ["Kubernetes"], "salary": "90,000-120,000 EUR", "language": "English",
}


def test_clean_label_has_no_flags():
    assert check_example(AD, GOOD) == []


def test_invented_skill_is_flagged():
    bad = {**GOOD, "required_skills": ["Python", "Docker"]}
    assert any("'Docker' not in text" in f for f in check_example(AD, bad))


def test_wrong_salary_figure_is_flagged():
    bad = {**GOOD, "salary": "95,000-120,000 EUR"}
    assert any("95,000" in f for f in check_example(AD, bad))


def test_seniority_rule():
    assert seniority_by_rule("Senior Engineer", "") == "senior"
    assert seniority_by_rule("Member of Technical Staff (Engineer)", "3+ years") == "mid-level"
    assert seniority_by_rule("Engineer", "Entry-level role") == "entry-level"
    assert seniority_by_rule("Engineer", "needs 6+ years") == "senior"
    assert seniority_by_rule("Engineer", "2+ years of Python") == "mid-level"
    assert seniority_by_rule("Engineer", "no level given") == ""
    bad = {**GOOD, "seniority": "mid-level"}
    assert any("rule says 'senior'" in f for f in check_example(AD, bad))


def test_norm_tolerates_plural_dot_and_hyphen():
    assert norm("Node.js") == norm("NodeJS")
    assert norm("LLMs") == norm("LLM")


def test_every_committed_label_has_all_keys_and_vocab():
    for j in sorted((Path(__file__).parent.parent / "data" / "raw").glob("*.json")):
        label = json.loads(j.read_text(encoding="utf-8"))
        assert j.with_suffix(".txt").exists(), j.name
        flags = [f for f in check_example(j.with_suffix(".txt").read_text(encoding="utf-8"), label)
                 if "vocabulary" in f or "missing keys" in f]
        assert flags == [], (j.name, flags)


def test_leak_lines_flags_label_field_lines_and_ignores_prose():
    from check_labels import leak_lines

    text = ("Title\nLanguage: English\n- Work model: hybrid\nWe value language skills: Python, Go\n"
            "Seniority:  senior\nLocation: Berlin\n")
    assert leak_lines(text) == ["Language: English", "- Work model: hybrid", "Seniority:  senior"]
