"""The report stage of scripts/evaluate.py, run on tiny fake predictions (no GPU, no model)."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "evaluate_script", Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)

GOLD = {"title": "ML Engineer", "company": "Acme", "location": "Berlin", "work_model": "hybrid",
        "seniority": "mid-level", "required_skills": ["Python", "SQL"], "nice_to_have": [],
        "salary": "", "language": "English"}


def make(tmp_path, monkeypatch, raws):
    """Write one fake test ad per entry in `raws` and the matching prediction file for 'base_zero'."""
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    test = [{"id": f"ad{i}", "source": "ashby" if i % 2 else "greenhouse", "input": "x",
             "output": json.dumps(GOLD)} for i in range(len(raws))]
    lines = [json.dumps({"id": f"ad{i}", "raw": raw, "prompt_tokens": 10, "new_tokens": 5,
                         "hit_max_new_tokens": False, "seconds": 1.0}) for i, raw in enumerate(raws)]
    (tmp_path / "predictions_base_zero.jsonl").write_text("\n".join(lines), encoding="utf-8")
    return test


def test_perfect_prediction_scores_one_everywhere(tmp_path, monkeypatch):
    test = make(tmp_path, monkeypatch, [json.dumps(GOLD)] * 4)
    s = ev.summarize(ev.score_system("base_zero", test))
    assert s["n"] == 4
    assert s["strict"]["mean_of_fields"]["mean"] == 1.0
    assert s["validity"]["strict_json"]["mean"] == 1.0
    assert s["validity"]["schema_valid"]["mean"] == 1.0


def test_unparseable_output_scores_zero_even_on_empty_gold_fields(tmp_path, monkeypatch):
    # gold salary and nice_to_have are empty; an output with no JSON must still get 0 there.
    test = make(tmp_path, monkeypatch, ["Sorry, I cannot do that."] * 3)
    scored = ev.score_system("base_zero", test)
    s = ev.summarize(scored)
    assert s["strict"]["salary"]["mean"] == 0.0
    assert s["strict"]["nice_to_have"]["mean"] == 0.0
    assert s["validity"]["lenient_json"]["mean"] == 0.0


def test_chatty_but_correct_json_counts_as_lenient_not_strict(tmp_path, monkeypatch):
    raw = "Sure! Here it is: " + json.dumps(GOLD) + " Hope that helps."
    test = make(tmp_path, monkeypatch, [raw, json.dumps(GOLD)])
    s = ev.summarize(ev.score_system("base_zero", test))
    assert s["validity"]["strict_json"]["mean"] == 0.5
    assert s["validity"]["lenient_json"]["mean"] == 1.0
    assert s["strict"]["title"]["mean"] == 1.0  # scored on the lenient parse


def test_missing_prediction_is_an_error_not_a_silent_zero(tmp_path, monkeypatch):
    test = make(tmp_path, monkeypatch, [json.dumps(GOLD)] * 2)
    test.append({"id": "ad_unpredicted", "source": "ashby", "input": "x", "output": json.dumps(GOLD)})
    with pytest.raises(SystemExit):
        ev.score_system("base_zero", test)


def test_few_shot_messages_build_from_training_rows():
    from jdx.prompts import build_messages

    train = [{"id": f"t{i}", "company_group": f"c{i}", "source": "greenhouse",
              "input": "ad " + "x" * i, "output": json.dumps(GOLD)} for i in range(5)]
    shots = ev.few_shots(train, k=3)
    msgs = build_messages("the new ad", shots)
    # system + 3 x (user, assistant) + final user
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert json.loads(msgs[2]["content"]) == GOLD
    assert msgs[-1]["content"] == "the new ad"


def test_error_breakdown_counts_empty_work_model_and_company_in_location():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from error_breakdown import breakdown

    gold = dict(GOLD, work_model="hybrid")
    test = [{"id": "a", "output": json.dumps(gold)}, {"id": "b", "output": json.dumps(gold)}]
    bad_a = dict(gold, work_model="", location="Acme")  # missed work_model, copied company into location
    bad_b = dict(gold, location="Hybrid - Berlin")  # work-model word inside location
    out = breakdown(test, {"a": json.dumps(bad_a), "b": json.dumps(bad_b)})
    assert out["work_model"]["said_empty"] == 1 and out["work_model"]["right"] == 1
    assert out["location"]["company_name_copied_into_location"] == 1
    assert out["location"]["work_model_word_inside_location"] == 1


def test_header_rule_copies_first_three_lines_and_leaves_the_rest_empty():
    ad = "ML Engineer\nAcme\nBerlin\n\nWe are hiring. Python and SQL required."
    out = ev.header_rule(ad)
    assert (out["title"], out["company"], out["location"]) == ("ML Engineer", "Acme", "Berlin")
    assert out["language"] == "English"
    assert out["work_model"] == "" and out["salary"] == "" and out["required_skills"] == []


def test_header_rule_with_no_location_line_gives_empty_location():
    assert ev.header_rule("Engineer\nAcme\n\nBody text")["location"] == ""
    assert ev.header_rule("Only a title")["company"] == ""


def test_header_rule_scores_one_on_header_fields_and_zero_on_a_skills_field(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    gold = dict(GOLD, work_model="", seniority="", salary="", nice_to_have=[])
    ad = "ML Engineer\nAcme\nBerlin\n\nPython and SQL."
    test = [{"id": "a", "source": "ashby", "input": ad, "output": json.dumps(gold)}]
    s = ev.summarize(ev.score_system("header_rule", test))
    assert s["strict"]["title"]["mean"] == s["strict"]["company"]["mean"] == 1.0
    assert s["strict"]["location"]["mean"] == 1.0
    assert s["strict"]["required_skills"]["mean"] == 0.0
    # empty gold fields and English are right: work_model, seniority, nice_to_have, salary, language
    assert s["strict"]["mean_of_non_header_fields"]["mean"] == round(5 / 6, 4)
