from jdx.parsing import coerce_prediction, is_schema_valid, parse_lenient, parse_strict

OK = ('{"title": "x", "company": "y", "location": "", "work_model": "", "seniority": "", '
      '"required_skills": ["a"], "nice_to_have": [], "salary": "", "language": "English"}')


def test_strict_accepts_plain_and_fenced_json():
    assert parse_strict(OK)["title"] == "x"
    assert parse_strict("```json\n" + OK + "\n```")["title"] == "x"


def test_strict_rejects_talk_around_the_json_but_lenient_recovers_it():
    wrapped = "Sure! Here you go: " + OK + " Hope that helps."
    assert parse_strict(wrapped) is None
    assert parse_lenient(wrapped)["company"] == "y"


def test_non_object_json_is_not_a_prediction():
    assert parse_strict("[1, 2]") is None
    assert parse_lenient("just words") is None
    assert parse_lenient('{"broken": ') is None


def test_schema_validity():
    assert is_schema_valid(parse_strict(OK))
    assert not is_schema_valid(None)
    assert not is_schema_valid(parse_strict('{"title": "x"}'))
    assert not is_schema_valid(parse_strict(OK.replace('["a"]', '"a"')))


def test_coerce_fills_missing_and_drops_bad_types():
    out = coerce_prediction({"title": 5, "required_skills": ["a", 3]})
    assert out["title"] == "" and out["required_skills"] == ["a"] and out["salary"] == ""
