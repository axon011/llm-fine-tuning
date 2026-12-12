"""API tests with a fake model: no GPU, no download."""

import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.service import ExtractionFailed, extract

GOOD = {"title": "ML Engineer", "company": "Acme", "location": "Berlin", "work_model": "hybrid",
        "seniority": "mid-level", "required_skills": ["Python"], "nice_to_have": [],
        "salary": "", "language": "English"}
AD = "ML Engineer at Acme in Berlin. Hybrid. 3+ years of Python required."


class FakeExtractor:
    """Returns the queued outputs in order and records how it was called."""

    adapter = "fake-adapter"

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, jd_text, *, retry=False):
        self.calls.append(retry)
        return self.outputs.pop(0)


def client(fake):
    return TestClient(create_app(fake))


def test_valid_first_output_is_returned_with_one_attempt():
    fake = FakeExtractor(json.dumps(GOOD))
    r = client(fake).post("/extract", json={"text": AD})
    assert r.status_code == 200
    assert r.json() == {"extraction": GOOD, "attempts": 1}
    assert fake.calls == [False]


def test_chatty_output_with_json_inside_is_accepted():
    fake = FakeExtractor("Sure! " + json.dumps(GOOD) + " Done.")
    assert client(fake).post("/extract", json={"text": AD}).json()["attempts"] == 1


def test_invalid_first_output_is_retried_once_then_succeeds():
    fake = FakeExtractor("not json at all", json.dumps(GOOD))
    r = client(fake).post("/extract", json={"text": AD})
    assert r.status_code == 200 and r.json()["attempts"] == 2
    assert fake.calls == [False, True]  # the second call is flagged as the retry


def test_two_bad_outputs_give_422_with_the_raw_text_and_no_third_try():
    fake = FakeExtractor("garbage one", "garbage two")
    r = client(fake).post("/extract", json={"text": AD})
    assert r.status_code == 422
    assert r.json()["raw_output"] == "garbage two"
    assert "reason" in r.json()
    assert len(fake.calls) == 2


@pytest.mark.parametrize("bad", [
    {**GOOD, "work_model": "in-person"},      # not in the vocabulary
    {**GOOD, "required_skills": "Python"},    # string where a list belongs
    {k: v for k, v in GOOD.items() if k != "salary"},  # missing key
    {**GOOD, "title": None},                  # wrong type
])
def test_schema_violations_count_as_invalid_output(bad):
    with pytest.raises(ExtractionFailed):
        extract(FakeExtractor(json.dumps(bad), json.dumps(bad)), AD)


def test_request_validation_rejects_empty_and_missing_text():
    c = client(FakeExtractor())
    assert c.post("/extract", json={"text": ""}).status_code == 422
    assert c.post("/extract", json={}).status_code == 422


def test_health_reports_adapter_and_loaded_state():
    r = client(FakeExtractor()).get("/health")
    assert r.json() == {"status": "ok", "model_loaded": True, "adapter": "fake-adapter"}


def test_health_works_before_the_model_is_loaded_and_extract_says_503_without_adapter(monkeypatch):
    monkeypatch.delenv("JDX_ADAPTER_PATH", raising=False)
    c = TestClient(create_app(None))
    assert c.get("/health").json() == {"status": "ok", "model_loaded": False, "adapter": None}
    assert c.post("/extract", json={"text": AD}).status_code == 503
