"""publish_adapter.py: card content and the no-token / dry-run behaviour. Never touches the network."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("publish_adapter", ROOT / "scripts" / "publish_adapter.py")
pub = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pub)


def fake_adapter(tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    for f in pub.ADAPTER_FILES:
        (d / f).write_bytes(b"x" * 10)
    return d


def test_card_numbers_come_from_the_result_files():
    results = json.loads((ROOT / "eval/results.json").read_text(encoding="utf-8"))
    log = json.loads((ROOT / "eval/train_log.json").read_text(encoding="utf-8"))
    card = pub.build_model_card("someone/repo", results, log)
    mean = results["systems"]["finetuned"]["strict"]["mean_of_fields"]["mean"]
    assert f"{mean:.2f}" in card
    assert f"{log['trainable_params']:,}" in card
    assert "someone/repo" in card and "Limits" in card


def test_dry_run_needs_no_token_and_uploads_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(pub, "CARD_PATH", tmp_path / "card.md")
    adapter = fake_adapter(tmp_path)
    rc = pub.main(["--repo-id", "a/b", "--adapter", str(adapter), "--dry-run"])
    assert rc == 0
    assert "dry run: nothing uploaded" in capsys.readouterr().out
    assert (tmp_path / "card.md").exists()


def test_real_run_without_token_stops_before_any_upload(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(pub, "CARD_PATH", tmp_path / "card.md")
    adapter = fake_adapter(tmp_path)
    assert pub.main(["--repo-id", "a/b", "--adapter", str(adapter)]) == 2
    assert "HF_TOKEN is not set" in capsys.readouterr().err


def test_missing_adapter_files_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        pub.plan_upload(tmp_path)


def test_card_leads_with_the_header_rule_number():
    results = json.loads((ROOT / "eval/results.json").read_text(encoding="utf-8"))
    log = json.loads((ROOT / "eval/train_log.json").read_text(encoding="utf-8"))
    card = pub.build_model_card("someone/repo", results, log)
    hr = results["systems"]["header_rule"]["strict"]["mean_of_fields"]["mean"]
    assert card.index(f"scores {hr:.2f}") < card.index("## How to use")
