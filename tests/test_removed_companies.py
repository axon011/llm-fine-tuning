"""The removed-company check finds whole-word matches, ignores near-misses, and says where."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "check_removed", Path(__file__).resolve().parent.parent / "scripts" / "check_removed_companies.py")
chk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chk)


def test_finds_whole_word_case_insensitive_and_skips_substrings(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("fine line\nWe use ACME Corp tools\nacmeology is a different word\n", encoding="utf-8")
    hits = chk.find_hits(["acme"], [a], root=tmp_path)
    assert hits == [("acme", "a.txt", 2)]


def test_no_hits_returns_empty_and_main_exit_code(tmp_path, monkeypatch):
    names = tmp_path / "names.txt"
    names.write_text("zzz-not-a-real-company-zzz\n", encoding="utf-8")
    f = tmp_path / "x.txt"
    f.write_text("nothing here", encoding="utf-8")
    monkeypatch.setattr(chk, "tracked_files", lambda: [f])
    monkeypatch.setattr(chk, "ROOT", tmp_path)
    assert chk.main(["--names-file", str(names)]) == 0
    names.write_text("nothing\n", encoding="utf-8")
    assert chk.main(["--names-file", str(names)]) == 1
