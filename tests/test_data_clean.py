"""Every committed ad has a source record, a valid label, and no line that hands over a label."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from check_labels import leak_lines  # noqa: E402

RAW = ROOT / "data" / "raw"
SOURCES = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))


def test_every_ad_has_a_label_and_a_source_and_nothing_else_is_in_raw():
    stems = {p.stem for p in RAW.glob("*.txt")}
    assert stems == set(SOURCES)
    assert {p.stem for p in RAW.glob("*.json")} == stems
    for rec in SOURCES.values():
        assert rec["url"].startswith("https://") and rec["fetched"]
        assert rec["board"] in {"greenhouse", "ashby"}


def test_no_ad_has_a_line_that_gives_away_a_label():
    leaks = {p.stem: leak_lines(p.read_text(encoding="utf-8")) for p in RAW.glob("*.txt")}
    assert {k: v for k, v in leaks.items() if v} == {}
