"""Build the labelled set from data/raw and split it by company with a fixed seed."""

import json
import random
import re
from pathlib import Path

from jdx.prompts import completion_text
from jdx.schema import FIELDS

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SOURCES = ROOT / "data" / "sources.json"

SEED = 1212
MIN_TEST = 50


def company_group(name: str) -> str:
    """'Mistral AI' and 'mistral-ai' land in the same group; used to keep a company on one side."""
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def load_examples(raw_dir: Path = RAW, sources_path: Path = SOURCES) -> list[dict]:
    """One row per ad: id, company_group, source, input (ad text), label (dict)."""
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    rows = []
    for txt in sorted(raw_dir.glob("*.txt")):
        label = json.loads(txt.with_suffix(".json").read_text(encoding="utf-8"))
        assert list(label) == FIELDS or sorted(label) == sorted(FIELDS), txt.name
        src = sources.get(txt.stem)
        assert src, f"{txt.stem}: every ad needs an entry (board, company, url, fetch date) in sources.json"
        rows.append({
            "id": txt.stem,
            "company_group": company_group(src["company"]),
            "source": src["board"],
            "input": txt.read_text(encoding="utf-8").strip(),
            "label": label,
        })
    return rows


def split_by_company(rows: list[dict], seed: int = SEED, min_test: int = MIN_TEST):
    """Shuffle companies with a seeded RNG; fill the test set company by company until it has
    at least `min_test` ads. A company is never split across train and test.

    The test set therefore has between min_test and min_test + (largest company - 1) ads.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["company_group"], []).append(r)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    test, train = [], []
    for g in order:
        (test if len(test) < min_test else train).extend(groups[g])
    key = lambda r: r["id"]  # noqa: E731
    return sorted(train, key=key), sorted(test, key=key)


def to_jsonl_row(r: dict) -> dict:
    return {"id": r["id"], "company_group": r["company_group"], "source": r["source"],
            "input": r["input"], "output": completion_text(r["label"])}


def write_split(train: list[dict], test: list[dict], out_dir: Path = PROCESSED) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(to_jsonl_row(r), ensure_ascii=False) + "\n")
    manifest = {
        "seed": SEED, "min_test": MIN_TEST,
        "n_train": len(train), "n_test": len(test),
        "train_ids": [r["id"] for r in train], "test_ids": [r["id"] for r in test],
        "train_companies": sorted({r["company_group"] for r in train}),
        "test_companies": sorted({r["company_group"] for r in test}),
    }
    (out_dir / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
