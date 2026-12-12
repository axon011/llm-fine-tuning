"""Write data/LABEL_REVIEW.md: 20 random test ads with their labels, for a person to spot-check.

Seeded, so the same 20 come out every time. Open the ad text file next to each label and mark
anything that is wrong or missing.

Usage:  python data/make_label_review.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jdx.data import PROCESSED, ROOT, SOURCES, load_examples, read_jsonl  # noqa: E402
from jdx.schema import FIELDS  # noqa: E402

N, SEED = 20, 7


def main():
    test_ids = [r["id"] for r in read_jsonl(PROCESSED / "test.jsonl")]
    picked = sorted(random.Random(SEED).sample(test_ids, N))
    rows = {r["id"]: r for r in load_examples()}
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    out = ["# Label spot-check: 20 random test ads", "",
           "Labels were written and checked by an AI model, not a person (see `LABELLING.md`). For each ad",
           "below, open the text file and compare. Look for: a skill in the ad that the label misses, a",
           "label item the ad does not support, a wrong work model, seniority, salary or language.", "",
           f"Sample: seed {SEED}, {N} of {len(test_ids)} test ads, listed alphabetically.", "",
           "Your verdict (tick one per ad, note what is wrong): `[ ] ok` / `[ ] fix`", ""]
    for i, name in enumerate(picked, 1):
        r = rows[name]
        src = sources.get(name)
        where = f"[{src['board']} ad]({src['url']}), fetched {src['fetched']}" if src else \
            "original condensed ad (no source URL)"
        out += [f"## {i}. {name}", "",
                f"Text: `data/raw/{name}.txt` · {where}", "", "| field | label |", "|---|---|"]
        for f in FIELDS:
            v = r["label"][f]
            v = ", ".join(v) if isinstance(v, list) else v
            out.append(f"| {f} | {v if v else '(empty)'} |")
        out += ["", "`[ ] ok`  `[ ] fix`: ", ""]
    (ROOT / "data" / "LABEL_REVIEW.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {N} entries")


if __name__ == "__main__":
    main()
