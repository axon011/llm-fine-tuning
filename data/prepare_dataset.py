"""Build data/processed/{train,test}.jsonl and split.json from data/raw.

The split is by company with a fixed seed (jdx.data.split_by_company), so no company appears in
both files. Rerunning on the same data/raw gives byte-identical files; tests/test_split.py checks
that the committed files match.

Usage:  python data/prepare_dataset.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jdx.data import load_examples, split_by_company, write_split  # noqa: E402


def main():
    rows = load_examples()
    train, test = split_by_company(rows)
    write_split(train, test)
    n_old = sum(r["source"] == "original" for r in test)
    print(f"{len(rows)} ads -> train {len(train)}, test {len(test)} "
          f"({n_old} of the test ads are original, {len(test) - n_old} from job boards)")


if __name__ == "__main__":
    main()
