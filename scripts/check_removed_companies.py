"""Fail if any company name from a list kept OUTSIDE the repo appears in the tracked files.

    python scripts/check_removed_companies.py --names-file /path/to/names.txt

The names file has one name per line (case-insensitive, whole-word match). It is not committed on
purpose: the point of the check is that these names are gone from the current tree. Scans every
file `git ls-files` lists, so ads, labels, predictions, docs and code are all covered. Git history
is not scanned.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_names(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def find_hits(names: list[str], files: list[Path], root: Path | None = None) -> list[tuple[str, str, int]]:
    """(name, relative file, line number) for every whole-word, case-insensitive match."""
    root = root or ROOT
    pats = [(n, re.compile(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", re.IGNORECASE))
            for n in names]
    hits = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary file (the loss-curve png)
        for i, line in enumerate(text.splitlines(), 1):
            for name, pat in pats:
                if pat.search(line):
                    hits.append((name, str(f.relative_to(root)), i))
    return hits


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode("utf-8").split("\0") if p and (ROOT / p).is_file()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names-file", required=True, type=Path)
    args = ap.parse_args(argv)
    hits = find_hits(load_names(args.names_file), tracked_files())
    for _name, f, line in hits:
        print(f"{f}:{line}: matches a removed company name")
    print(f"{len(hits)} hit(s) in tracked files")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
