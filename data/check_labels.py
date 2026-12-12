"""Mechanical consistency check of every label against its ad text.

This does not replace reading the ad. It catches the cheap errors: a title, company, skill or
salary figure in the label that does not appear in the ad text, and a seniority value that
disagrees with the written rule in data/LABELLING.md. Every flag was looked at by hand; the
ones that stay are paraphrases ("LLMs" for "Large Language Models") recorded in
data/label_review_notes.json, keyed by ad name.

Usage:  python data/check_labels.py            # prints flags, exit code 1 if any unexplained
"""

import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).parent
REQUIRED = ("title", "company", "location", "work_model", "seniority", "required_skills",
            "nice_to_have", "salary", "language")
WORK_MODELS = {"remote", "hybrid", "on-site", "flexible", ""}
SENIORITIES = {"entry-level", "mid-level", "senior", ""}

SENIOR_TITLE = re.compile(r"\b(senior|sr\.?|staff|principal|lead)\b")
ENTRY_WORDS = re.compile(r"intern|graduate|new grad|junior|entry|early career")
YEARS = re.compile(r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?(?:years|yrs|yoe)")
K_SUFFIX = re.compile(r"(\d)k\b", re.IGNORECASE)


def norm(s: str) -> str:
    """Lowercase, drop dots, other punctuation -> space, strip plural s: 'Node.js' == 'NodeJS'."""
    s = re.sub(r"[^a-z0-9+# ]+", " ", s.lower().replace(".", ""))
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in s.split())


def in_text(needle: str, haystack_norm: str) -> bool:
    n = norm(needle)
    if not n:
        return False
    # second chance without spaces so 'NoSQL' matches 'No-SQL'
    return n in haystack_norm or n.replace(" ", "") in haystack_norm.replace(" ", "")


def seniority_by_rule(title: str, text: str) -> str:
    """The rule from data/LABELLING.md; '' when the ad gives no signal.

    Title words win (Senior/Staff/Principal/Lead -> senior; 'Member of Technical Staff' is not a
    level). Then entry-level words in the title or the first six lines. Then the smallest
    'N+ years' figure: <=1 entry-level, 2-5 mid-level, >=6 senior.
    """
    t = title.lower().replace("technical staff", "")
    if SENIOR_TITLE.search(t):
        return "senior"
    header = " ".join(text.lower().splitlines()[:6])
    if ENTRY_WORDS.search(t + " " + header):
        return "entry-level"
    years = [int(y) for y in YEARS.findall(text.lower())]
    if not years:
        return ""
    y = min(years)
    return "entry-level" if y <= 1 else "mid-level" if y <= 5 else "senior"


def money_numbers(s: str) -> list[str]:
    return re.findall(r"\d[\d,]*", s)


def check_example(text: str, label: dict) -> list[str]:
    """Return a list of human-readable flags (empty list = nothing suspicious)."""
    flags = []
    missing = [k for k in REQUIRED if k not in label]
    if missing:
        return [f"missing keys {missing}"]
    if label["work_model"] not in WORK_MODELS:
        flags.append(f"work_model {label['work_model']!r} not in vocabulary")
    if label["seniority"] not in SENIORITIES:
        flags.append(f"seniority {label['seniority']!r} not in vocabulary")
    hay = norm(text)
    for field in ("title", "company", "location"):
        if label[field] and not in_text(label[field], hay):
            flags.append(f"{field} {label[field]!r} not in text")
    for field in ("required_skills", "nice_to_have"):
        for item in label[field]:
            if not in_text(item, hay):
                flags.append(f"{field}: {item!r} not in text")
    if label["salary"]:
        flat = K_SUFFIX.sub(r"\g<1>000", text.replace(",", "").replace(" ", ""))
        for num in money_numbers(label["salary"]):
            if num.replace(",", "") not in flat:
                flags.append(f"salary figure {num!r} not in text")
    rule = seniority_by_rule(label["title"], text)
    if rule and rule != label["seniority"]:
        flags.append(f"seniority {label['seniority']!r} but rule says {rule!r}")
    return flags


# A line like "Language: English" or "Seniority: Senior" at the start of a line (optionally after a
# bullet) and has a value is a metadata field that hands over a label. Section headings such as
# "Nice to have:" are normal ad text and are not flagged. Ads from job boards do not have such lines;
# the removed condensed ads had a "Language:" line.
LEAK_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(languages?|seniority|work[ _-]?model|work[ _-]?mode)\s*:\s*\S", re.IGNORECASE)


def leak_lines(text: str) -> list[str]:
    """Lines that start with "Language:", "Seniority:" or "Work model:" followed by a value."""
    return [ln.strip() for ln in text.splitlines() if LEAK_LINE.match(ln)]


def main() -> int:
    notes_path = DATA / "label_review_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    bad = 0
    for txt in sorted((DATA / "raw").glob("*.txt")):
        label = json.loads(txt.with_suffix(".json").read_text(encoding="utf-8"))
        for ln in leak_lines(txt.read_text(encoding="utf-8")):
            bad += 1
            print(f"{txt.stem}: line gives away a label: {ln!r}")
        for flag in check_example(txt.read_text(encoding="utf-8"), label):
            if flag in notes.get(txt.stem, []):
                continue
            bad += 1
            print(f"{txt.stem}: {flag}")
    print(f"{bad} unexplained flag(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
