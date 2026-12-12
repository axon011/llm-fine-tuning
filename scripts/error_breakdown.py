"""Count the fine-tuned model's main mistake types on the test set -> eval/error_breakdown.json.

Reads only data/processed/test.jsonl and eval/predictions_finetuned.jsonl, so every number the README
quotes about "what it still gets wrong" can be regenerated with `python scripts/error_breakdown.py`.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jdx.parsing import parse_lenient  # noqa: E402
from jdx.scoring import normalize  # noqa: E402


def breakdown(test: list[dict], preds: dict[str, str]) -> dict:
    wm = Counter()
    sen = Counter()
    loc = Counter()
    for row in test:
        gold = json.loads(row["output"])
        pred = parse_lenient(preds[row["id"]]) or {}
        # work_model: how the model fails when the gold says something
        if gold["work_model"]:
            wm["gold_non_empty"] += 1
            if normalize(pred.get("work_model", "")) == normalize(gold["work_model"]):
                wm["right"] += 1
            elif not pred.get("work_model"):
                wm["said_empty"] += 1
            else:
                wm["said_other_value"] += 1
        else:
            wm["gold_empty"] += 1
            wm["gold_empty_pred_non_empty"] += bool(pred.get("work_model"))
        # seniority: confusion between gold and predicted level
        sen[f"gold={gold['seniority'] or 'none'} pred={pred.get('seniority') or 'none'}"] += 1
        # location: wrong, and what the wrong text looks like
        if normalize(pred.get("location", "")) != normalize(gold["location"]):
            loc["wrong"] += 1
            if re.search(r"(?i)\b(hybrid|remote|on-?site)\b", pred.get("location", "")):
                loc["work_model_word_inside_location"] += 1
            if normalize(pred.get("location", "")) == normalize(gold["company"]):
                loc["company_name_copied_into_location"] += 1
    return {
        "n": len(test),
        "work_model": dict(wm),
        "seniority_confusion": dict(sorted(sen.items())),
        "location": dict(loc),
    }


def main():
    test_text = (ROOT / "data/processed/test.jsonl").read_text(encoding="utf-8")
    test = [json.loads(line) for line in test_text.splitlines()]
    preds = {}
    for line in (ROOT / "eval/predictions_finetuned.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        preds[r["id"]] = r["raw"]
    out = breakdown(test, preds)
    path = ROOT / "eval/error_breakdown.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
