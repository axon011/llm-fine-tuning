"""The prompt every system sees: same system message, Qwen's own chat template.

The base model, the few-shot baseline and the fine-tuned model all get exactly the same system
and user turns; only the fine-tuned weights (or the in-context examples) differ.
"""

import json

from jdx.schema import FIELDS

SYSTEM_PROMPT = """You extract structured data from a job advertisement. Reply with one JSON object and nothing else (no markdown, no explanation). Use exactly these keys:
title, company, location, work_model, seniority, required_skills, nice_to_have, salary, language

Rules:
- Use only what the advertisement says. If it does not say, use "" (or [] for the two lists).
- work_model is one of "remote", "hybrid", "on-site", "flexible" (a choice of modes) or "".
- seniority is one of "entry-level", "mid-level", "senior" or "".
- required_skills and nice_to_have are lists of short skill phrases; nice_to_have only holds items the advertisement marks as preferred, a bonus or a plus.
- salary looks like "152,000-190,000 USD", or "".
- language is the human language(s) the job requires, e.g. "English" or "German + English"."""


def completion_text(label: dict) -> str:
    """The assistant turn: compact JSON in the fixed key order."""
    return json.dumps({k: label[k] for k in FIELDS}, ensure_ascii=False)


def build_messages(jd_text: str, shots=()) -> list[dict]:
    """System + optional (jd_text, label) example turns + the ad to extract from."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_text, shot_label in shots:
        msgs.append({"role": "user", "content": shot_text.strip()})
        msgs.append({"role": "assistant", "content": completion_text(shot_label)})
    msgs.append({"role": "user", "content": jd_text.strip()})
    return msgs


def pick_few_shot(train_rows: list[dict], k: int = 3) -> list[dict]:
    """The k shortest training ads from k different companies (deterministic, no randomness).

    Only job-board ads are used when there are enough of them, because 78% of the test ads are
    job-board ads and the original 38 are condensed summaries with a different layout. Short ads
    keep the few-shot prompt small enough for a 4 GB GPU; distinct companies avoid showing the
    model the same template three times.
    """
    pool = [r for r in train_rows if r["source"] != "original"]
    if len({r["company_group"] for r in pool}) < k:
        pool = train_rows
    chosen, seen = [], set()
    for row in sorted(pool, key=lambda r: (len(r["input"]), r["id"])):
        if row["company_group"] in seen:
            continue
        seen.add(row["company_group"])
        chosen.append(row)
        if len(chosen) == k:
            break
    return chosen
