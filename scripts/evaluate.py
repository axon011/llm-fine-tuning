"""Evaluate three systems on data/processed/test.jsonl with the same prompt, decoding and scorer.

  base_zero   Qwen2-0.5B-Instruct, chat template, zero-shot
  base_few    the same model with 3 worked examples from the TRAINING split in the prompt
  finetuned   the same model plus the QLoRA adapter, zero-shot

Two stages, so only one model sits on the 4 GB GPU at a time:

  python scripts/evaluate.py generate --system base_zero
  python scripts/evaluate.py generate --system base_few
  python scripts/evaluate.py generate --system finetuned --adapter output/jd-extractor-qwen-0.5b-v3
  python scripts/evaluate.py report

`generate` writes eval/predictions_<system>.jsonl (raw model text for every test ad; it resumes if
interrupted). `report` reads those files, scores them and writes eval/results.json. Nothing in the
report is typed by hand.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from jdx.parsing import is_schema_valid, parse_lenient, parse_strict  # noqa: E402
from jdx.prompts import build_messages, pick_few_shot  # noqa: E402
from jdx.schema import FIELDS  # noqa: E402
from jdx.scoring import bootstrap_ci, paired_bootstrap_diff, score_example  # noqa: E402

SYSTEMS = ["base_zero", "base_few", "finetuned"]  # the three that need a model
REPORT_SYSTEMS = ["header_rule", *SYSTEMS]  # header_rule needs no model: see header_rule()
HEADER_FIELDS = ["title", "company", "location"]
NON_HEADER_FIELDS = [f for f in FIELDS if f not in HEADER_FIELDS]
MAX_NEW_TOKENS = 1280
BASE = "Qwen/Qwen2-0.5B-Instruct"
SEED = 1212
EVAL_DIR = ROOT / "eval"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def few_shots(train: list[dict], k: int = 3) -> list[tuple[str, dict]]:
    """The (ad text, label dict) pairs build_messages expects, from the training split only."""
    return [(r["input"], json.loads(r["output"])) for r in pick_few_shot(train, k=k)]


def header_rule(ad_text: str) -> dict:
    """A baseline with no model. Every ad starts with title, company and location on its first three
    lines (they come from the job-board API), so copy them, say "English", and leave the rest empty."""
    lines = ad_text.split("\n")
    line = lambda i: lines[i].strip() if len(lines) > i else ""  # noqa: E731
    return {"title": line(0), "company": line(1), "location": line(2), "work_model": "",
            "seniority": "", "required_skills": [], "nice_to_have": [], "salary": "",
            "language": "English"}


def header_rule_preds(test: list[dict]) -> dict:
    return {r["id"]: {"id": r["id"], "raw": json.dumps(header_rule(r["input"])), "prompt_tokens": 0,
                      "new_tokens": 0, "hit_max_new_tokens": False, "seconds": 0.0} for r in test}


def pred_path(system: str) -> Path:
    return EVAL_DIR / f"predictions_{system}.jsonl"


# --------------------------------------------------------------------------- generate


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    set_seed(SEED)
    train = read_jsonl(ROOT / args.train_file)
    test = read_jsonl(ROOT / args.test_file)
    shots = few_shots(train) if args.system == "base_few" else ()

    tok = AutoTokenizer.from_pretrained(BASE)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0})
    if args.system == "finetuned":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
    model.eval()

    out_path = pred_path(args.system)
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    t0 = time.time()
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(test):
            if row["id"] in done:
                continue
            messages = build_messages(row["input"], shots)
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to(model.device)
            n_prompt = enc["input_ids"].shape[1]
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,  # greedy: same input, same output
                    pad_token_id=tok.pad_token_id,
                )
            gen = out[0, n_prompt:]
            raw = tok.decode(gen, skip_special_tokens=True)
            rec = {
                "id": row["id"],
                "system": args.system,
                "raw": raw,
                "prompt_tokens": int(n_prompt),
                "new_tokens": int(gen.shape[0]),
                "hit_max_new_tokens": bool(gen.shape[0] >= args.max_new_tokens),
                "seconds": round(time.time() - t1, 2),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{args.system}] {i + 1}/{len(test)} {rec['seconds']}s "
                  f"prompt={n_prompt} new={rec['new_tokens']}", flush=True)
    print(f"{args.system}: done in {time.time() - t0:.0f}s -> {out_path}")


# --------------------------------------------------------------------------- report


def mean_ci(values, seed=0):
    m, lo, hi = bootstrap_ci(values, seed=seed)
    return {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def score_system(system: str, test: list[dict]) -> dict:
    if system == "header_rule":
        preds = header_rule_preds(test)
    else:
        preds = {r["id"]: r for r in read_jsonl(pred_path(system))}
    missing = [r["id"] for r in test if r["id"] not in preds]
    if missing:
        raise SystemExit(f"{system}: {len(missing)} test ads have no prediction (first: {missing[0]})")

    per_ex = []  # one dict per test ad, in test order
    for row in test:
        raw = preds[row["id"]]["raw"]
        gold = json.loads(row["output"])
        strict_obj = parse_strict(raw)
        lenient_obj = parse_lenient(raw)
        sc = score_example(lenient_obj, gold)
        per_ex.append({
            "id": row["id"], "source": row["source"],
            "strict_json": strict_obj is not None,
            "lenient_json": lenient_obj is not None,
            "schema_valid": is_schema_valid(lenient_obj),
            "strict": sc["strict"], "lenient": sc["lenient"],
        })
    return {"per_example": per_ex, "preds": preds}


def summarize(scored: dict) -> dict:
    ex = scored["per_example"]
    summary = {
        "n": len(ex),
        "validity": {
            k: mean_ci([float(e[k]) for e in ex])
            for k in ("strict_json", "lenient_json", "schema_valid")
        },
        "strict": {f: mean_ci([e["strict"][f] for e in ex]) for f in FIELDS},
        "lenient": {f: mean_ci([e["lenient"][f] for e in ex]) for f in FIELDS},
    }
    for kind in ("strict", "lenient"):
        per_ex_mean = [float(np.mean([e[kind][f] for f in FIELDS])) for e in ex]
        summary[kind]["mean_of_fields"] = mean_ci(per_ex_mean)
        # the fields that are not in the three header lines: the model has to read the body for these
        non_header = [float(np.mean([e[kind][f] for f in NON_HEADER_FIELDS])) for e in ex]
        summary[kind]["mean_of_non_header_fields"] = mean_ci(non_header)
    summary["by_source"] = {}
    for src in sorted({e["source"] for e in ex}):
        sub = [e for e in ex if e["source"] == src]
        summary["by_source"][src] = {
            "n": len(sub),
            "strict_mean_of_fields": mean_ci(
                [float(np.mean([e["strict"][f] for f in FIELDS])) for e in sub]),
        }
    p = scored["preds"].values()
    summary["generation"] = {
        "mean_seconds_per_ad": round(float(np.mean([r["seconds"] for r in p])), 2),
        "ads_hitting_max_new_tokens": int(sum(r["hit_max_new_tokens"] for r in p)),
        "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in p])), 1),
    }
    return summary


def paired(a: dict, b: dict) -> dict:
    ea, eb = a["per_example"], b["per_example"]
    out = {}
    for f in FIELDS:
        m, lo, hi = paired_bootstrap_diff([e["strict"][f] for e in ea], [e["strict"][f] for e in eb])
        out[f] = {"mean_diff": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    ma = [float(np.mean([e["strict"][f] for f in FIELDS])) for e in ea]
    mb = [float(np.mean([e["strict"][f] for f in FIELDS])) for e in eb]
    m, lo, hi = paired_bootstrap_diff(ma, mb)
    out["mean_of_fields"] = {"mean_diff": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    na = [float(np.mean([e["strict"][f] for f in NON_HEADER_FIELDS])) for e in ea]
    nb = [float(np.mean([e["strict"][f] for f in NON_HEADER_FIELDS])) for e in eb]
    m, lo, hi = paired_bootstrap_diff(na, nb)
    out["mean_of_non_header_fields"] = {"mean_diff": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def report(args):
    test = read_jsonl(ROOT / args.test_file)
    scored = {s: score_system(s, test) for s in REPORT_SYSTEMS}
    results = {
        "test_file": args.test_file,
        "n_test": len(test),
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "seed": SEED},
        "bootstrap": {"resamples": 10000, "interval": "percentile 95%", "unit": "test ad"},
        "header_rule_note": ("no model: copy the first three lines of the ad as title, company and location, "
                             "say language English, leave everything else empty"),
        "non_header_fields": NON_HEADER_FIELDS,
        "scoring_note": ("strict = normalized exact match for text fields, set F1 for lists; "
                         "output that is not a JSON object scores 0 on every field. "
                         "Predictions are parsed leniently (first '{' to last '}'); strict_json "
                         "counts only outputs that were a clean JSON object."),
        "systems": {s: summarize(scored[s]) for s in REPORT_SYSTEMS},
        "paired_diff_strict": {
            "finetuned_minus_header_rule": paired(scored["finetuned"], scored["header_rule"]),
            "finetuned_minus_base_few": paired(scored["finetuned"], scored["base_few"]),
            "finetuned_minus_base_zero": paired(scored["finetuned"], scored["base_zero"]),
            "base_few_minus_base_zero": paired(scored["base_few"], scored["base_zero"]),
        },
    }
    out = EVAL_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    print(f"{'field':<16}" + "".join(f"{s:>26}" for s in REPORT_SYSTEMS))
    for f in [*FIELDS, "mean_of_fields", "mean_of_non_header_fields"]:
        cells = []
        for s in REPORT_SYSTEMS:
            c = results["systems"][s]["strict"][f]
            cells.append(f"{c['mean']:.2f} [{c['ci95'][0]:.2f},{c['ci95'][1]:.2f}]")
        print(f"{f:<16}" + "".join(f"{c:>26}" for c in cells))
    for s in REPORT_SYSTEMS:
        v = results["systems"][s]["validity"]
        print(s, {k: v[k]["mean"] for k in v})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--system", choices=SYSTEMS, required=True)
    g.add_argument("--adapter", default="output/jd-extractor-qwen-0.5b-v3")
    g.add_argument("--train_file", default="data/processed/train.jsonl")
    g.add_argument("--test_file", default="data/processed/test.jsonl")
    g.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    r = sub.add_parser("report")
    r.add_argument("--test_file", default="data/processed/test.jsonl")
    r.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    args = ap.parse_args()
    generate(args) if args.cmd == "generate" else report(args)


if __name__ == "__main__":
    main()
