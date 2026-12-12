"""Print the README results tables (markdown) from eval/results.json, so no number is typed by hand."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
MODELS = [("base_zero", "Base, zero-shot"), ("base_few", "Base, 3-shot"), ("finetuned", "Fine-tuned")]
ALL = [("header_rule", "Header rule (no model)"), *MODELS]
FIELDS = ["title", "company", "location", "work_model", "seniority", "salary", "language",
          "required_skills", "nice_to_have"]


def cell(c):
    return f"{c['mean']:.2f} ({c['ci95'][0]:.2f}-{c['ci95'][1]:.2f})"


def header(first, systems):
    print(f"| {first} | " + " | ".join(name for _, name in systems) + " |")
    print("|---|" + "---:|" * len(systems))


def main():
    n = R["n_test"]
    cap = R["decoding"]["max_new_tokens"]
    header(f"Strict score (n = {n})", ALL)
    for f in FIELDS:
        label = f + (" (F1)" if f in ("required_skills", "nice_to_have") else "")
        print(f"| {label} | " + " | ".join(cell(R["systems"][s]["strict"][f]) for s, _ in ALL) + " |")
    for key, label in [("mean_of_fields", "mean of the 9 fields"),
                       ("mean_of_non_header_fields", "mean of the 6 fields not in the header")]:
        cells = ["**" + cell(R["systems"][s]["strict"][key]) + "**" for s, _ in ALL]
        print(f"| **{label}** | " + " | ".join(cells) + " |")
    print()
    header(f"Output validity (n = {n})", MODELS)
    for key, label in [("strict_json", "whole output is one JSON object"),
                       ("lenient_json", "a JSON object can be cut out of it"),
                       ("schema_valid", "all 9 keys present with the right types")]:
        cells = [f"{R['systems'][s]['validity'][key]['mean'] * n:.0f}/{n}" for s, _ in MODELS]
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()
    g = {s: R["systems"][s]["generation"] for s, _ in MODELS}
    header("Generation", MODELS)
    toks = [f"{g[s]['mean_prompt_tokens']:.0f}" for s, _ in MODELS]
    print("| mean prompt tokens | " + " | ".join(toks) + " |")
    print("| mean seconds per ad (RTX 3050 4 GB) | "
          + " | ".join(f"{g[s]['mean_seconds_per_ad']:.1f}" for s, _ in MODELS) + " |")
    print(f"| ads that hit the {cap}-token limit | "
          + " | ".join(str(g[s]["ads_hitting_max_new_tokens"]) for s, _ in MODELS) + " |")
    print()
    print("Paired difference (strict, 95% bootstrap interval), all 9 fields | 6 non-header fields:")
    for k, v in R["paired_diff_strict"].items():
        a, b = v["mean_of_fields"], v["mean_of_non_header_fields"]
        print(f"- {k}: {a['mean_diff']:+.3f} ({a['ci95'][0]:+.3f} to {a['ci95'][1]:+.3f}) | "
              f"{b['mean_diff']:+.3f} ({b['ci95'][0]:+.3f} to {b['ci95'][1]:+.3f})")
    print()
    print("Fine-tuned, strict mean-of-fields by source of the ad:")
    for src, v in R["systems"]["finetuned"]["by_source"].items():
        print(f"- {src} (n={v['n']}): {cell(v['strict_mean_of_fields'])}")
    print()
    print("Lenient (one string may contain the other), mean of 9 fields: "
          + ", ".join(f"{name} {cell(R['systems'][s]['lenient']['mean_of_fields'])}" for s, name in ALL))


if __name__ == "__main__":
    main()
