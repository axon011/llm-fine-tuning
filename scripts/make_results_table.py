"""Print the README results tables (markdown) from eval/results.json, so no number is typed by hand."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
SYSTEMS = [("base_zero", "Base, zero-shot"), ("base_few", "Base, 3-shot"), ("finetuned", "Fine-tuned")]
FIELDS = ["title", "company", "location", "work_model", "seniority", "salary", "language",
          "required_skills", "nice_to_have"]


def cell(c):
    return f"{c['mean']:.2f} ({c['ci95'][0]:.2f}-{c['ci95'][1]:.2f})"


def main():
    n = R["n_test"]
    print(f"| Strict score (n = {n}) | " + " | ".join(name for _, name in SYSTEMS) + " |")
    print("|---|" + "---:|" * len(SYSTEMS))
    for f in FIELDS:
        label = f + (" (F1)" if f in ("required_skills", "nice_to_have") else "")
        print(f"| {label} | " + " | ".join(cell(R["systems"][s]["strict"][f]) for s, _ in SYSTEMS) + " |")
    means = ["**" + cell(R["systems"][s]["strict"]["mean_of_fields"]) + "**" for s, _ in SYSTEMS]
    print("| **mean of the 9 fields** | " + " | ".join(means) + " |")
    print()
    print(f"| Output validity (n = {n}) | " + " | ".join(name for _, name in SYSTEMS) + " |")
    print("|---|" + "---:|" * len(SYSTEMS))
    for key, label in [("strict_json", "whole output is one JSON object"),
                       ("lenient_json", "a JSON object can be cut out of it"),
                       ("schema_valid", "all 9 keys present with the right types")]:
        cells = []
        for s, _ in SYSTEMS:
            c = R["systems"][s]["validity"][key]
            cells.append(f"{c['mean'] * n:.0f}/{n}")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()
    g = {s: R["systems"][s]["generation"] for s, _ in SYSTEMS}
    print("| Generation | " + " | ".join(name for _, name in SYSTEMS) + " |")
    print("|---|" + "---:|" * len(SYSTEMS))
    toks = [f"{g[s]['mean_prompt_tokens']:.0f}" for s, _ in SYSTEMS]
    print("| mean prompt tokens | " + " | ".join(toks) + " |")
    print("| mean seconds per ad (RTX 3050 4 GB) | "
          + " | ".join(f"{g[s]['mean_seconds_per_ad']:.1f}" for s, _ in SYSTEMS) + " |")
    print("| ads that hit the 640-token limit | "
          + " | ".join(str(g[s]["ads_hitting_max_new_tokens"]) for s, _ in SYSTEMS) + " |")
    print()
    print("Paired difference in mean-of-fields (strict), 95% bootstrap interval:")
    for k, v in R["paired_diff_strict"].items():
        d = v["mean_of_fields"]
        print(f"- {k}: {d['mean_diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})")
    print()
    print("Fine-tuned, strict mean-of-fields by source of the ad:")
    for src, v in R["systems"]["finetuned"]["by_source"].items():
        print(f"- {src} (n={v['n']}): {cell(v['strict_mean_of_fields'])}")
    print()
    print("Lenient (one string may contain the other), fine-tuned vs base 3-shot, mean of fields: "
          + cell(R["systems"]["finetuned"]["lenient"]["mean_of_fields"]) + " vs "
          + cell(R["systems"]["base_few"]["lenient"]["mean_of_fields"]))


if __name__ == "__main__":
    main()
