"""Upload the LoRA adapter and a model card to the Hugging Face Hub.

    # see exactly what would be uploaded; needs no token and touches no network
    python scripts/publish_adapter.py --repo-id <hf-username>/jd-extractor-qwen2-0.5b-lora --dry-run

    # the real upload; the token is read from the environment, never from a file or argument
    HF_TOKEN=hf_xxx python scripts/publish_adapter.py --repo-id <hf-username>/jd-extractor-qwen2-0.5b-lora

The model card is built from eval/results.json and eval/train_log.json, so it cannot disagree with them.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
CARD_PATH = ROOT / "docs" / "MODEL_CARD.md"


def results_tables() -> str:
    """The markdown tables printed by scripts/make_results_table.py, captured as text."""
    spec = importlib.util.spec_from_file_location("make_results_table", ROOT / "scripts" / "make_results_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    return buf.getvalue().strip()


def build_model_card(repo_id: str, results: dict, log: dict) -> str:
    a = log["args"]
    hw = log["hardware"]
    mean = results["systems"]["finetuned"]["strict"]["mean_of_fields"]
    hr = results["systems"]["header_rule"]["strict"]["mean_of_fields"]
    return f"""---
base_model: Qwen/Qwen2-0.5B-Instruct
library_name: peft
license: apache-2.0
language: en
tags: [lora, qlora, information-extraction, json]
---

# {repo_id}

A LoRA adapter for Qwen2-0.5B-Instruct that reads one job ad and returns a JSON object with nine fields:
`title`, `company`, `location`, `work_model`, `seniority`, `required_skills`, `nice_to_have`, `salary`,
`language`. It is a small portfolio experiment, not a production model.

Code, data, evaluation and the failure analysis: https://github.com/axon011/llm-fine-tuning

**Read this first.** Every ad starts with its title, company and location, so a rule with no model that
copies those three lines (and says the language is English) scores {hr["mean"]:.2f} on the nine fields. This
adapter scores {mean["mean"]:.2f}. The gain over the rule is {mean["mean"] - hr["mean"]:.2f}; compare against the rule, not only
against the untrained base model.

## How to use

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct", torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base, "{repo_id}").eval()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
```

Use the system prompt and chat template from `jdx/prompts.py` in the GitHub repo (`build_messages`) and
decode greedily. A different prompt will score worse than the numbers below. The prompt's example salary was
changed to a value that appears nowhere in the data, and this adapter was trained with that version.

## Training data

{log["n_train_examples"]} job ads in chat format, fetched on 2026-12-12 from public Greenhouse and Ashby job
boards (engineering, data and AI roles, English, 1,500 to 4,500 characters). The labels were drafted and
checked by a language model, not by a person (`data/LABELLING.md` in the repo). The training and test
splits share no company.

## Training settings

- Base model Qwen/Qwen2-0.5B-Instruct, loaded in 4-bit NF4 with double quantization, fp32 compute
- LoRA r={a["lora_r"]}, alpha={a["lora_alpha"]}, dropout 0.05 on q_proj, k_proj, v_proj, o_proj;
  {log["trainable_params"]:,} trainable parameters ({log["trainable_percent"]:.2f}%)
- {a["epochs"]} epochs, batch 1 with gradient accumulation {a["grad_accum"]}, {log["optimizer_steps"]} optimizer steps,
  learning rate {a["lr"]} cosine, seed {a["seed"]}, loss on the assistant JSON only
- {log["wall_time_seconds"] / 60:.1f} minutes on {hw["gpu"]} ({hw["gpu_memory_gb"]:.0f} GB), peak {log["peak_gpu_memory_gib"]} GiB
- torch {hw["torch"]}, transformers {hw["transformers"]}, peft {hw["peft"]}, trl {hw["trl"]}

## Results

{results["n_test"]} held-out ads from companies not in the training set, greedy decoding. Scoring is strict
(exact match after lower-casing; set F1 for lists; non-JSON output scores 0). Brackets are 95% bootstrap
intervals over test ads. Mean over the nine fields for this adapter: {mean["mean"]:.2f}
({mean["ci95"][0]:.2f} to {mean["ci95"][1]:.2f}).

{results_tables()}

## Limits

- {log["n_train_examples"]} training ads and {results["n_test"]} test ads from a few dozen companies; one training run, one
  seed. The intervals cover only the choice of test ads.
- The 3-shot baseline repeats itself until it hits the token limit on most ads (see the generation table),
  so it is a weak baseline and the base-model comparison is the least informative one above.
- It leaves `work_model` empty on almost every ad that states one, and it often gets `seniority` wrong
  (counts in `eval/error_breakdown.json` in the repo).
- Nearly all test ads are in English and most have no salary, so the `language` and `salary` scores say
  little about other languages or about reading real pay ranges.
- Labels are model-made and probably contain mistakes. Ads are engineering and data roles taken from
  tech companies' public job boards. Do not use it for anything that matters without checking its output.
- Serving on CPU uses float32 base weights while training used 4-bit weights; this was not measured.
"""


def plan_upload(adapter: Path) -> list[tuple[str, int]]:
    missing = [f for f in ADAPTER_FILES if not (adapter / f).is_file()]
    if missing:
        raise SystemExit(f"adapter folder {adapter} is missing: {', '.join(missing)}")
    return [(f, (adapter / f).stat().st_size) for f in ADAPTER_FILES]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True, help="<hf-username>/<repo-name>")
    ap.add_argument("--adapter", default="output/jd-extractor-qwen-0.5b-v3")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and write the card; upload nothing")
    ap.add_argument("--private", action="store_true", help="create the Hub repo as private")
    args = ap.parse_args(argv)

    adapter = ROOT / args.adapter
    files = plan_upload(adapter)
    results = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
    log = json.loads((ROOT / "eval" / "train_log.json").read_text(encoding="utf-8"))
    card = build_model_card(args.repo_id, results, log)
    CARD_PATH.write_text(card, encoding="utf-8", newline="\n")
    print(f"model card written to {CARD_PATH} ({len(card)} characters)")

    print(f"would upload to https://huggingface.co/{args.repo_id}:")
    for name, size in files:
        print(f"  {name}  {size / 1e6:.2f} MB")
    print("  README.md  (the model card)")
    if args.dry_run:
        print("dry run: nothing uploaded.")
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set; export it in the environment and run again.", file=sys.stderr)
        return 2
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo_id, folder_path=str(adapter), allow_patterns=ADAPTER_FILES,
                      commit_message="Add LoRA adapter")
    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=args.repo_id,
                    commit_message="Add model card")
    print(f"uploaded: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
