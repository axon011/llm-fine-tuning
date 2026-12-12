---
base_model: Qwen/Qwen2-0.5B-Instruct
library_name: peft
license: apache-2.0
language: en
tags: [lora, qlora, information-extraction, json]
---

# <hf-username>/jd-extractor-qwen2-0.5b-lora

A LoRA adapter for Qwen2-0.5B-Instruct that reads one job ad and returns a JSON object with nine fields:
`title`, `company`, `location`, `work_model`, `seniority`, `required_skills`, `nice_to_have`, `salary`,
`language`. It is a small portfolio experiment, not a production model.

Code, data, evaluation and the failure analysis: https://github.com/axon011/llm-fine-tuning

**Read this first.** Every ad starts with its title, company and location, so a rule with no model that
copies those three lines (and says the language is English) scores 0.63 on the nine fields. This
adapter scores 0.74. The gain over the rule is 0.11; compare against the rule, not only
against the untrained base model.

## How to use

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct", torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base, "<hf-username>/jd-extractor-qwen2-0.5b-lora").eval()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
```

Use the system prompt and chat template from `jdx/prompts.py` in the GitHub repo (`build_messages`) and
decode greedily. A different prompt will score worse than the numbers below. The prompt's example salary was
changed to a value that appears nowhere in the data, and this adapter was trained with that version.

## Training data

74 job ads in chat format, fetched on 2026-12-12 from public Greenhouse and Ashby job
boards (engineering, data and AI roles, English, 1,500 to 4,500 characters). The labels were drafted and
checked by a language model, not by a person (`data/LABELLING.md` in the repo). The training and test
splits share no company.

## Training settings

- Base model Qwen/Qwen2-0.5B-Instruct, loaded in 4-bit NF4 with double quantization, fp32 compute
- LoRA r=16, alpha=32, dropout 0.05 on q_proj, k_proj, v_proj, o_proj;
  2,162,688 trainable parameters (0.44%)
- 5 epochs, batch 1 with gradient accumulation 8, 50 optimizer steps,
  learning rate 0.0002 cosine, seed 1212, loss on the assistant JSON only
- 13.5 minutes on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), peak 2.99 GiB
- torch 2.6.0+cu124, transformers 5.3.0, peft 0.19.1, trl 1.2.0

## Results

51 held-out ads from companies not in the training set, greedy decoding. Scoring is strict
(exact match after lower-casing; set F1 for lists; non-JSON output scores 0). Brackets are 95% bootstrap
intervals over test ads. Mean over the nine fields for this adapter: 0.74
(0.70 to 0.77).

| Strict score (n = 51) | Header rule (no model) | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|---:|
| title | 1.00 (1.00-1.00) | 0.18 (0.08-0.29) | 0.24 (0.12-0.35) | 1.00 (1.00-1.00) |
| company | 1.00 (1.00-1.00) | 0.94 (0.86-1.00) | 0.24 (0.12-0.35) | 0.96 (0.90-1.00) |
| location | 0.88 (0.78-0.96) | 0.65 (0.51-0.78) | 0.22 (0.10-0.33) | 0.84 (0.75-0.94) |
| work_model | 0.59 (0.45-0.73) | 0.31 (0.20-0.45) | 0.14 (0.06-0.24) | 0.59 (0.45-0.73) |
| seniority | 0.10 (0.02-0.20) | 0.12 (0.04-0.22) | 0.08 (0.02-0.16) | 0.55 (0.41-0.69) |
| salary | 0.71 (0.59-0.82) | 0.02 (0.00-0.06) | 0.20 (0.10-0.31) | 0.92 (0.84-0.98) |
| language | 0.90 (0.82-0.98) | 0.00 (0.00-0.00) | 0.12 (0.04-0.22) | 0.90 (0.82-0.98) |
| required_skills (F1) | 0.08 (0.02-0.16) | 0.21 (0.14-0.28) | 0.04 (0.01-0.08) | 0.46 (0.37-0.55) |
| nice_to_have (F1) | 0.41 (0.27-0.55) | 0.09 (0.02-0.17) | 0.02 (0.00-0.06) | 0.40 (0.27-0.54) |
| **mean of the 9 fields** | **0.63 (0.60-0.66)** | **0.28 (0.25-0.31)** | **0.14 (0.07-0.22)** | **0.74 (0.70-0.77)** |
| **mean of the 6 fields not in the header** | **0.46 (0.42-0.51)** | **0.12 (0.09-0.16)** | **0.10 (0.05-0.16)** | **0.64 (0.59-0.68)** |

| Output validity (n = 51) | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| whole output is one JSON object | 50/51 | 12/51 | 51/51 |
| a JSON object can be cut out of it | 50/51 | 12/51 | 51/51 |
| all 9 keys present with the right types | 6/51 | 9/51 | 51/51 |

| Generation | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| mean prompt tokens | 973 | 2706 | 973 |
| mean seconds per ad (RTX 3050 4 GB) | 12.6 | 104.0 | 12.1 |
| ads that hit the 1280-token limit | 1 | 39 | 0 |

Paired difference (strict, 95% bootstrap interval), all 9 fields | 6 non-header fields:
- finetuned_minus_header_rule: +0.106 (+0.071 to +0.139) | +0.173 (+0.126 to +0.217)
- finetuned_minus_base_few: +0.594 (+0.507 to +0.677) | +0.538 (+0.463 to +0.611)
- finetuned_minus_base_zero: +0.457 (+0.403 to +0.509) | +0.512 (+0.446 to +0.576)
- base_few_minus_base_zero: -0.137 (-0.219 to -0.052) | -0.026 (-0.093 to +0.043)

Fine-tuned, strict mean-of-fields by source of the ad:
- ashby (n=13): 0.72 (0.65-0.79)
- greenhouse (n=38): 0.74 (0.70-0.79)

Lenient (one string may contain the other), mean of 9 fields: Header rule (no model) 0.65 (0.62-0.68), Base, zero-shot 0.38 (0.34-0.41), Base, 3-shot 0.15 (0.08-0.23), Fine-tuned 0.76 (0.73-0.80)

## Limits

- 74 training ads and 51 test ads from a few dozen companies; one training run, one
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
