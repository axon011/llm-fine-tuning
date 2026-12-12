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
decode greedily. A different prompt will score worse than the numbers below.

## Training data

82 job ads in chat format: 27 shortened ads from the German AI job market and 55
ads fetched on 2026-12-12 from public Greenhouse and Ashby job boards. The labels were drafted and
checked by a language model, not by a person (`data/LABELLING.md` in the repo). The training and test
splits share no company.

## Training settings

- Base model Qwen/Qwen2-0.5B-Instruct, loaded in 4-bit NF4 with double quantization, fp32 compute
- LoRA r=16, alpha=32, dropout 0.05 on q_proj, k_proj, v_proj, o_proj;
  2,162,688 trainable parameters (0.44%)
- 5 epochs, batch 1 with gradient accumulation 8, 55 optimizer steps,
  learning rate 0.0002 cosine, seed 1212, loss on the assistant JSON only
- 18.1 minutes on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), peak 2.99 GiB
- torch 2.6.0+cu124, transformers 5.3.0, peft 0.19.1, trl 1.2.0

## Results

50 held-out ads from companies not in the training set, greedy decoding. Scoring is strict
(exact match after lower-casing; set F1 for lists; non-JSON output scores 0). Brackets are 95% bootstrap
intervals over test ads. Mean over the nine fields for this adapter: 0.70
(0.67 to 0.73).

| Strict score (n = 50) | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| title | 0.16 (0.06-0.26) | 0.44 (0.30-0.58) | 0.90 (0.80-0.98) |
| company | 0.86 (0.76-0.94) | 0.56 (0.42-0.70) | 0.98 (0.94-1.00) |
| location | 0.56 (0.42-0.70) | 0.32 (0.20-0.44) | 0.68 (0.54-0.80) |
| work_model | 0.34 (0.22-0.48) | 0.30 (0.18-0.42) | 0.44 (0.30-0.58) |
| seniority | 0.08 (0.02-0.16) | 0.20 (0.10-0.32) | 0.58 (0.44-0.72) |
| salary | 0.08 (0.02-0.16) | 0.24 (0.12-0.36) | 0.90 (0.82-0.98) |
| language | 0.10 (0.02-0.20) | 0.48 (0.34-0.62) | 0.94 (0.86-1.00) |
| required_skills (F1) | 0.23 (0.16-0.30) | 0.12 (0.07-0.17) | 0.51 (0.43-0.59) |
| nice_to_have (F1) | 0.03 (0.00-0.08) | 0.06 (0.01-0.12) | 0.35 (0.22-0.48) |
| **mean of the 9 fields** | **0.27 (0.24-0.31)** | **0.30 (0.22-0.38)** | **0.70 (0.67-0.73)** |

| Output validity (n = 50) | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| whole output is one JSON object | 50/50 | 29/50 | 50/50 |
| a JSON object can be cut out of it | 50/50 | 29/50 | 50/50 |
| all 9 keys present with the right types | 1/50 | 24/50 | 50/50 |

| Generation | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| mean prompt tokens | 911 | 2673 | 911 |
| mean seconds per ad (RTX 3050 4 GB) | 10.6 | 36.6 | 13.6 |
| ads that hit the 640-token limit | 0 | 21 | 0 |

Paired difference in mean-of-fields (strict), 95% bootstrap interval:
- finetuned_minus_base_few: +0.395 (+0.315 to +0.477)
- finetuned_minus_base_zero: +0.426 (+0.374 to +0.475)
- base_few_minus_base_zero: +0.031 (-0.050 to +0.112)

Fine-tuned, strict mean-of-fields by source of the ad:
- ashby (n=14): 0.74 (0.69-0.78)
- greenhouse (n=25): 0.70 (0.66-0.73)
- original (n=11): 0.65 (0.56-0.75)

Lenient (one string may contain the other), fine-tuned vs base 3-shot, mean of fields: 0.74 (0.72-0.77) vs 0.35 (0.26-0.44)

## Limits

- 82 training ads and 50 test ads; one training run, one seed. The intervals cover only the choice of
  test ads.
- It leaves `work_model` empty on most ads that state one, and it often gets `seniority` and `location`
  wrong (counts in `eval/error_breakdown.json` in the repo).
- All test ads are in English, so the `language` score says little about other languages.
- Labels are model-made and probably contain mistakes. Ads are engineering and data roles taken from
  tech companies' public job boards. Do not use it for anything that matters without checking its output.
- Serving on CPU uses float32 base weights while training used 4-bit weights; this was not measured.
