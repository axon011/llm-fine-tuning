# Job-ad extractor: a QLoRA fine-tune of Qwen2-0.5B, with an honest evaluation

Give the model the text of a job ad. It returns one JSON object with nine fields: `title`, `company`,
`location`, `work_model`, `seniority`, `required_skills`, `nice_to_have`, `salary`, `language`.

This repo fine-tunes Qwen2-0.5B-Instruct with QLoRA on a 4 GB laptop GPU and measures the result against
two baselines on 50 held-out ads. It is a small experiment, not a product. Every number below comes from a
committed file and can be regenerated; the sections after the results say where it falls short.

**Status.** The trained adapter is not published anywhere. `output/` is gitignored. To reproduce the
results you train it yourself (18 minutes on the GPU below).

## Results

Test set: 50 ads from 19 companies. No company appears in both the training and the test split.
Decoding is greedy (no sampling), so the same input gives the same output. The three systems get the same
system prompt and Qwen's own chat template. "3-shot" puts three worked examples from the training split
in the prompt. Scores are strict: a text field must match exactly after lower-casing and trimming, a list
field gets set F1, and an output that is not a JSON object scores 0 on every field. Numbers in brackets
are 95% bootstrap intervals over the 50 test ads (10,000 resamples). Rules are in `jdx/scoring.py` and
`docs/LEARNING.md`.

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

Source files: `eval/results.json` (scores and intervals), `eval/predictions_*.jsonl` (the raw model text for
every ad), `eval/train_log.json`. Print the tables above with `python scripts/make_results_table.py`.

What this shows:

- Fine-tuning helps a lot. The mean over the nine fields goes from 0.30 (3-shot) to 0.70, and the paired
  interval on that difference excludes zero by a wide margin.
- Three examples in the prompt do not help the base model. 3-shot is not distinguishable from zero-shot
  here (the paired interval includes 0), and its point estimates are lower than zero-shot on company, location and required skills. It also
  breaks the format: 21 of 50 outputs ran into the 640-token limit, and only 29 of 50 were parseable JSON.
  This is a 0.5B model with a 2,700-token prompt, so the result says little about larger models.
- The base model with no examples always writes JSON but almost never with the right keys: 1 of 50
  outputs has all nine keys with the right types.
- Fine-tuned output validity is 50 of 50 on all three levels.
- Speed on the 4 GB GPU, with 4-bit weights and fp32 compute: 10.6 s per ad zero-shot, 13.6 s fine-tuned,
  36.6 s for 3-shot (long prompts, and runaway outputs that run to the token limit).

### Per-field picture for the fine-tuned model

Strong: company (0.98), language (0.94), title (0.90), salary (0.90). Weak: work_model (0.44), nice_to_have
(0.35), required_skills (0.51), seniority (0.58), location (0.68). Intervals for single fields are wide
(plus or minus 0.1 to 0.15), so do not rank fields that are close together.

## What this does not show (limits)

- Small data. 82 training ads and 50 test ads, from 39 and 19 companies. One training run, one seed. The
  intervals only cover which test ads were drawn; they do not cover training randomness or different
  kinds of ads.
- One model size. Nothing here says how a 1.5B or 7B model would do. Hyperparameters (rank 16, 5 epochs,
  learning rate 2e-4) were carried over from an earlier run and not tuned. Nothing was selected on the
  test set.
- The labels were not written by a person. A language model drafted them and a script plus a second
  model pass checked them against the ad text (`data/LABELLING.md`). I found two wrong test labels after the
  first evaluation and fixed them (`data/LABEL_CHANGES.md` has the before and after). More are likely.
  `data/LABEL_REVIEW.md` lists 20 random test ads so you can check them yourself.
- The test set is easy on `language`. All 50 gold values are "English", so 0.94 means the model sometimes
  wrote something else, not that it can detect languages. Salary is empty in 22 of 50 test ads, so part of
  that 0.90 is correctly saying "not stated".
- The ads are not a random sample of the job market. 39 of 50 test ads come from public Greenhouse and
  Ashby boards, filtered to 1,500 to 4,500 characters, English, and engineering or data roles. The other
  11 are older, shortened ads from the German AI job market. `data/sources.json` has the URL and fetch date of
  each board ad. By source, the fine-tuned mean is 0.74 (Ashby), 0.70 (Greenhouse), 0.65 (original), and
  the intervals overlap.
- Training loss fell from 0.52 to 0.08 over 55 steps. There is no validation loss, so the log alone does
  not tell you whether it overfit. The test scores are the only check.

### What it still gets wrong

Counts below come from `python scripts/error_breakdown.py` (`eval/error_breakdown.json`).

- Work model. In 32 test ads the gold work_model is not empty. The model answers with an empty string for
  27 of them and is right for 4. It never invents a work model when the gold is empty.
- Seniority. It is right for 29 of 50. Five senior or staff ads are called entry-level, and seven mid-level
  ads are called senior. Titles like "Staff" and "Intern" are not enough for it.
- Location. 16 of 50 are wrong. In 6 the text "Hybrid" or "Remote" ended up inside the location, and in 2 the
  company name was copied into it.

Three real examples (ad id, what the ad says, gold, prediction):

1. `harvey-036-staff-software-engineer-full-stack`. Title "Staff Software Engineer, Full Stack". Gold
   seniority `senior`, prediction `entry-level`. The same mistake happens on four other Harvey ads. For this ad
   the model also wrote work_model `in-person`, which is not one of the allowed values (the corrected gold
   is `on-site`).
2. `brex-000-software-engineer-ii-data-enablement-platform`. The ad lists the location in the header and says
   "Must be willing to work in office 3 days a week". Gold location "San Francisco, California, United
   States" and work_model `hybrid`. The model wrote location "Brex" and work_model "". The `hybrid` label
   is an inference from the three office days, which a stricter labeller could dispute.
3. `vercel-099-software-engineer-backend`. The header reads "Hybrid - San Francisco, New York City". Gold
   location "San Francisco, New York City" and work_model `hybrid`. The model copied the whole header into
   location and left work_model empty.

## Old claims that no longer hold

An earlier version of this README, and the CV text that quoted it, said the following. These numbers came
from a 10-ad test set, half-credit scoring, an empty-field bug, sampling at temperature 0.1 with no seed and
a base model that was prompted in a format it had never seen. They are replaced, not confirmed.

| Old claim | Now |
|---|---|
| 100% JSON validity on 10 held-out examples | 50 of 50 on a 50-ad test set with no company overlap with training. The fine-tuned model still writes valid JSON, but the base model also writes JSON when given the chat template, so validity is not the main gain. The gain is in having the right keys. |
| 0.70 or better on 4 of 7 entity fields | 4 of the 7 text fields are at 0.90 or higher and the other three are below 0.70, under a stricter scoring rule. The old count came from half-credit scoring. |
| 0.61 mean over the text fields | Not comparable. The new mean over all nine fields is 0.70 (0.67 to 0.73). |
| Trained in under 4 minutes | 18.1 minutes for 82 ads, 5 epochs, 55 optimizer steps. The old time was never logged in the repo. |
| 2.16M adapter parameters, 0.44% of 496M | Still true: 2,162,688 of 496,195,456 (0.44%). |
| Base model: 3 of 10 valid JSON | Wrong comparison, because of the old prompt. With the chat template the base model returns JSON on 50 of 50 ads, with the right keys on 1. |

## Training

`scripts/train.py`, log in `eval/train_log.json` and `eval/train_stdout.txt`, curve in `docs/loss_curve.png`.

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2-0.5B-Instruct, loaded in 4-bit NF4 with double quantization, fp32 compute |
| Adapter | LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o_proj, 2,162,688 trainable parameters |
| Data | 82 ads (`data/processed/train.jsonl`), chat format, loss on the assistant JSON only (11.5% of tokens) |
| Schedule | 5 epochs, batch 1 x accumulation 8, 55 optimizer steps, learning rate 2e-4 cosine, 5 warm-up steps |
| Seed | 1212 |
| Wall time | 1083 s (18.06 min) |
| Peak GPU memory | 2.99 GiB |
| Hardware as logged | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB, CUDA 12.4, Windows, Python 3.13.14 |
| Libraries | torch 2.6.0+cu124, transformers 5.3.0, peft 0.19.1, trl 1.2.0, bitsandbytes 0.49.2 |

## Data

132 ads: 38 original (shortened summaries from the German AI job market, in `data/raw/`) and 94 fetched on
2026-12-12 from public Greenhouse and Ashby boards by `data/fetch_ads.py`. The split is by company with a
fixed seed (`jdx/data.py::split_by_company`), written to `data/processed/split.json`, and
`tests/test_split.py` fails if a company appears on both sides.

Known problems with the data: the 38 original ads have no source URL, and 24 of them carry a `Language:`
line that gives away the language label. They are in the training and test sets anyway. All 38 original
labels were changed during this repair; `data/LABEL_CHANGES.md` lists each change.

## Reproduce

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python data/prepare_dataset.py                       # rebuilds the split from data/raw
python scripts/train.py                              # about 18 min on a 4 GB GPU
python scripts/evaluate.py generate --system base_zero
python scripts/evaluate.py generate --system base_few
python scripts/evaluate.py generate --system finetuned
python scripts/evaluate.py report                    # writes eval/results.json
python scripts/make_results_table.py
python -m pytest -q                                  # no GPU needed
```

Generation takes about 9 minutes (zero-shot), 30 minutes (3-shot) and 11 minutes (fine-tuned) on the same
GPU. `requirements.lock.txt` lists the exact versions of the packages that matter. To try the adapter on one
ad: `python scripts/inference.py --file data/raw/<name>.txt`.

## API

```bash
pip install -r requirements.txt -r requirements-api.txt
JDX_ADAPTER_PATH=output/jd-extractor-qwen-0.5b-v3 uvicorn api.main:app --port 8000
curl -s localhost:8000/health
curl -s localhost:8000/extract -H "content-type: application/json" -d '{"text": "<paste an ad here>"}'
```

- `POST /extract` takes `{"text": ...}` (20 to 20,000 characters) and returns
  `{"extraction": {nine fields}, "attempts": 1 or 2}`. The output is checked with pydantic (`api/schemas.py`):
  all nine keys, strings and lists of the right type, `work_model` and `seniority` from their fixed lists.
- If the first output is not valid, the model runs once more with sampling at temperature 0.3 (greedy would
  repeat the same text). If that is invalid too, the API returns 422 with `reason` and `raw_output`. A 422
  can also come from FastAPI itself when the request body is wrong; that one has no `raw_output`.
- `GET /health` answers before the model is loaded. The model loads on the first `/extract` call.
  Without `JDX_ADAPTER_PATH` that call returns 503.
- The model is behind a small interface (`api/service.py::Extractor`), so `tests/test_api.py` runs the
  schema, retry and 422 paths with a fake model. CI (`.github/workflows/ci.yml`) runs ruff and the tests on
  a CPU runner without torch.
- `Dockerfile` is a CPU image with the adapter mounted at run time. I could not build it here because the
  Docker daemon was not running, so the image is untested. The same serving code was run on CPU outside
  Docker instead: fp32 weights, no GPU, 16-thread Ryzen 7 4800H laptop CPU, 5 test ads one after another
  (`eval/api_cpu_latency.json`). The first request took 41 s including model load, the next four took 21 to
  26 s each, against 13.6 s per ad on the GPU in 4-bit. All 5 returned valid output on the first attempt.
  Five requests is a small sample, not a benchmark. On CPU the base weights are fp32, not the 4-bit
  weights the adapter was trained against; I did not measure what that does to accuracy.
- Not built: authentication, rate limits, batching. The server handles one request at a time.

## Publishing the adapter

`python scripts/publish_adapter.py --repo-id <hf-username>/jd-extractor-qwen2-0.5b-lora --dry-run` prints what
would be uploaded and writes the model card (`docs/MODEL_CARD.md`, built from `eval/results.json` and the
training log). Without `--dry-run` it uploads, reading the token from `HF_TOKEN`. Nothing has been uploaded.

## Layout

```
data/        raw ads and labels, fetch/label/check scripts, split files, labelling notes
jdx/         schema, prompt, parsing, scoring, split (plain Python, tested without a GPU)
api/         FastAPI app, pydantic schema, retry logic, the model wrapper
scripts/     train.py, evaluate.py, inference.py, publish_adapter.py, plot_loss.py, error_breakdown.py,
             make_results_table.py
eval/        results.json, predictions, training log, error breakdown
docs/        LEARNING.md (how it works), EXERCISES.md (8 tasks), MODEL_CARD.md, loss_curve.png
tests/       scorers, parser, prompt, split, label checker, report stage
```

## Learn from it

`docs/LEARNING.md` walks through the QLoRA settings, the chat template, greedy decoding, the scoring rules,
the baselines and the bootstrap interval, each with a file and function to open. `docs/EXERCISES.md` has eight
small tasks with expected results.

## License

MIT
