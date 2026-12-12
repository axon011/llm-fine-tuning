# Job-ad extractor: a QLoRA fine-tune of Qwen2-0.5B, with an honest evaluation

Give the model the text of a job ad. It returns one JSON object with nine fields: `title`, `company`,
`location`, `work_model`, `seniority`, `required_skills`, `nice_to_have`, `salary`, `language`.

This repo fine-tunes Qwen2-0.5B-Instruct with QLoRA on a 4 GB laptop GPU and measures the result against
two baselines on 51 held-out ads. It is a small experiment, not a product. Every number below comes from a
committed file and can be regenerated; the sections after the results say where it falls short.

**Status.** The trained adapter is not published anywhere. `output/` is gitignored. To reproduce the
results you train it yourself (13 minutes on the GPU below).

## Results

Test set: 51 ads from 17 companies. No company appears in both the training and the test split.
Decoding is greedy (no sampling), so the same input gives the same output. The three systems get the same
system prompt and Qwen's own chat template. "3-shot" puts three worked examples from the training split
in the prompt. Scores are strict: a text field must match exactly after lower-casing and trimming, a list
field gets set F1, and an output that is not a JSON object scores 0 on every field. Numbers in brackets
are 95% bootstrap intervals over the 51 test ads (10,000 resamples). Rules are in `jdx/scoring.py` and
`docs/LEARNING.md`.

| Strict score (n = 51) | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| title | 0.18 (0.08-0.29) | 0.37 (0.24-0.51) | 0.98 (0.94-1.00) |
| company | 0.94 (0.86-1.00) | 0.37 (0.24-0.51) | 0.96 (0.90-1.00) |
| location | 0.67 (0.53-0.78) | 0.33 (0.22-0.47) | 0.84 (0.75-0.94) |
| work_model | 0.31 (0.20-0.45) | 0.24 (0.12-0.35) | 0.61 (0.47-0.75) |
| seniority | 0.10 (0.02-0.20) | 0.12 (0.04-0.22) | 0.59 (0.45-0.73) |
| salary | 0.08 (0.02-0.16) | 0.29 (0.18-0.41) | 0.94 (0.86-1.00) |
| language | 0.00 (0.00-0.00) | 0.27 (0.16-0.41) | 0.90 (0.82-0.98) |
| required_skills (F1) | 0.22 (0.15-0.29) | 0.10 (0.05-0.16) | 0.46 (0.37-0.55) |
| nice_to_have (F1) | 0.03 (0.00-0.08) | 0.02 (0.00-0.07) | 0.38 (0.26-0.51) |
| **mean of the 9 fields** | **0.28 (0.25-0.31)** | **0.24 (0.15-0.32)** | **0.74 (0.71-0.78)** |

| Output validity (n = 51) | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| whole output is one JSON object | 51/51 | 19/51 | 51/51 |
| a JSON object can be cut out of it | 51/51 | 19/51 | 51/51 |
| all 9 keys present with the right types | 5/51 | 16/51 | 51/51 |

| Generation | Base, zero-shot | Base, 3-shot | Fine-tuned |
|---|---:|---:|---:|
| mean prompt tokens | 973 | 2706 | 973 |
| mean seconds per ad (RTX 3050 4 GB) | 10.1 | 48.5 | 12.2 |
| ads that hit the 640-token limit | 0 | 32 | 0 |

Paired difference in mean-of-fields (strict), 95% bootstrap interval:
- finetuned_minus_base_few: +0.505 (+0.416 to +0.592)
- finetuned_minus_base_zero: +0.461 (+0.412 to +0.508)
- base_few_minus_base_zero: -0.044 (-0.139 to +0.054)

Fine-tuned, strict mean-of-fields by source of the ad:
- ashby (n=13): 0.73 (0.67-0.79)
- greenhouse (n=38): 0.74 (0.70-0.79)

Lenient (one string may contain the other), fine-tuned vs base 3-shot, mean of fields: 0.77 (0.74-0.80) vs 0.25 (0.16-0.34)

Source files: `eval/results.json` (scores and intervals), `eval/predictions_*.jsonl` (the raw model text for
every ad), `eval/train_log.json`. Print the tables above with `python scripts/make_results_table.py`.

What this shows:

- Fine-tuning helps a lot. The mean over the nine fields goes from 0.24 (3-shot) and 0.28 (zero-shot) to
  0.74, and the paired intervals on both differences exclude zero by a wide margin.
- Three examples in the prompt do not help the base model. 3-shot is not distinguishable from zero-shot
  here (the paired interval includes 0), and it is lower than zero-shot on company, location and required
  skills. It also breaks the format: 32 of 51 outputs ran into the 640-token limit, and only 19 of 51 were
  parseable JSON. This is a 0.5B model with a 2,700-token prompt, so the result says little about larger models.
- The base model with no examples always writes JSON but almost never with the right keys: 5 of 51 outputs
  have all nine keys with the right types.
- Fine-tuned output validity is 51 of 51 on all three levels.
- Speed on the 4 GB GPU, with 4-bit weights and fp32 compute: 10.1 s per ad zero-shot, 12.2 s fine-tuned,
  48.5 s for 3-shot (long prompts, and runaway outputs that run to the token limit).

### Per-field picture for the fine-tuned model

Strong: title (0.98), company (0.96), salary (0.94), language (0.90), location (0.84). Weak: work_model
(0.61), seniority (0.59), required_skills (0.46), nice_to_have (0.38). Intervals for single fields are wide
(plus or minus 0.1 to 0.15), so do not rank fields that are close together.

## What this does not show (limits)

- Small data. 74 training ads and 51 test ads, from 17 companies each. One training run, one seed. The
  intervals only cover which test ads were drawn; they do not cover training randomness or different
  kinds of ads. With only 34 companies in total, which companies land in the test set matters: a different
  seed would give a different test set and somewhat different numbers.
- One model size. Nothing here says how a 1.5B or 7B model would do. Hyperparameters (rank 16, 5 epochs,
  learning rate 2e-4) were carried over from an earlier run and not tuned. Nothing was selected on the
  test set.
- The labels were not written by a person. A language model drafted them and a script plus a second
  model pass checked them against the ad text (`data/LABELLING.md`). More mistakes are likely.
  `data/LABEL_REVIEW.md` lists 20 random test ads so you can check them yourself.
- The test set is easy on `language` and `salary`. 46 of 51 gold languages are "English", so a model that
  always said "English" would score 0.90 on that field, the same as the fine-tuned model. Salary is empty in
  36 of 51 test ads, so most of the 0.94 is correctly saying "not stated".
- The ads are not a random sample of the job market. All come from public Greenhouse and Ashby boards of
  tech employers, filtered to 1,500 to 4,500 characters, English, and engineering or data roles.
  `data/sources.json` has the URL and fetch date of each ad. By board, the fine-tuned mean is 0.73 (Ashby,
  13 ads) and 0.74 (Greenhouse, 38 ads).
- Training loss fell from 0.66 to 0.21 over 50 steps. There is no validation loss, so the log alone does
  not tell you whether it overfit. The test scores are the only check.

### What it still gets wrong

Counts below come from `python scripts/error_breakdown.py` (`eval/error_breakdown.json`).

- Work model. In 21 test ads the gold work_model is not empty. The model answers with an empty string for
  20 of them and is right for 1. It never invents a work model when the gold is empty. Its 0.61 score is
  mostly the 30 ads where the gold is empty too.
- Seniority. It is right for 30 of 51. It calls 8 mid-level ads senior and 6 entry-level ads mid-level or
  senior, including ads with "Intern" in the title.
- Location. 8 of 51 are wrong; in 5 of them the word "Hybrid" from the ad header ended up inside the
  location.

Three real examples (ad id, what the ad says, gold, prediction):

1. `modal-111-member-of-technical-staff-research-inference`. The ad starts "Member of Technical Staff -
   Research, Inference / Modal / New York" and later says candidates must be "able to work in person in our
   NYC or San Francisco office". Gold company `Modal`, work_model `on-site`, seniority empty. The model wrote
   company "AI NEEDS A NEW INFRASTRUCTURE LAYER." (a slogan in the ad body), work_model "" and seniority
   `mid-level`. In another Modal ad it wrote the company "GTM Engineering".
2. `stripe-086-phd-machine-learning-engineer-intern`. The title is "PhD Machine Learning Engineer, Intern" and
   the ad describes a summer 2027 internship. Gold seniority `entry-level`, prediction `senior`.
3. `vercel-099-software-engineer-backend`. The header reads "Hybrid - San Francisco, New York City". Gold
   location "San Francisco, New York City" and work_model `hybrid`. The model copied the whole header into
   location and left work_model empty. The same thing happens on four other Vercel ads.

## What changed since the first version of this evaluation

The first version of this repair used 132 ads, 38 of them condensed summaries with no source URL, 24 of
which carried a `Language:` line that gave the label away. Those ads were removed from the current files
(they stay in git history) and replaced by 31 more public board ads. Everything was then relabelled,
re-split, retrained and re-evaluated. The results above are only from the current data.

## Old claims that no longer hold

An earlier version of this README, and the CV text that quoted it, said the following. These numbers came
from a 10-ad test set, half-credit scoring, an empty-field bug, sampling at temperature 0.1 with no seed and
a base model that was prompted in a format it had never seen. They are replaced, not confirmed.

| Old claim | Now |
|---|---|
| 100% JSON validity on 10 held-out examples | 51 of 51 on a 51-ad test set with no company overlap with training. The base model also writes JSON when given the chat template, so validity is not the main gain. The gain is in having the right keys. |
| 0.70 or better on 4 of 7 entity fields | Under the strict rule, 5 of the 7 text fields are at 0.84 or higher (title, company, location, salary, language) and the other two (work_model 0.61, seniority 0.59) are below 0.70. |
| 0.61 mean over the text fields | Not comparable (different data and scoring). The new mean over all nine fields is 0.74 (0.71 to 0.78). |
| Trained in under 4 minutes | 13.4 minutes for 74 ads, 5 epochs, 50 optimizer steps. The old time was never logged in the repo. |
| 2.16M adapter parameters, 0.44% of 496M | Still true: 2,162,688 of 496,195,456 (0.44%). |
| Base model: 3 of 10 valid JSON | Wrong comparison, because of the old prompt. With the chat template the base model returns JSON on 51 of 51 ads, with the right keys on 5. |

## Training

`scripts/train.py`, log in `eval/train_log.json` and `eval/train_stdout.txt`, curve in `docs/loss_curve.png`.

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2-0.5B-Instruct, loaded in 4-bit NF4 with double quantization, fp32 compute |
| Adapter | LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o_proj, 2,162,688 trainable parameters |
| Data | 74 ads (`data/processed/train.jsonl`), chat format, loss on the assistant JSON only |
| Schedule | 5 epochs, batch 1 x accumulation 8, 50 optimizer steps, learning rate 2e-4 cosine, 5 warm-up steps |
| Seed | 1212 |
| Wall time | 806 s (13.4 min) |
| Peak GPU memory | 2.99 GiB |
| Hardware as logged | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB, CUDA 12.4, Windows, Python 3.13.14 |
| Libraries | torch 2.6.0+cu124, transformers 5.3.0, peft 0.19.1, trl 1.2.0, bitsandbytes 0.49.2 |

## Data

125 ads fetched on 2026-12-12 from public Greenhouse and Ashby job-board APIs by `data/fetch_ads.py`, from 34
companies: 94 ads from 21 companies in a first batch and 31 ads from 13 other companies in a second batch.
The split is by company with a fixed seed (`jdx/data.py::split_by_company`), written to
`data/processed/split.json`, and `tests/test_split.py` fails if a company appears on both sides. Nothing
in the repo comes from anyone's own job search.

Checks on the data: `data/check_labels.py` compares every label with its ad text and fails if an ad
contains a line like "Language: English" that would hand over a label; `tests/test_data_clean.py` runs the
same check and verifies that every ad has a source record. `scripts/check_removed_companies.py` checks that
no company from a list kept outside the repo appears in any tracked file.

## Reproduce

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python data/prepare_dataset.py                       # rebuilds the split from data/raw
python scripts/train.py                              # about 13 min on a 4 GB GPU
python scripts/evaluate.py generate --system base_zero
python scripts/evaluate.py generate --system base_few
python scripts/evaluate.py generate --system finetuned
python scripts/evaluate.py report                    # writes eval/results.json
python scripts/make_results_table.py
python -m pytest -q                                  # no GPU needed
```

Generation took about 9 minutes (zero-shot), 41 minutes (3-shot) and 10 minutes (fine-tuned) on the same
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
  Docker instead: fp32 weights, no GPU, 16-thread Ryzen 7 4800H laptop CPU, 6 test ads one after another
  (`eval/api_cpu_latency.json`). The first request took 54 s including model load, the next five took 17 to
  35 s each (mean 25 s), against 12.2 s per ad on the GPU in 4-bit. All 6 returned valid output on the first
  attempt. Six requests is a small sample, not a benchmark. On CPU the base weights are fp32, not the 4-bit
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
             make_results_table.py, check_removed_companies.py
eval/        results.json, predictions, training log, error breakdown
docs/        LEARNING.md (how it works), EXERCISES.md (8 tasks), MODEL_CARD.md, loss_curve.png
tests/       scorers, parser, prompt, split, label checker, data checks, report stage
```

## Learn from it

`docs/LEARNING.md` walks through the QLoRA settings, the chat template, greedy decoding, the scoring rules,
the baselines and the bootstrap interval, each with a file and function to open. `docs/EXERCISES.md` has eight
small tasks with expected results.

## License

MIT
