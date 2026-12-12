# Exercises

Eight small tasks, easiest first. Each says what to do and what you should see. Numbers you
produce yourself will differ a little from the ones in the README (GPU kernels are not bit-for-bit
identical across machines); the *direction* and rough size should match. Always run
`python -m pytest -q` before and after a change.

Training takes about 25 minutes on a 4 GB GPU and evaluation about the same per system, so
exercises 3 to 5 are overnight-sized. Change `--output_dir` and the prediction file names so you
never overwrite the committed results.

## 1. Run the tests and break one on purpose (10 min)

Open `jdx/scoring.py::score_string` and make it case-sensitive (remove `.casefold()` in `normalize`).
Run `python -m pytest tests/test_scoring.py -q`.
Expected: at least one test fails, and the failing test's name tells you which rule you broke.
Revert it. Lesson: a scoring rule is only real if a test fails when it changes.

## 2. Check 20 labels by hand (30 min)

Open `data/LABEL_REVIEW.md`, read the 20 ads and their labels, and mark each field right or wrong.
Expected: you will find a few wrong or debatable fields (for example `seniority` where an ad gives no
years). Count them. That count, divided by 20 x 9 fields, is a rough estimate of the label error rate
and an upper bound on how well any model can score on the strict metric.

## 3. Change the LoRA rank (1 evening)

Train with `--lora_r 4 --lora_alpha 8 --output_dir output/r4 --log_file eval/train_log_r4.json`, then
run `python scripts/evaluate.py generate --system finetuned --adapter output/r4` after changing the
prediction file name (`pred_path` in `scripts/evaluate.py`).
Expected: fewer trainable parameters (about 0.54M instead of 2.16M) and a final training loss that is
the same or a bit higher. Whether the test score drops is the question: with 50 test ads the interval
is wide, so check whether the change is larger than the interval before you say it matters.

## 4. Remove the loss mask (1 evening)

In `scripts/train.py` set `completion_only_loss=False` and train with a new `--output_dir`.
Expected: the printed "loss covers" line changes from about 11% to 100% of tokens, and the logged loss
looks very different (it now includes the ad text). Evaluate it. The interesting result is whether the
extra supervision on the ad text helps, hurts or changes nothing on the JSON fields.

## 5. Add a few-shot count sweep (2 hours)

In `jdx/prompts.py::pick_few_shot` the default is `k=3`. Evaluate `base_few` with `k=1` and `k=5`
(add a `--shots` argument to `scripts/evaluate.py generate`).
Expected: the prompt gets longer (the report prints `mean_prompt_tokens`), generation gets slower, and
the score moves by less than the bootstrap interval for some of the steps. Watch the GPU memory: 5
shots may not fit on 4 GB.

## 6. Make the bootstrap smaller and see the interval widen (20 min)

In a Python shell run `jdx.scoring.bootstrap_ci` on the per-ad `title` scores of one system from
`eval/predictions_*.jsonl` (score them with `jdx.scoring.score_example`), first on all 50 ads, then on
the first 25.
Expected: the mean is similar but the interval is clearly wider with 25 ads (roughly 1.4 times wider,
since it shrinks with the square root of n). This is why the README does not call small differences
a win.

## 7. Add a field (half a day)

Add `employment_type` (`full-time`, `part-time`, `contract`, `internship`, or `""`).
1. `jdx/schema.py`: add it to `FIELDS` and `STRING_FIELDS`.
2. `jdx/prompts.py`: add it to the key list in `SYSTEM_PROMPT` and describe its values.
3. Labels: add the key to every `data/raw/*.json`. Read each ad; do not guess.
4. `python data/prepare_dataset.py`, then `python data/check_labels.py`.
5. Add a case to `tests/test_scoring.py` for the new field, empty and non-empty.
6. Retrain and re-evaluate.
Expected: `python data/check_labels.py` reports problems until every label file has the new key; after
retraining, the new field has its own score with an interval. Compare it with
`work_model`, which is the most similar kind of field.

## 8. Reject output that is valid but useless (1 hour)

Make `api/service.py::validate` raise when `required_skills` is empty and the ad text is longer than 1,500
characters. Write the failing test first in `tests/test_api.py` with `FakeExtractor`: queue a valid
output with `"required_skills": []`, a second one the same, and assert a 422. Then make it pass.
Expected: `python -m pytest tests/test_api.py -q` fails before the change and passes after it, and the
older tests still pass. Then ask yourself whether the rule is right: how many of the 50 test ads would it
reject if the model were perfect (look at the gold labels in `data/processed/test.jsonl`)?
