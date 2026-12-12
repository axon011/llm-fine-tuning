# How this project works, in plain words

You read the code in this order: data, prompt, training, decoding, scoring, baselines. Each section
says which file and function to open. Nothing here needs more than the repo and a 4 GB GPU.

## 0. The task

Input: the text of one job ad. Output: one JSON object with nine fields (`title`, `company`,
`location`, `work_model`, `seniority`, `required_skills`, `nice_to_have`, `salary`, `language`).
A base 0.5B model is bad at this. We train a small add-on (an adapter) that makes it good at it,
then measure honestly how good.

File: `jdx/schema.py` lists the fields and the allowed values.

## 1. The data and why the split is by company

- `data/raw/*.txt` are the ads, `data/raw/*.json` are the answers (labels). All 125 ads were fetched
  from public Greenhouse and Ashby job-board APIs by `data/fetch_ads.py` (`data/sources.json` has the
  board, URL and fetch date of each).
- The labels were drafted and checked by a language model, not by a person. `data/LABELLING.md` says
  how, and `data/check_labels.py` (`check_example`) re-checks every label against its ad. This is a
  limit: the "gold" answers can contain mistakes. `data/LABEL_REVIEW.md` lists 20 test ads for you
  to check by hand.
- Split: `jdx/data.py::split_by_company`. All ads of one company go to train or to test, never both.
  Why: ads from one company share wording and layout. If Brex ads were in both sets, the model could
  score well by remembering Brex, and we would think it had learned the task.
  `tests/test_split.py` asserts the two sets share no company.

## 2. The prompt and the chat template

A chat model was trained on text where each turn is wrapped in special tokens
(`<|im_start|>system ... <|im_end|>`). That wrapping is the chat template. If you train or test
with a different wrapping than the model knows, it behaves worse and you measure the wrong thing.
The earlier version of this repo used an Alpaca-style prompt (`### Instruction:`) that Qwen never
saw; the new one uses Qwen's own template.

- `jdx/prompts.py::build_messages(jd_text, shots)` builds the system + user turns (plus worked
  examples as extra user/assistant turns when `shots` is given).
- `tokenizer.apply_chat_template(..., add_generation_prompt=True)` turns that into the string the
  model reads. Training (`scripts/train.py::to_prompt_completion`), evaluation
  (`scripts/evaluate.py::generate`) and `scripts/inference.py::extract` all call the same function,
  so all systems see the same prompt.

## 3. QLoRA: what each setting does

Open `scripts/train.py::main`.

- **4-bit loading** (`BitsAndBytesConfig`). The 0.5B model has about 494M weights. In 16-bit that
  is about 1 GB, in 4-bit roughly a third of that. The weights are stored in 4 bits and expanded to a higher
  precision for each matrix multiply. This is what lets training fit in 4 GB.
  - `bnb_4bit_quant_type="nf4"`: the 16 possible 4-bit values are placed where neural-net weights
    actually are (mostly near zero), not evenly spaced.
  - `bnb_4bit_use_double_quant=True`: the scale numbers used for quantisation are quantised too, which
    saves a little more memory.
  - `bnb_4bit_compute_dtype=torch.float32`: the maths runs in 32-bit. 16-bit can overflow (the loss turns
    into NaN) with this model family, so we pay speed for stability. This was a safe choice, not something
    we measured against 16-bit.
- **LoRA** (`LoraConfig`). Instead of changing the big weight matrices, we freeze them and learn two
  thin matrices per layer whose product is added to the output. `r=16` is how thin: a bigger `r`
  gives the adapter more capacity and more parameters. `lora_alpha=32` scales the added part
  (the factor is alpha / r = 2). `target_modules` are the attention projections `q_proj, k_proj,
  v_proj, o_proj`. Result: 2,162,688 trainable parameters, 0.44% of the model.
- **`prepare_model_for_kbit_training`**: keeps the normalisation layers in 32-bit and turns on gradient
  checkpointing (recompute activations instead of storing them: slower, less memory).
- **Batch size 1, gradient accumulation 8**: the GPU holds one ad at a time, but the weights are
  updated after every 8 ads, which behaves like a batch of 8.
- **Learning rate 2e-4 with a cosine schedule**: starts at 2e-4 after 5 warm-up steps and decays
  smoothly to 0. 5 epochs over 74 ads is 50 optimizer steps.
- **Loss on the JSON only** (`completion_only_loss=True`, with prompt and completion as separate
  fields). Without this the model is also graded on re-typing the ad, which is not the task and
  wastes capacity. `train.py` prints how many tokens the loss covers (about 10%) and asserts that the
  first masked token is `{`.
- `eval/train_log.json` has the loss for every optimizer step, the wall time and the hardware.

## 4. Greedy decoding

`model.generate(..., do_sample=False)` always takes the single most likely next token. The same ad
gives the same answer every time, so a score can be reproduced and two systems can be compared.
Sampling (temperature above 0) would add randomness; the old `inference.py` sampled, which made the
old numbers harder to trust. Cost of greedy: it can loop. `max_new_tokens=1280` stops that (the same
limit for every system), and `eval/results.json` reports how many ads hit the limit. Raising the limit
from 640 to 1280 did not fix 3-shot: its outputs loop until whatever limit you set.

## 5. Scoring rules

Open `jdx/scoring.py`. The rules, and why:

- **Text fields** (title, company, location, work_model, seniority, salary, language): the prediction
  must equal the gold after lower-casing and trimming spaces and edge punctuation. No partial credit.
  `score_string_lenient` also accepts one string inside the other and is reported separately.
- **List fields** (required_skills, nice_to_have): set F1. Precision = share of predicted items that are
  right, recall = share of gold items found, F1 = their harmonic mean. Order does not matter.
- **Empty fields.** Gold empty and prediction empty = 1 (correctly saying "not stated"). Gold empty and
  prediction non-empty = 0 (made something up). Gold non-empty and prediction empty = 0 (missed it).
  The earlier code scored empty-vs-empty wrongly and averaged the base model only over outputs that
  were valid JSON, which flattered it.
- **Output that is not a JSON object scores 0 on every field**, including fields whose gold is empty.
  `jdx/parsing.py` has `parse_strict` (whole output must be JSON), `parse_lenient` (cut from the first
  `{` to the last `}`) and `is_schema_valid` (all nine keys, right types). Scores use the lenient parse
  so that a model is not zeroed for saying "Sure!" before a correct JSON; validity is reported
  separately for all three levels.
- Tests for every rule: `tests/test_scoring.py`, `tests/test_parsing.py`.

## 6. The four baselines

`scripts/evaluate.py` runs four systems on the same 51 test ads. The three model systems share the prompt and
greedy decoding:

1. `header_rule`: no model. Copies line 1 as the title, line 2 as the company, line 3 as the location, says
   the language is "English" and leaves everything else empty (`scripts/evaluate.py::header_rule`).
2. `base_zero`: the untouched model, zero examples. Shows what training adds.
3. `base_few`: the untouched model with 3 worked examples from the training set in the prompt
   (`jdx/prompts.py::pick_few_shot`). The fair question for a fine-tune is not "better than nothing" but
   "better than just showing the model examples", because prompting is free.
4. `finetuned`: the model plus the adapter, zero examples.

## 7. Why a trivial baseline matters

The first version of this repo compared the fine-tune only with the base model: 0.74 against 0.28, a gain of
0.46. That looks like training did a lot. An independent review then wrote a rule with no model: copy the
first three lines of the ad as title, company and location, say "English", leave the rest empty. It scores
0.63. Against that, the fine-tune is +0.11 (paired interval +0.071 to +0.139), and it ties the rule on six of
nine fields.

What happened: the data came from job boards that put the title, company and location on top, and gold
values are mostly empty or "English". Most of the score was available without reading the ad. The base model
scored low mostly because it ignores the output format, not because the task is hard. So "better than the
base model" says little. The question that matters is "better than the cheapest thing that works", and only
a trivial baseline answers it.

How to use this: before training, write the dumbest rule you can think of and score it with the same code. If
your model does not clearly beat it, the model is not the story. Report the part of the score that only the
model can earn too: here, the six fields not in the header (0.64 against 0.46). Note also that a second
unfair comparison was hiding in the prompt: its example salary equalled the gold salary of three test ads,
so the base model could score by copying it.

## 8. What the bootstrap interval means

51 test ads is a small sample. If we had drawn another 51 ads, the score would be a bit
different. `jdx/scoring.py::bootstrap_ci` estimates how much: it draws 51 ads **with replacement**
from the test set, recomputes the mean, repeats 10,000 times, and reports the 2.5th and 97.5th
percentile of those means. That range is the 95% interval.

How to read it:
- If two systems' intervals do not overlap, the difference is probably real. If they overlap, it can
  still be real; use `paired_bootstrap_diff`, which resamples the *same* ads for both systems and
  gives an interval for the difference. If that interval contains 0, you cannot call a winner.
- It covers only "which ads happened to be in the test set". It does not cover wrong labels, a different
  training seed, other kinds of ads, or other model sizes.

## 9. Serving it: the API, the retry and the fake model

`api/main.py::create_app` builds the web app. `POST /extract` calls `api/service.py::extract`, which
asks the model for text, checks it with `validate` (parse the JSON, then the pydantic model
`api/schemas.py::Extraction`), and if the check fails asks once more and then gives up with a 422 that
carries the raw text. The retry uses sampling (`api/hf_extractor.py::HFExtractor.generate`, `retry=True`)
because greedy decoding would return the same bad text again.

The model sits behind the `Extractor` protocol in `api/service.py`. That is the trick that lets
`tests/test_api.py` test every path with `FakeExtractor`, which returns queued strings, so the tests need
no GPU and no download. When you change how output is validated, change the fake's strings first and watch
the test fail.

Two more files to read: `.github/workflows/ci.yml` (what runs on every push, with no torch installed) and
`scripts/publish_adapter.py` (`build_model_card` shows how every number in the card comes from a result file;
`--dry-run` shows the upload without doing it).
