# How the labels were made

**The labels are not hand-labelled by a person.** All 125 labels were written by Claude, an AI model,
working inside Claude Code, and checked by the same model. Nobody else has reviewed them yet.
`LABEL_REVIEW.md` lists 20 random test ads so that a person can spot-check them. Treat every score in this
repo as "agreement with a careful model-written reference", not as agreement with a human annotator.

## Process

1. **Ads.** All 125 ads come from the public job-board APIs of Greenhouse and Ashby (no login), fetched on
   2026-12-12 by `fetch_ads.py` in two batches: 94 ads from 21 companies (batch 1), then 31 ads from 13
   other companies (batch 2, `--batch 2`, which skips any company or URL already used). `sources.json`
   records board, company, URL and fetch date per ad. Selection rule: title looks like an engineering,
   data, AI, research or security role; English text; 1,500 to 4,500 characters (longer ads do not fit the
   1,536-token training window on a 4 GB GPU, so the data is biased toward short ads); at most six ads per
   company in batch 1 and three in batch 2. Lever was fetched and dropped, because its API returns the
   description without the requirements lists. Two batch-2 ads were removed by hand after fetching: a
   talent-community page that is not a job, and an ad written in Japanese.
2. **Draft.** The model read each ad and wrote the nine fields by the rules below.
3. **Check.** (a) The model re-read the draft against the ad. (b) `check_labels.py` flags any label string
   that does not occur in the ad text (plurals and hyphens tolerated), any money figure that does not
   occur, any seniority value that disagrees with the rule below, and any ad line that starts with
   "Language:", "Seniority:" or "Work model:" followed by a value (a line like that would hand over a
   label; none of the 125 ads has one). Flags that stay are paraphrases or judgment calls, each read by
   hand and recorded in `label_review_notes.json`.
4. **Known limit of the check.** Steps 2 and 3 are the same model, so a systematic misreading would pass
   both. The checker cannot see a missing skill, a wrong work model or a wrong "which skills count" call.
   That is why a person's spot-check matters.
5. **Corrections after evaluation.** Any label changed after predictions were seen is listed in the section
   at the end of this file, with its effect on the scores.

## Field rules

| field | rule |
|---|---|
| `title` | The job title as in the ad, without gender tags (`(m/f/d)`) and without a trailing ` - Company` or marketing suffix. |
| `company` | Company name as written in the ad header. |
| `location` | City and country (or region) the ad gives. Several places are joined with ` / `, or kept as the ad lists them. A placeholder such as `na` is empty. |
| `work_model` | `remote`, `hybrid`, `on-site`, `flexible` (the ad offers a choice between modes, or office plus remote) or empty (the ad does not say). `Remote-first` and `remote within country` are `remote`. A fixed number of office days is `hybrid`. |
| `seniority` | `senior` if the title has Senior, Sr., Staff, Principal or Lead. Otherwise `entry-level` if the ad says intern, graduate, new grad, junior, entry-level or early career. Otherwise by the smallest "N+ years" figure the ad asks for: 0 to 1 years is `entry-level`, 2 to 5 is `mid-level`, 6 or more is `senior`. Empty if the ad gives none of these. "Member of Technical Staff" is not a level. |
| `required_skills` | Technologies, tools, methods and domain skills the ad asks for, as short noun phrases close to the ad's own words. Not soft skills, not degrees, not years, not human languages. Items under a requirements heading without a "nice to have / preferred / bonus / plus" marker are required. At most about 12. |
| `nice_to_have` | The same kind of item, when the ad marks it as preferred, a bonus or a plus. |
| `salary` | `min-max CUR` with digits and commas (`152,000-190,000 USD`), from the ad's stated base range. If the ad lists several ranges (by region or level) the first one is used. Hourly pay adds `per hour`. Equity alone is not a salary. A figure whose currency symbol is unreadable is kept only where the ad's country makes the currency certain, otherwise empty. |
| `language` | Human languages the ad requires. `English` when the ad is in English and names no other language. `Dutch + English` (or similar) when the ad requires both. A language that is "a plus" is not listed. |

## What this does not claim

- Labels for skills are a judgment call. Two careful annotators would disagree on a share of the skill
  strings, so the skill F1 scores have a ceiling well below 1.0 even for a perfect reader.
- The ads are public postings from tech employers' boards, mostly in English-speaking markets and engineering
  or data roles. Every ad is in English, so the `language` field is almost always "English".

## Corrections made after evaluation

Two labels were changed after the first results were seen, because an independent review found they broke
the rules above. Both ads are in the test set, so this is a disclosure, not a hidden edit.

- `pinecone-115-solutions-engineer`: everything under "Preferred Background" moved from `required_skills`
  into `nice_to_have`.
- `databricks-012`: "PhD in databases or distributed systems" removed from `nice_to_have` (degrees are not
  skills here).

Scored against the predictions made before the fix, the changes moved the fine-tuned nine-field mean from
0.7405 to 0.7422 (+0.002), the zero-shot mean by -0.0003 and the 3-shot mean by 0. No other label was
changed after evaluation except two Harvey `work_model` labels, fixed earlier in the same way.
