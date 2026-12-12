# How the labels were made

**The labels are not hand-labelled by a person.** All 132 labels (the original 38 and the 94 new ones) were
written by Claude, an AI model, working inside Claude Code, and checked by the same model. Nobody else has
reviewed them yet. `LABEL_REVIEW.md` lists 20 random test examples so that a person can spot-check them.
Treat every score in this repo as "agreement with a careful model-written reference", not as agreement with
a human annotator.

## Process

1. **Ads.** The 94 new ads come from the public job-board APIs of Greenhouse and Ashby (no login), fetched
   by `fetch_ads.py`. `sources.json` records board, company, URL and fetch date per ad. Selection rule: title
   looks like an engineering, data, AI, research or security role; English text; 1,500 to 4,500 characters
   (longer ads do not fit the 1,536-token training window on a 4 GB GPU, so the data is biased toward short
   ads); at most six ads per company. A third board (Lever) was fetched but dropped, because its API
   returns the description without the requirements lists. The 38 original ads are condensed summaries with no
   recorded source URL (see `LABEL_CHANGES.md`).
2. **Draft.** The model read each ad and wrote the nine fields by the rules below.
3. **Check.** (a) The model re-read the draft against the ad. (b) `check_labels.py` flags any label string
   that does not occur in the ad text (plurals and hyphens tolerated), any money figure that does not
   occur, and any seniority value that disagrees with the rule below. 67 flags were raised on the first
   run; the real mistakes were fixed (for example a seniority that broke the years rule, a skill phrase that
   was not in the ad). 36 flags remain and are paraphrases ("LLMs" for "Large Language Models"); each was
   read and is recorded in `label_review_notes.json`.
4. **Known limit of the check.** Steps 2 and 3 are the same model, so a systematic misreading would pass
   both. The checker cannot see a missing skill, a wrong work model or a wrong "which skills count" call.
   That is why a person's spot-check matters.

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
| `language` | Human languages the ad requires. `English` when the ad is in English and names no other language. A `Language:` line saying the posting was German gives `German`. `German + English` when both are required. A language that is "a plus" is not listed. |

## What this does not claim

- Labels for skills are a judgment call. Two careful annotators would disagree on a share of the skill
  strings, so the skill F1 scores have a ceiling well below 1.0 even for a perfect reader.
- The 38 original ads contain a `Language:` line in 24 cases, which hands over the `language` answer. Test
  scores for `language` on those ads are inflated; the results report the split by source.
