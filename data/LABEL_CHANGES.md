# Changes to the original 38 labels

The first version of this repo shipped 38 labelled job ads (`data/raw/<name>.txt` + `.json`). They were
re-checked field by field against their ad text in this pull request, and **all 38 labels changed** (the
table lists which fields). The review brief mentioned two wrong gold labels; the check found many more.
Old labels are in git history at commit `23c6236`.

What was wrong, by kind (each example checked against the ad text and the old label):

- **Skills not in the ad.** 72 of the 302 skill entries in the old `required_skills` / `nice_to_have`
  lists (24%) do not occur in their ad text, spread over 30 of the 38 ads (the count comes from
  `data/check_labels.py`'s matcher, which also accepts plural and hyphen variants). Examples: `almedia`
  listed React, RAG and Docker, the ad names none of them; `ellamind` listed RAG, prompt engineering,
  TypeScript and React; `dhl` listed AWS; `code-compass` listed Docker.
- **Work model asserted that the ad does not state:** `almedia` (hybrid), `flank` (on-site), `omnora`
  (hybrid), `punku-ai` (on-site), `smartbroker` (hybrid). Now empty.
- **Seniority asserted that the ad does not state:** `flank`, `integritynext`, `maia`, `mercura`,
  `omnora`, `percepta`, `pinnipedia`, `rhesis-ai`, `smartbroker`. Now empty.
- **Wrong seniority:** `almedia`, `knowunity` and `kapa-ai` say "Entry-level (Berufseinstieg)" and were
  labelled mid-level; `anthropic-fde` (4+ years) and `jetbrains-core-engine` (5+ years) were labelled
  senior, which breaks the rule in `LABELLING.md`.
- **Wrong work model:** `knowunity` was hybrid, the ad says 5 days/week on-site. `bending-spoons`,
  `code-compass`, `paiqo`, `sunhat` and `integritynext` were plain `remote` where the ad offers an
  office or a choice (now `flexible`).
- **Wrong location:** `punku-ai` and `omnora` named a city that the ad does not give (the ad names a different one); `ionos` and `netconomy` listed a second city that is not in the ad.
- **Wrong language:** `code-compass`, `omnora` and `punku-ai` carry a `Language:` line saying the
  original posting was German and were labelled `English`; `semorai` was empty (the ad is English).
- **Not a value:** `jamie` had its title slogan ("top 5% salary band in Europe") as `salary`; `sokra` had an
  equity share as `salary`. Both are now empty (equity is not a salary figure).
- **Free-form vocabularies:** `work_model` had 7 spellings (`hybrid/remote`, `remote/hybrid`,
  `remote/hybrid/onsite`, `distributed`, ...); it now has `remote`, `hybrid`, `on-site`, `flexible` and
  empty. `seniority` had `junior` and `entry-level` as separate values; now one.

Fields changed per ad (n = 38):

| field | ads changed |
|---|---:|
| title | 9 |
| company | 2 |
| location | 17 |
| work_model | 17 |
| seniority | 16 |
| required_skills | 38 |
| nice_to_have | 33 |
| salary | 2 |
| language | 6 |

| ad | fields changed |
|---|---|
| almedia | work_model, seniority, required_skills, nice_to_have |
| anthropic-fde | seniority, required_skills, nice_to_have, language |
| appliedai-genai | required_skills, nice_to_have |
| bending-spoons | title, location, work_model, required_skills, nice_to_have |
| code-compass | location, work_model, required_skills, language |
| dhl | company, required_skills, nice_to_have |
| ellamind | required_skills, nice_to_have |
| fastino-ai | work_model, required_skills |
| flank | work_model, seniority, required_skills, nice_to_have |
| integritynext | title, location, work_model, seniority, required_skills, nice_to_have |
| ionos | title, location, required_skills, nice_to_have |
| jamie | work_model, required_skills, nice_to_have, salary |
| jetbrains-core-engine | work_model, seniority, required_skills, nice_to_have |
| kapa-ai | title, location, seniority, required_skills, nice_to_have |
| knowunity | work_model, seniority, required_skills, nice_to_have |
| logicc | work_model, required_skills |
| lovehoney | seniority, required_skills, nice_to_have |
| maia | location, seniority, required_skills, nice_to_have |
| mercura | seniority, required_skills |
| mistral-fdml | title, location, required_skills, nice_to_have |
| mistral-fullstack | location, required_skills, nice_to_have |
| ml-reply-agentic | required_skills, nice_to_have |
| netconomy | location, required_skills, nice_to_have |
| ommax | title, required_skills, nice_to_have |
| omnora | location, work_model, seniority, required_skills, nice_to_have, language |
| paiqo | title, company, location, work_model, required_skills, nice_to_have, language |
| percepta | location, seniority, required_skills, nice_to_have |
| pinnipedia | seniority, required_skills, nice_to_have |
| punku-ai | location, work_model, required_skills, nice_to_have, language |
| quora-poe | required_skills, nice_to_have |
| reflow | location, required_skills, nice_to_have |
| rhesis-ai | location, seniority, required_skills, nice_to_have |
| semorai | title, required_skills, nice_to_have, language |
| smartbroker | work_model, seniority, required_skills, nice_to_have |
| sokra | title, required_skills, salary |
| sunhat | location, work_model, required_skills, nice_to_have |
| top-legal | work_model, seniority, required_skills, nice_to_have |
| tpe | location, work_model, required_skills, nice_to_have |

A few of the listed changes are only normalisation (a `(m/f/d)` tag removed from a title, `hybrid/remote`
renamed `flexible`, `junior` renamed `entry-level`). The skills, work model, seniority, location and
language corrections above are real errors.

Note on the source of these 38 ads: the texts are condensed summaries with a fixed layout ("About the
Company", "Required Skills", sometimes a trailing `Language:` line), not verbatim postings, and their
original URLs were not recorded. 24 of them contain a `Language:` line that states the answer to the
`language` field. See the README for what that means for the results.

## Correction made after the first evaluation (2026-12-12)

While reading the fine-tuned model's mistakes, two test labels turned out to be wrong:
`harvey-035-senior-software-engineer-full-stack-nyc` and `harvey-036-staff-software-engineer-full-stack`
had `work_model: ""`, but both ads say "We use an in-person work model". The sibling ad
`harvey-039-staff-software-engineer-backend-nyc` is labelled `on-site` for the same sentence, so both
were changed to `on-site`. I looked for the same sentence pattern in all 132 ads; no other label
needed this change, and neither ad is in the training split, so the adapter was not retrained.

This was a change to test labels made after the model's predictions were seen, so the effect is
recorded here: the `work_model` score moved from 0.46 to 0.44 for the fine-tuned model, 0.32 to 0.34
for base zero-shot and 0.34 to 0.30 for base few-shot. The mean over fields moved by less than 0.005
for every system. No other test label was changed after evaluation.
