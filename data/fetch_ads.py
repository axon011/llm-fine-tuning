"""Fetch public job ads from employer job-board APIs that need no login.

Sources (all documented public endpoints):
  Greenhouse  https://boards-api.greenhouse.io/v1/boards/<token>/jobs?content=true
  Lever       https://api.lever.co/v0/postings/<token>?mode=json
  Ashby       https://api.ashbyhq.com/posting-api/job-board/<token>

Selection rule (fixed seed, so the same pool gives the same pick):
  * title matches ROLE (engineering / data / AI / research / security roles, like the
    existing 38 ads)
  * English text (stopword ratio check)
  * plain text length between MIN_CHARS and MAX_CHARS (the model is trained with a
    1536-token window on a 4 GB GPU, so very long ads do not fit)
  * at most PER_COMPANY ads per company, TARGET ads in total

Writes data/raw/<slug>.txt (ad text) and data/sources.json (URL, board, fetch date per ad).
Labels are NOT written here; see data/LABELLING.md.

The job boards change daily, so re-running fetches different ads. The committed ads and
data/sources.json are the record; the script refuses to overwrite them without --force.

Usage:  python data/fetch_ads.py [--fetch-date YYYY-MM-DD]
"""

import argparse
import html
import json
import random
import re
import sys
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

OUT = Path(__file__).parent / "raw"
SOURCES = Path(__file__).parent / "sources.json"
SEED = 1212
MIN_CHARS, MAX_CHARS = 1500, 4500
PER_COMPANY, TARGET = 6, 100

GREENHOUSE = ["databricks", "scaleai", "stripe", "airbnb", "figma", "datadog", "cloudflare", "gitlab", "elastic", "mongodb", "coinbase", "robinhood", "discord", "asana", "dropbox", "reddit", "pinterest", "twilio", "okta", "samsara", "lyft", "instacart", "brex", "gusto", "flexport", "faire", "vercel", "duolingo", "toast", "squarespace", "labelbox", "airtable"]
LEVER = ["palantir"]
ASHBY = ["openai", "notion", "ramp", "linear", "perplexity", "cohere", "supabase", "ashby", "sierra", "decagon", "harvey"]

NAMES = {"openai": "OpenAI", "palantir": "Palantir", "perplexity": "Perplexity", "cohere": "Cohere",
         "supabase": "Supabase", "ashby": "Ashby", "sierra": "Sierra", "decagon": "Decagon",
         "harvey": "Harvey", "notion": "Notion", "ramp": "Ramp", "linear": "Linear"}
ROLE = re.compile(r"engineer|scientist|developer|machine learning|\bml\b|\bai\b|data|research|"
                  r"architect|\bsre\b|devops|security", re.IGNORECASE)
EXCLUDE = re.compile(r"manager|designer|accounting|\bGRC\b|brand|compliance|recruit|financial|sales|marketing|director|head of",
                     re.IGNORECASE)

STOP = {"the", "and", "to", "of", "a", "in", "for", "with", "you", "our", "is", "will", "we"}


class _Text(HTMLParser):
    BLOCK = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "section", "tr"}

    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "li":
            self.parts.append("\n- ")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCK or tag == "li":
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(raw: str) -> str:
    p = _Text()
    p.feed(html.unescape(raw))
    text = "".join(p.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def looks_english(text: str) -> bool:
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 150:
        return False
    return sum(w in STOP for w in words) / len(words) > 0.12


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "jd-extraction-research/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def pool():
    """Yield dicts: board, company, title, location, url, body."""
    for t in GREENHOUSE:
        try:
            jobs = get_json(f"https://boards-api.greenhouse.io/v1/boards/{t}/jobs?content=true")["jobs"]
        except Exception as e:  # noqa: BLE001
            print("skip greenhouse", t, e)
            continue
        for j in jobs:
            yield dict(board="greenhouse", token=t, company=j.get("company_name") or t,
                       title=j["title"], location=(j.get("location") or {}).get("name", ""),
                       url=j["absolute_url"], body=html_to_text(j.get("content", "")))
    for t in LEVER:
        for j in get_json(f"https://api.lever.co/v0/postings/{t}?mode=json"):
            yield dict(board="lever", token=t, company=NAMES.get(t, t.capitalize()), title=j["text"],
                       location=(j.get("categories") or {}).get("location", ""),
                       url=j["hostedUrl"], body=j.get("descriptionPlain", ""))
    for t in ASHBY:
        try:
            jobs = get_json(f"https://api.ashbyhq.com/posting-api/job-board/{t}")["jobs"]
        except Exception as e:  # noqa: BLE001
            print("skip ashby", t, e)
            continue
        for j in jobs:
            yield dict(board="ashby", token=t, company=NAMES.get(t, t.capitalize()), title=j["title"],
                       location=j.get("location", ""), url=j["jobUrl"],
                       body=j.get("descriptionPlain", ""))


def render(ad: dict) -> str:
    head = [ad["title"], ad["company"]] + ([ad["location"]] if ad["location"] else [])
    return "\n".join(head) + "\n\n" + ad["body"].strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-date", default=date.today().isoformat())
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing data/sources.json (this orphans existing labels)")
    args = ap.parse_args()
    if SOURCES.exists() and not args.force:
        sys.exit("data/sources.json exists: the committed ads are the record (job boards change "
                 "daily). Re-running would fetch different ads and orphan the labels. "
                 "Use --force only to start a new data set.")

    ads = []
    for ad in pool():
        text = render(ad)
        wanted = ROLE.search(ad["title"]) and not EXCLUDE.search(ad["title"])
        if wanted and MIN_CHARS <= len(text) <= MAX_CHARS and looks_english(text):
            ad["text"] = text
            ads.append(ad)
    print(f"{len(ads)} ads pass the filters")

    rng = random.Random(SEED)
    by_co = {}
    for ad in ads:
        by_co.setdefault(ad["token"], []).append(ad)
    picked = []
    for token in sorted(by_co):
        group = sorted(by_co[token], key=lambda a: a["url"])
        rng.shuffle(group)
        seen_titles = set()
        for ad in group:
            n_company = sum(p["token"] == token for p in picked)
            if ad["title"] in seen_titles or n_company >= PER_COMPANY:
                continue
            seen_titles.add(ad["title"])
            picked.append(ad)
    rng.shuffle(picked)
    picked = sorted(picked[:TARGET], key=lambda a: (a["token"], a["url"]))
    # Lever's descriptionPlain omits the requirements lists (they live in a separate field), so
    # those ads cannot be labelled for skills. They are picked (so file numbering is stable) but
    # not written.
    skipped = [a for a in picked if a["board"] == "lever"]

    OUT.mkdir(exist_ok=True)
    sources = {}
    for i, ad in enumerate(picked):
        if ad["board"] == "lever":
            continue
        name = f"{ad['token']}-{i:03d}-{slug(ad['title'])}"
        (OUT / f"{name}.txt").write_text(ad["text"], encoding="utf-8", newline="\n")
        sources[name] = {"company": ad["company"], "board": ad["board"], "url": ad["url"],
                         "fetched": args.fetch_date}
    SOURCES.write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print(f"skipped {len(skipped)} lever ads")
    kept = [a for a in picked if a["board"] != "lever"]
    print(f"wrote {len(kept)} ads from {len({a['token'] for a in kept})} companies to data/raw")


if __name__ == "__main__":
    main()
