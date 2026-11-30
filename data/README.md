# Dataset

A corpus of **25,198 fact-check articles** published between **April 2016 and November 2026** by four Indian
fact-checking organisations (five websites, English and Hindi), with weak labels for every article and a
400-article **human-checked gold set**.

## Sources

| Fact-checker | Site | Language | Articles | First article | Collected through |
|---|---|---|---:|---|---|
| Alt News | [altnews.in](https://www.altnews.in) | English | 5,569 | 2016-04-10 | `https://www.altnews.in/wp-json/wp/v2` |
| Alt News Hindi | [altnews.in/hindi](https://www.altnews.in/hindi/) | Hindi | 5,180 | 2017-04-02 | `https://www.altnews.in/hindi/wp-json/wp/v2` |
| Factly | [factly.in](https://factly.in) | English | 6,904 | 2017-04-15 | `https://factly.in/wp-json/wp/v2` |
| Newschecker | [newschecker.in](https://newschecker.in) | English | 3,815 | 2019-09-14 | `https://newschecker.in/wp-json/wp/v2` |
| Fact Crescendo | [english.factcrescendo.com](https://english.factcrescendo.com) | English | 3,730 | 2019-06-03 | `https://english.factcrescendo.com/wp-json/wp/v2` |
| **Total** | | | **25,198** | | all collected up to 2026-11-19 |

Two other sources were attempted and dropped: BOOM returned HTTP 403 to the scraper, and DFRAC's API returned no
articles.

## Collection process (`notebooks/01_scrape.ipynb`)

All five sites run WordPress, whose public REST API (`/wp-json/wp/v2/posts`) returns each post's title, date, full
text, categories and tags as JSON. The scraper pages through each site's posts at 100 per request, maps category and
tag IDs to names, pauses between requests (with exponential backoff on errors), and saves the raw JSON lines to `data/raw/` on Google Drive. Nothing is
collected from social media and no personal data beyond what the fact-checkers themselves published.

## Cleaning (`notebooks/02_clean_label.ipynb`)

| Step | Removed | Remaining |
|---|---:|---:|
| Raw posts from the five sites | | 33,694 |
| Duplicates (same URL, or the same title on the same site) | 32 | 33,662 |
| Posts whose title is in a script other than Latin or Devanagari (e.g., Factly's Telugu and Kannada posts) | 5,602 | 28,060 |
| Posts in non-fact-check categories (opinion, explainers, analysis, podcasts, newsletters, weekly wraps) | 2,662 | 25,398 |
| Posts from sites other than Alt News with no fact-check words (fake, false, misleading, claim, deepfake…) in categories, title or first paragraph | 200 | **25,198** |

## Fields in `factchecks.csv` (the processed corpus)

`doc_id`, `source`, `site_lang`, `url`, `date`, `year`, `title`, `claim_text` (the claim being checked, from the
title or the article's claim box), `claimed_by`, `verdict`, `tags`, `categories`, `body` (full article text),
platform flags `on_whatsapp`, `on_facebook`, `on_x_twitter`, `on_instagram`, `on_youtube`, `on_telegram`,
`on_threads`, `media_type` (video, image, audio, text, other), and two weak labels:

* `manipulation_weak`: `ai_generated`, `edited`, `fabricated`, `out_of_context`, `satire`, `other`
* `topic_weak`: `politics`, `communal`, `health`, `scam_finance`, `entertainment_sports`, `international`,
  `disaster_accident`, `other`

Weak labels come from ordered keyword rules over the title, tags and verdict, where the first matching rule wins (the
rules are in notebook 02 and are saved as `labeling_rules.json`).

## Gold set (`gold_set.csv`, included here)

400 English fact-checks drawn **stratified by weak manipulation label**, so every class is represented and the
precision of each rule can be estimated without bias. Each item was pre-labelled by an AI assistant (Claude) and
then reviewed by the team, who changed no labels. Blind re-labelling of a subset by two team members gave Cohen's κ
of 0.91/0.89 (manipulation/topic) for one and 0.45/0.56 for the other, so the gold labels are reliable but not
error-free. This file is the test set for every model result in the report.

| Column | Meaning |
|---|---|
| `doc_id`, `date`, `source`, `url` | identify the article (open the URL to read it) |
| `gold_manipulation` | out_of_context 133 · fabricated 69 · other 60 · edited 52 · ai_generated 50 · satire 36 |
| `gold_topic` | one of the eight topics above |

## Availability

The **full article text is not redistributed** in this repository: it belongs to the fact-checking organisations.
Anyone can rebuild the identical corpus by running notebooks 01 and 02, which use only the public WordPress API
endpoints listed above. Article counts will grow slightly if run after 19 November 2026; filter by date to
reproduce our numbers. All derived results (tables, per-year counts, model outputs) are in `results/`.

## References for the data sources

* Alt News: https://www.altnews.in · Factly: https://factly.in · Newschecker: https://newschecker.in ·
  Fact Crescendo: https://english.factcrescendo.com
* WordPress REST API reference: https://developer.wordpress.org/rest-api/reference/posts/
