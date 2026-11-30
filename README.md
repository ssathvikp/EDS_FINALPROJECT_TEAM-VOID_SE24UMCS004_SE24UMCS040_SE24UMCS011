# Mapping Misinformation in India: What Gets Faked, and Is AI Making It Worse?

**CS5113 Final Project · Mahindra University · Team VOID** (SE24UMCS004 · SE24UMCS040 · SE24UMCS011)

📄 **Report:** [`report/Mapping_Misinformation_in_India_CS5113_Paper.pdf`](report/Mapping_Misinformation_in_India_CS5113_Paper.pdf) (10 pages, LaTeX source in [`report/latex/`](report/latex/))
🎥 **Demonstration video:** _link to be added_

---

## 1. Project overview

India has one of the world's largest misinformation problems, and generative AI (ChatGPT was released on 30 Nov 2022,
followed by image, video and voice generators) is widely expected to make it worse. Most evidence for that is
anecdotal. We built a **decade-long dataset of 25,198 Indian fact-checks (2016–2026, English and Hindi)** and use it to
answer three questions:

* **RQ1 · Is AI making it worse?** How has the share of fact-checks about AI-generated content changed, and did it change
  when ChatGPT was released?
* **RQ2 · What gets faked?** Which manipulation types (AI-generated, edited, fabricated, out-of-context, satire) and
  topics dominate, and how do they combine?
* **RQ3 · Can it be automated?** How well can a model label a new claim's manipulation type and topic from its text, and
  can we retrieve earlier fact-checks of the same claim?

**Key findings**

* AI-generated content went from **0.10% of fact-checks up to 2022 to 11.46% in 2024–2026**, or **8.7%
  (7.3–10.2%) after correcting for labelling errors** with a human-checked gold set. The rise appears inside every one
  of the four fact-checkers.
* An interrupted time-series model finds **no trend before ChatGPT and an 18.5-fold jump in the odds** at its release
  (95% CI 4.4–78.0). The jump appears **only for AI content** (placebo tests on the five other manipulation types) and
  survives leaving out any single fact-checker.
* **Out-of-context media is still the biggest problem** (37–41% of fact-checks every year since 2022, against 14%
  AI-generated in 2026). AI fakes over-represent images, international news, entertainment and scams, and reach the
  Hindi site about two years later than the English sites.
* From the claim text alone, **TF-IDF + logistic regression reaches macro-F1 0.55 (manipulation type) and 0.61
  (topic)**, triple the keyword rules for type and equal to a fine-tuned MuRIL transformer. But a model trained only on
  pre-2024 claims finds **none** of the 2024–2026 AI fakes, so such models must be retrained as fakes change.
* Character TF-IDF retrieves the earlier fact-check of the same claim at rank 1 for **53%** of queries, ahead of
  multilingual sentence embeddings (35%). This powers the **"Has this been fact-checked?" demo**.

---

## 2. Repository structure

```
├── README.md                     this file
├── requirements.txt              libraries (Colab already has most of them)
├── notebooks/                    the 12 notebooks we ran in Google Colab, with their outputs
│   ├── 01_scrape.ipynb             data collection (WordPress REST API)
│   ├── 02_clean_label.ipynb        cleaning, weak labels, gold set, label-quality checks
│   ├── 03_analysis.ipynb           EDA, trends, interrupted time series, topic × manipulation
│   ├── 04_models.ipynb             classifiers, baselines, ablations, error analysis
│   ├── 05_demo.ipynb               claim retrieval benchmark, recycled claims, search demo
│   ├── 06_significance.ipynb       paired significance tests between models
│   ├── 07_temporal.ipynb           train on the past, test on 2024–2026
│   ├── 08_cross_source.ipynb       leave one fact-checker out
│   ├── 09_ai_triage.ipynb          ranking AI-generated claims (AP, ROC-AUC, top-k)
│   ├── 10_corrected_prevalence.ipynb  AI share corrected for rule errors with the gold set
│   ├── 11_its_placebo.ipynb        falsification tests for the ChatGPT break
│   ├── 12_ai_profile.ipynb         AI fakes by language, format, topic, platform
│   └── 13_new_findings_extension.ipynb  extension written after the report (not yet run; see §7)
├── src/                          plain-Python export of every notebook (for reading and diffing)
├── data/
│   ├── README.md                 dataset documentation: sources, collection, cleaning, fields, availability
│   └── gold_set.csv              the 400-item human-checked test set (IDs, URLs, labels)
├── results/                      every table and summary produced by notebooks 01–05 (CSV/JSON)
│   ├── robustness/               results of notebooks 06–12
│   └── run_notebooks/            every notebook run we did, with outputs (final and earlier runs)
├── figures/
│   ├── notebook_figures/         figures saved by the notebooks
│   └── paper_figures/            figures as drawn for the report
└── report/                       final report (PDF) and its LaTeX source
```

---

## 3. Dataset

Full documentation: **[`data/README.md`](data/README.md)**.

| Fact-checker | Language | Articles | Period |
|---|---|---:|---|
| [Alt News](https://www.altnews.in) | English | 5,569 | 2016-04 to 2026-11 |
| [Alt News Hindi](https://www.altnews.in/hindi/) | Hindi | 5,180 | 2017-04 to 2026-11 |
| [Factly](https://factly.in) | English | 6,904 | 2017-04 to 2026-11 |
| [Newschecker](https://newschecker.in) | English | 3,815 | 2019-09 to 2026-11 |
| [Fact Crescendo](https://english.factcrescendo.com) | English | 3,730 | 2019-06 to 2026-11 |
| **Total** | | **25,198** | |

* **Collection:** each site's public WordPress REST API (`/wp-json/wp/v2/posts`), 100 posts per request with polite
  delays. BOOM (HTTP 403) and DFRAC (empty API) were attempted and dropped.
* **Cleaning:** 33,694 raw posts → 32 duplicates removed → 5,602 posts in other scripts (Telugu, Kannada, …) →
  2,662 non-fact-check posts (opinion, explainers, podcasts…) → 200 posts with no fact-check vocabulary →
  **25,198 fact-checks**.
* **Labels:** every article gets a weak **manipulation type** (6 classes) and **topic** (8 classes) from ordered keyword
  rules. A **400-item gold set**, stratified by weak label, is the test set for all models
  ([`data/gold_set.csv`](data/gold_set.csv)). On it, the AI-generated rule has precision 0.73 and recall 0.96.
* **Availability:** the article text belongs to the fact-checkers, so it is not redistributed here. Notebooks 01–02
  rebuild the identical corpus from the public endpoints.

---

## 4. Methodology and how to run

### Pipeline

| Notebook | What it does | Main outputs |
|---|---|---|
| 01 | Scrapes the five sites through the WordPress API, with retries and backoff | `data/raw/*.jsonl` |
| 02 | Cleans, deduplicates, extracts claim, platforms, media type; weak labels; builds and checks the gold set | `factchecks.csv`, `gold_labels.csv`, `labeling_rules.json` |
| 03 | EDA; yearly AI share with Wilson CIs; Kendall trend test; per-fact-checker Fisher tests; segmented logistic regression at ChatGPT's release (robust HC1 errors) with a break-date search; topic × manipulation χ² and residuals; 2024 election window | `ai_share_by_year_ci.csv`, `analysis_summary.json`, figures 1–8, 11 |
| 04 | Majority and keyword-rule baselines; TF-IDF + logistic regression; word+char TF-IDF + linear SVM; fine-tuned MuRIL; C tuned on a validation split; tested on the gold set; ablations (input field, features, training size, languages); error analysis | `table2_main_results.csv`, `table3_ablations.csv`, `train_vs_val.csv`, `errors_*.csv`, figures 9–10 |
| 05 | Claim retrieval: char TF-IDF vs multilingual MiniLM embeddings (recall@k, MRR); recycled-claim detection with a hand check; `search()` demo | `table4_retrieval.csv`, `table5_recycling.csv`, figure 12, demo |
| 06–12 | Robustness: paired significance tests; temporal and cross-fact-checker generalisation; AI-claim ranking; gold-set-corrected AI prevalence; placebo and leave-one-out tests for the break; AI-fake profile | `results/robustness/` |

### How to run

1. Copy the `notebooks/` folder to Google Drive and create a Drive folder **`misinfo_project`** (notebooks 06–13 find
   it automatically, even when it is shared with you, once it is added to *My Drive* as a shortcut).
2. Open each notebook in **Google Colab** and choose **Runtime → Run all**, in order **01 → 05**. Each one mounts
   Google Drive and reads the previous notebook's outputs from `misinfo_project/`.
   * 01 scrapes politely with pauses between requests, so it is the slowest step; 02–03 run on CPU.
   * 04 fine-tunes MuRIL and needs a GPU (**Runtime → Change runtime type → T4 GPU**). Set
     `RUN_TRANSFORMER = False` to skip it on CPU.
   * 05 encodes 25k titles with MiniLM; a GPU makes this much faster.
3. Notebooks **06–12** are independent of each other: run them in any order after 04 (CPU only; each finished in
   under 7 minutes in our runs).
4. Every notebook writes its tables to `misinfo_project/results/` and figures to `misinfo_project/figures/`.

### Dependencies

Python 3 on Google Colab. Main libraries: `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`,
`requests`, `beautifulsoup4`, `openpyxl`, `torch`, `transformers` (`google/muril-base-cased`) and
`sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`). See [`requirements.txt`](requirements.txt).
All statistics (Wilson intervals, segmented logistic regression with HC1 errors, bootstrap CIs) are implemented
directly with `numpy`/`scipy`.

---

## 5. Results and analysis

### RQ1 · Is AI making it worse?

| Year | Fact-checks | AI-generated | Share (95% Wilson CI) |
|---|---:|---:|---|
| 2017 | 435 | 0 | 0.00% (0.00–0.88) |
| 2018 | 943 | 4 | 0.42% (0.17–1.09) |
| 2019 | 2,796 | 2 | 0.07% (0.02–0.26) |
| 2020 | 3,338 | 0 | 0.00% (0.00–0.12) |
| 2021 | 2,737 | 2 | 0.07% (0.02–0.27) |
| 2022 | 3,204 | 5 | 0.16% (0.07–0.37) |
| 2023 | 2,800 | 47 | 1.68% (1.27–2.23) |
| 2024 | 3,083 | 171 | 5.55% (4.79–6.41) |
| 2025 | 3,625 | 532 | **14.68%** (13.56–15.87) |
| 2026 (to 19 Nov) | 2,235 | 322 | **14.41%** (13.01–15.92) |

<p align="center"><img src="figures/notebook_figures/fig11_chatgpt_break.png" width="48%"> <img src="figures/paper_figures/fig_ext_its.png" width="42%"></p>

* **Trend:** Kendall τ = 0.71 (p < 10⁻²⁴). Up to 2022, 0.10% (0.06–0.17%); in 2024–2026, 11.46% (10.82–12.14%).
* **Break at ChatGPT's release (segmented logistic regression):** pre-release trend odds ratio 1.07 per year (p = 0.82,
  no trend), **level jump 18.5 (4.4–78.0, p = 7×10⁻⁵)**, post-release trend change 1.84 (p = 0.054).
* **Falsification (right figure):** the five other manipulation types show jumps of 0.86–1.63 (none significant
  after a Bonferroni correction). Leaving out any one fact-checker keeps the jump at 16.3–25.2, or 6.3 (1.9–21.5)
  without Alt News, which supplies most early data.
* **Within every fact-checker** (Fisher's exact test, up to 2022 vs 2024+): Newschecker 0.17% → 27.21%, Factly
  0.08% → 11.82%, Alt News 0.10% → 4.50%, Fact Crescendo 0.00% → 3.41% (all p < 10⁻¹³).
* **Correcting for label errors:** the gold set shows that 73% of rule-flagged AI items are truly AI and that the rules
  miss a few. A stratified correction gives **8.74% (7.29–10.19%)** for 2024–2026 and 9.63% on English sites.

### RQ2 · What gets faked?

| Year | AI-generated | Edited | Fabricated | Out-of-context | Satire | Other |
|---|---:|---:|---:|---:|---:|---:|
| 2018 | 0.4 | 7.8 | 6.5 | 14.7 | 2.4 | 68.1 |
| 2020 | 0.0 | 7.8 | 1.7 | 34.7 | 1.2 | 54.6 |
| 2022 | 0.2 | 13.4 | 1.8 | 37.4 | 1.8 | 45.4 |
| 2024 | 5.5 | 12.8 | 1.8 | 37.5 | 1.7 | 40.6 |
| 2026 | 14.4 | 8.1 | 1.5 | **40.5** | 1.2 | 34.3 |

(% of each year's fact-checks; full table in `results/manipulation_by_year_pct.csv`.)

<p align="center"><img src="figures/notebook_figures/fig6_topic_x_manipulation.png" width="45%"> <img src="figures/paper_figures/fig_ext_profile.png" width="52%"></p>

* **Out-of-context media dominates** and is still growing. AI content rises as **edited** content falls (12.8% → 8.1%),
  consistent with generation replacing part of manual editing.
* **Topic × manipulation** is not independent (χ² = 2,011, Cramér's V = 0.13). The strongest links (standardised
  residuals, left figure) are disaster footage shared out of context (+20.5) and edited political media (+18.0). AI
  content is over-represented in international (+7.7), entertainment (+6.6) and scam (+5.9) claims and
  under-represented in communal claims (−6.6).
* **2024 Lok Sabha election:** politics was 46.7% of fact-checks during the campaign window against 15.7% otherwise
  (χ² = 446).
* **Profile of AI fakes (2023–2026):** compared with other fakes, AI fakes are twice as often still images (26% vs 14%)
  and over-represent international news (23% vs 17%), entertainment (7% vs 3%) and scams (6% vs 3%). They are less
  often communal (12% vs 23%). The **Hindi site lags** the English ones by about two years: its AI share reached 6.2%
  only in 2026, a level the English sites passed in 2024 (16.5% in 2025).

### RQ3 · Can it be automated? Classification on the 400-item gold set

| Model (input: claim text) | Type accuracy | **Type macro-F1** | Topic accuracy | **Topic macro-F1** |
|---|---:|---:|---:|---:|
| Majority class (baseline) | 0.150 | 0.044 | 0.135 | 0.030 |
| Keyword rules (baseline) | 0.198 | 0.184 | 0.615 | 0.588 |
| TF-IDF + logistic regression | **0.568** | **0.550** | 0.638 | **0.614** |
| Word+char TF-IDF + linear SVM | 0.553 | 0.521 | **0.640** | 0.610 |
| MuRIL (fine-tuned transformer) | 0.393 | 0.294 | 0.613 | 0.588 |

<p align="center"><img src="figures/notebook_figures/fig10_confusion_manipulation.png" width="46%"> <img src="figures/notebook_figures/fig9_learning_curve.png" width="44%"></p>

* **Comparison with baselines:** learned models **triple** the keyword rules for manipulation type (+0.357 macro-F1,
  paired bootstrap CI 0.29–0.42, McNemar p < 10⁻³⁰). For topic the claim usually names the subject, so the gain over
  rules is not significant (+0.019, p = 0.37). LR and SVM are statistically indistinguishable. Bootstrap 95% CIs for LR:
  type [0.49, 0.60], topic [0.55, 0.67].
* **MuRIL underperforms** on type (0.29). It was fine-tuned on the same noisy weak labels and short claims, where the
  linear models proved more robust; we ran it with one seed, so this is indicative rather than conclusive.
* **Overfitting and label noise:** training macro-F1 is 0.84 (type) and 0.99 (topic) against 0.39/0.76 on validation.
  Validation uses weak labels, so it understates gold-set performance for type.
* **Ablations:** using the **title** instead of the claim raises type macro-F1 to 0.72, because titles often state the
  verdict ("…is AI-generated"), so we deliberately evaluate on the claim. The learning curve is still rising (0.29 → 0.52
  from 10% → 100% of data), so more data would help. Hindi training data has no measurable effect on English test items.
* **Generalisation (notebooks 07–08):** trained only on pre-2024 claims, LR scores 0.317 vs 0.477 on 2024–2026 gold
  items and **finds none of the AI fakes** (AI-class F1 0.00 vs 0.65), because it saw only 52 AI examples. For a
  fact-checker it never saw, type macro-F1 drops from 0.50 to 0.42 on average, while topic transfers (0.60 vs 0.59).
* **Ranking AI claims for review (notebook 09):** LR's AI probability gives average precision 0.65 (CI 0.51–0.79) and
  ROC-AUC 0.90. The top 100 of 400 gold claims contain 43 of the 50 AI fakes.

### RQ3 · Retrieval of earlier fact-checks and the demo

| Method | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| Character TF-IDF | **0.529** | **0.749** | **0.795** | **0.629** |
| Multilingual MiniLM embeddings | 0.346 | 0.545 | 0.612 | 0.440 |

<p align="center"><img src="figures/notebook_figures/DEMO_screenshot.png" width="80%"></p>

The demo (`search()` in notebook 05) takes any claim, in English or Hindi, and returns the most similar earlier
fact-checks with date, site and link. Above, an English query about a "remove reservation" video returns the Hindi
fact-check first, its English twin from a day earlier second, and 2019 checks of the same narrative after them.

**Recycled claims:** at similarity ≥ 0.85, 4.9% of fact-checks resemble one published at least 30 days earlier. A hand
check shows that pairs under 30 days apart are the same claim 85% of the time (parallel checking), but pairs 30+ days
apart are the same claim only 9–15% of the time. **True recycling is therefore about 0.4–0.7%**, and the raw
resurfacing rate should not be read as recycling.

### Key observations

1. AI-generated misinformation is real and growing fast, but it is still a minority: **out-of-context media remains
   the main problem** for Indian fact-checkers.
2. The timing of the rise matches ChatGPT's release and survives placebo, leave-one-out and label-error checks. The
   design shows timing, not cause: image, video and voice generators improved over the same period.
3. Simple, transparent models (TF-IDF + linear classifiers) beat a fine-tuned transformer on this task and are
   good enough for **triage**, not for verdicts. They must be retrained regularly to keep up with new kinds of fakes.

### Limitations

Fact-check counts measure what fact-checkers chose to check, not what people saw. Weak labels are noisy (the gold-set
correction handles this for the AI share). The gold set is English only and was AI-pre-labelled before team review.
Two large fact-checkers (BOOM, DFRAC) could not be scraped. 2026 is a partial year. A rerun of the LR model in
notebooks 06–09 gave macro-F1 0.541/0.607 instead of 0.550/0.614, most likely because of a library update in Colab.

---

## 6. Project demonstration video

🎥 _Link to be added._ (The video will walk through the problem, dataset, methodology, results and the live search demo.)

---

## 7. Extension in progress (not part of the report)

[`notebooks/13_new_findings_extension.ipynb`](notebooks/13_new_findings_extension.ipynb) was written after the report
was finalised and **has not been run yet**, so none of its results are claimed here. It adds:

* **The liar's dividend:** how often fact-checkers had to defend **genuine** media falsely dismissed as "AI".
* **Duplicated effort:** how often several organisations debunk the same claim, and who is first.
* **How fakes are proven:** evidence types, AI detectors, watermarks and verdict certainty for AI vs other fakes.
* **Automatic validation** with open language models running in Colab (Qwen2.5-7B, Phi-3.5-mini), first tested
  against the 400-item gold set.

---

## References (selected)

* Dufour, N. et al. (2024). *AMMeBa: A large-scale survey and dataset of media-based misinformation in-the-wild.* arXiv:2405.11697.
* Vosoughi, S., Roy, D., Aral, S. (2018). The spread of true and false news online. *Science* 359(6380).
* Simon, F. M., Altay, S., Mercier, H. (2023). Misinformation reloaded? Fears about the impact of generative AI on misinformation are overblown. *HKS Misinformation Review*.
* Garimella, K., Eckles, D. (2020). Images and misinformation in political groups: Evidence from WhatsApp in India. *HKS Misinformation Review*.
* Khanuja, S. et al. (2021). MuRIL: Multilingual representations for Indian languages. arXiv:2103.10730.
* Reimers, N., Gurevych, I. (2020). Making monolingual sentence embeddings multilingual using knowledge distillation. *EMNLP*.
* Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA* 22(158).

The full reference list (25 items) is in the report.

## Use of existing resources and AI assistance

The data come from the public websites of the fact-checkers listed above. Pre-trained models: MuRIL (Google) and
paraphrase-multilingual-MiniLM-L12-v2 (Sentence-Transformers). An AI assistant (Claude) pre-labelled the gold set
before team review and assisted with analysis code and drafting. All code was run by the team in Google Colab, and
the final results come from the runs of 20–24 November 2026.
