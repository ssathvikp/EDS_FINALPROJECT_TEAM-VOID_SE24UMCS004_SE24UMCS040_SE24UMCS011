# Exported from notebooks/10_corrected_prevalence.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 10 · Corrected prevalence
#
# **Question.** What is the AI-generated share once the keyword rules' false positives AND misses are corrected using the gold set (design-based estimate with bootstrap CIs)?
#
# **Before running:** notebooks 02–04 must already have been run on the shared Drive folder `misinfo_project`
# (this notebook reads `data/processed/factchecks.csv`, `gold_labels.csv`, `labeling_rules.json` and
# `results/train_vs_val.csv`). CPU is enough (no GPU needed). Runtime about 1–2 min.
#
# **How to run:** open in Colab → *Runtime → Run all* → allow Google Drive access.
# Notebooks 06–12 are independent and write different files, so different people can run them at the same time.
#
# **Outputs** (in `misinfo_project/`): `results/ext5_corrected_prevalence.csv`, `results/ext_summary_10_corrected_prevalence.json`.
# **Send these files to Sathvik when done.**

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
NOTEBOOK = '10_corrected_prevalence'

# %%
import os, re, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.stats import norm, binomtest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import accuracy_score, f1_score, average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')

# Where is the shared project folder? Leave PROJECT_DIR = '' to search Google Drive automatically,
# or paste the folder path here (the folder that contains data/processed/factchecks.csv).
PROJECT_DIR = os.environ.get('PROJECT_DIR', '')

def find_project_dir():
    import glob
    target = os.path.join('data', 'processed', 'factchecks.csv')
    names = ['misinfo_project', 'misinfo', 'misinfo-project']
    roots = ['/content/drive/MyDrive', '/content/drive/My Drive', '/content/drive/Shareddrives']
    for r in roots:                                   # the usual places first
        for n in names:
            if os.path.exists(os.path.join(r, n, target)):
                return os.path.join(r, n)
    # then search up to 4 folders deep, including folders shared with you and added as a shortcut
    for depth in range(1, 5):
        for base in ['/content/drive/MyDrive', '/content/drive/Shareddrives', '/content/drive/.shortcut-targets-by-id']:
            hits = glob.glob(os.path.join(base, *(['*'] * depth), target))
            if hits:
                return os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    return None

if not PROJECT_DIR:
    PROJECT_DIR = find_project_dir()
if not PROJECT_DIR or not os.path.exists(os.path.join(PROJECT_DIR, 'data', 'processed', 'factchecks.csv')):
    raise FileNotFoundError(
        'Could not find the project folder (the one containing data/processed/factchecks.csv).\n'
        'If the folder was SHARED with you: open drive.google.com -> "Shared with me" -> right-click the folder -> '
        'Organize -> "Add shortcut" -> My Drive. Then re-run this notebook (Runtime -> Restart and run all).\n'
        'Or paste the folder path into PROJECT_DIR above, e.g. /content/drive/MyDrive/misinfo_project')
print('Project folder:', PROJECT_DIR)
PROC_DIR = os.path.join(PROJECT_DIR, 'data', 'processed')
FIG_DIR = os.path.join(PROJECT_DIR, 'figures')
RES_DIR = os.path.join(PROJECT_DIR, 'results')
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)
SEED = 42
N_BOOT = 2000
rng = np.random.default_rng(SEED)
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'font.size': 9})
T0 = time.time()

df = pd.read_csv(os.path.join(PROC_DIR, 'factchecks.csv'), parse_dates=['date'])
for c in ('title', 'claim_text', 'body', 'tags'):
    df[c] = df[c].fillna('')
rules = json.load(open(os.path.join(PROC_DIR, 'labeling_rules.json'), encoding='utf-8'))
gold = pd.read_csv(os.path.join(PROC_DIR, 'gold_labels.csv'))
TASKS = {'manipulation': 'manipulation_weak', 'topic': 'topic_weak'}
GOLD_COL = {'manipulation': 'gold_manipulation', 'topic': 'gold_topic'}
SUMMARY = {'notebook': NOTEBOOK}
lang_col = 'site_lang' if 'site_lang' in df.columns else 'lang'
FULL_YEARS = sorted(y for y, n in df['year'].value_counts().items() if n >= 50)
print(f'{len(df):,} fact-checks, {len(gold)} gold items')

# %% [markdown]
# ## 0. Same split and models as notebook 04
#
# The train/validation split, features and regularisation strengths are copied from 04 so the numbers line up
# with the paper. C is read from `results/train_vs_val.csv` (written by 04); if that file is missing we use the
# values chosen in our final run.

# %%
test_all = df.merge(gold, on='doc_id')                      # gold items with all their metadata
pool = df[~df['doc_id'].isin(test_all['doc_id'])]
pool = pool[pool['claim_text'].str.len() >= 20]
strat = pool['manipulation_weak'] if pool['manipulation_weak'].value_counts().min() >= 2 else None
train, val = train_test_split(pool, test_size=0.1, random_state=SEED, stratify=strat)
test = test_all[test_all['claim_text'].str.len() >= 20].reset_index(drop=True)
print(f'train {len(train)} | validation {len(val)} | gold test {len(test)}')

BEST_C = {('manipulation', 'tfidf_lr'): 2.0, ('topic', 'tfidf_lr'): 8.0,
          ('manipulation', 'tfidf_wordchar_svm'): 0.1, ('topic', 'tfidf_wordchar_svm'): 0.5}
tv_path = os.path.join(RES_DIR, 'train_vs_val.csv')
if os.path.exists(tv_path):
    for _, r in pd.read_csv(tv_path).iterrows():
        BEST_C[(r['task'], r['model'])] = float(r['C'])
print('C values:', BEST_C)

def tfidf_word():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True,
                           token_pattern=r'(?u)[\wऀ-ॿ]{2,}')

def tfidf_char():
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=80000, sublinear_tf=True)

def make_model(name, task):
    C = BEST_C[(task, name)]
    if name == 'tfidf_lr':
        return make_pipeline(tfidf_word(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced'))
    if name == 'tfidf_wordchar_svm':
        return make_pipeline(make_union(tfidf_word(), tfidf_char()), LinearSVC(C=C, class_weight='balanced'))
    raise ValueError(name)

def keyword_predict(texts, task):
    out = []
    for t in texts.str.lower():
        label = 'other'
        for name, pattern in rules[task]:
            if re.search(pattern, t, flags=re.I):
                label = name
                break
        out.append(label)
    return np.array(out)

def mf1(y, p):
    return f1_score(y, p, average='macro', zero_division=0)

def class_f1(y, p, label):
    return f1_score(np.asarray(y) == label, np.asarray(p) == label, zero_division=0)

def paired_boot(y, p1, p2, metric=mf1, n=N_BOOT):
    """Paired bootstrap of metric(p1) - metric(p2) on the same test items: (diff, 95% CI low, high, two-sided p)."""
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    d0 = metric(y, p1) - metric(y, p2)
    diffs = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs[b] = metric(y[i], p1[i]) - metric(y[i], p2[i])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return d0, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), p

def boot_ci(y, p, metric=mf1, n=N_BOOT):
    y, p = np.asarray(y), np.asarray(p)
    vals = [metric(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)

# %% [markdown]
# ## 1. AI share corrected for rule errors (design-based estimate)
#
# The keyword rules flag too many items as AI (precision < 1) and miss a few (recall < 1). The gold set was drawn
# **stratified by weak label**, so for each weak label *s* we know the fraction *q_s* of its items that are truly
# AI-generated. The corrected share in a period is
#
# p_corr = Σ_s (N_s / N) · q_s
#
# where N_s is the number of articles in the period with weak label *s*. This corrects false positives (q_ai < 1)
# **and** misses (q_s > 0 for other labels). Because AI fakes barely existed before 2023, the rule error rates are
# estimated separately for **two eras** (articles before 2023 and from 2023), so misses found in 2024–26 gold items
# are not projected back onto 2016–2022. A version with one pooled set of rates is kept as a sensitivity check.
# The 95% CI comes from a bootstrap that resamples gold items within each stratum × era.
# Gold items are English, so we report all articles and English sites only.

# %%
YEAR_MIN_N = 50
year_n = df['year'].value_counts()
FULL_YEARS = sorted(y for y, n in year_n.items() if n >= YEAR_MIN_N)
labels = sorted(df['manipulation_weak'].unique())
ERA_CUT = 2023
era = lambda years: np.where(np.asarray(years) >= ERA_CUT, 'from2023', 'pre2023')
g = test_all[['doc_id', 'year', 'manipulation_weak', 'gold_manipulation']].copy()
g['is_ai'] = (g['gold_manipulation'] == 'ai_generated').astype(float)
g['era'] = era(g['year'])
MIN_CELL = 5
cells = {}
for s in labels:
    pooled = g.loc[g['manipulation_weak'] == s, 'is_ai'].to_numpy()
    for e in ('pre2023', 'from2023'):
        v = g.loc[(g['manipulation_weak'] == s) & (g['era'] == e), 'is_ai'].to_numpy()
        cells[(s, e)] = v if len(v) >= MIN_CELL else pooled      # too few gold items in a cell: use the pooled stratum
cells_pooled = {(s, e): g.loc[g['manipulation_weak'] == s, 'is_ai'].to_numpy() for s in labels for e in ('pre2023', 'from2023')}
print('gold items and fraction truly AI per weak label x era:')
print(pd.DataFrame({f'{s} | {e}': {'n': len(v), 'q': round(v.mean(), 3) if len(v) else None} for (s, e), v in cells.items()}).T.to_string())

def periods(frame):
    out = {str(y): frame[frame['year'] == y] for y in FULL_YEARS}
    out['up to 2022'] = frame[frame['year'] <= 2022]
    out['2024+'] = frame[frame['year'] >= 2024]
    return out

def corrected(frame, q):
    n = frame.groupby([era(frame['year']), frame['manipulation_weak']]).size()
    return sum(cnt * q.get((s, e), 0.0) for (e, s), cnt in n.items()) / len(frame)

def boot(cellset):
    return [{c: (v[rng.integers(0, len(v), len(v))].mean() if len(v) else 0.0) for c, v in cellset.items()} for _ in range(N_BOOT)]

q_hat = {c: (v.mean() if len(v) else 0.0) for c, v in cells.items()}
q_pool = {c: (v.mean() if len(v) else 0.0) for c, v in cells_pooled.items()}
boot_q, boot_pool = boot(cells), boot(cells_pooled)
prec_ai = g.loc[g['manipulation_weak'] == 'ai_generated', 'is_ai'].mean()

rows = []
lang_col = 'site_lang' if 'site_lang' in df.columns else 'lang'
for subset_name, frame in [('all', df), ('english_sites', df[df[lang_col] == 'en'])]:
    for pname, pf in periods(frame).items():
        if len(pf) == 0:
            continue
        naive = (pf['manipulation_weak'] == 'ai_generated').mean()
        bs, bp = [corrected(pf, q) for q in boot_q], [corrected(pf, q) for q in boot_pool]
        rows.append({'subset': subset_name, 'period': pname, 'n': len(pf),
                     'naive_pct': round(100 * naive, 2), 'precision_adjusted_pct': round(100 * naive * prec_ai, 2),
                     'corrected_pct': round(100 * corrected(pf, q_hat), 2),
                     'corrected_ci_low': round(100 * np.percentile(bs, 2.5), 2), 'corrected_ci_high': round(100 * np.percentile(bs, 97.5), 2),
                     'corrected_pooled_rates_pct': round(100 * corrected(pf, q_pool), 2),
                     'pooled_ci_low': round(100 * np.percentile(bp, 2.5), 2), 'pooled_ci_high': round(100 * np.percentile(bp, 97.5), 2)})
prev = pd.DataFrame(rows)
prev.to_csv(os.path.join(RES_DIR, 'ext5_corrected_prevalence.csv'), index=False)
SUMMARY['corrected_prevalence'] = {'q_by_label_era': {f'{s}|{e}': round(float(v), 4) for (s, e), v in q_hat.items()},
                                   'n_by_label_era': {f'{s}|{e}': int(len(v)) for (s, e), v in cells.items()},
                                   'gold_counts_by_label_era': g.groupby(['manipulation_weak', 'era']).size().rename('n').reset_index().to_dict('records'),
                                   'table': prev.to_dict('records')}
print(prev.to_string(index=False))

# %% [markdown]
# ## Save everything

# %%
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o

SUMMARY['runtime_seconds'] = round(time.time() - T0)
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_10_corrected_prevalence.json'), 'w'), indent=1)
print(f'✅ Done in {SUMMARY["runtime_seconds"]} s. Send these files to Sathvik: results/ext5_corrected_prevalence.csv, results/ext_summary_10_corrected_prevalence.json')
