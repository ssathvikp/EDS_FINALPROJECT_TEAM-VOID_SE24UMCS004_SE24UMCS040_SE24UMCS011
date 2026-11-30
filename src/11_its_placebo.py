# Exported from notebooks/11_its_placebo.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 11 · Its placebo
#
# **Question.** Falsification tests for the ChatGPT break: does the Dec 2022 jump appear only for AI-generated fakes, and does it survive leaving out each fact-checker?
#
# **Before running:** notebooks 02–04 must already have been run on the shared Drive folder `misinfo_project`
# (this notebook reads `data/processed/factchecks.csv`, `gold_labels.csv`, `labeling_rules.json` and
# `results/train_vs_val.csv`). CPU is enough (no GPU needed). Runtime about 1 min.
#
# **How to run:** open in Colab → *Runtime → Run all* → allow Google Drive access.
# Notebooks 06–12 are independent and write different files, so different people can run them at the same time.
#
# **Outputs** (in `misinfo_project/`): `results/ext6_its_placebo.csv`, `results/ext7_its_leave_one_source.csv`, `results/ext_summary_11_its_placebo.json`.
# **Send these files to Sathvik when done.**

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
NOTEBOOK = '11_its_placebo'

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
# ## 1. Falsification tests for the ChatGPT break
#
# Same segmented logistic regression as notebook 03 (monthly counts from Jan 2017, months with ≥ 10 articles,
# break at Dec 2022, robust HC1 errors).
#
# * **Placebo outcomes:** if the jump reflects generative AI, it should appear for `ai_generated` and **not** for the
#   other manipulation types.
# * **Leave one fact-checker out:** the jump should not depend on any single fact-checker (e.g. Newschecker, whose
#   share of the corpus grew).

# %%
def binomial_glm(X, k, n, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = np.clip(expit(X @ b), 1e-9, 1 - 1e-9)
        w = n * mu * (1 - mu)
        z = X @ b + (k / n - mu) / (mu * (1 - mu))
        b_new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        if np.max(np.abs(b_new - b)) < 1e-10:
            b = b_new; break
        b = b_new
    mu = np.clip(expit(X @ b), 1e-9, 1 - 1e-9)
    bread = np.linalg.inv(X.T @ ((n * mu * (1 - mu))[:, None] * X))
    meat = X.T @ (((k - n * mu) ** 2)[:, None] * X)
    m, q = X.shape
    se = np.sqrt(np.diag(bread @ meat @ bread) * m / (m - q))
    return b, se, 2 * norm.sf(np.abs(b / se))

LAUNCH = pd.Timestamp('2022-12-01')

def monthly(frame, label):
    m = frame.groupby(frame['date'].dt.to_period('M'))
    s = pd.DataFrame({'n': m.size(), 'k': m['manipulation_weak'].apply(lambda x: int((x == label).sum()))})
    s = s[s['n'] >= 10]
    s.index = s.index.to_timestamp()
    s = s[s.index >= '2017-01-01']
    s['t'] = np.arange(len(s)) / 12.0
    return s

def its_fit(series):
    after = (series.index >= LAUNCH).astype(float)
    t_after = np.where(after == 1, series['t'] - series['t'][after == 1].min(), 0.0)
    X = np.column_stack([np.ones(len(series)), series['t'], after, t_after])
    b, se, p = binomial_glm(X, series['k'].to_numpy(float), series['n'].to_numpy(float))
    ci = lambda i: (np.exp(b[i] - 1.96 * se[i]), np.exp(b[i] + 1.96 * se[i]))
    return {'pre_trend_or': np.exp(b[1]), 'jump_or': np.exp(b[2]), 'jump_ci_low': ci(2)[0], 'jump_ci_high': ci(2)[1], 'p_jump': p[2],
            'trend_change_or': np.exp(b[3]), 'trend_ci_low': ci(3)[0], 'trend_ci_high': ci(3)[1], 'p_trend_change': p[3],
            'share_before_pct': 100 * series.loc[series.index < LAUNCH, 'k'].sum() / series.loc[series.index < LAUNCH, 'n'].sum(),
            'share_after_pct': 100 * series.loc[series.index >= LAUNCH, 'k'].sum() / series.loc[series.index >= LAUNCH, 'n'].sum()}

rows = []
for label in ['ai_generated', 'edited', 'fabricated', 'out_of_context', 'satire', 'other']:
    try:
        rows.append({'outcome': label, **its_fit(monthly(df, label))})
    except np.linalg.LinAlgError:
        rows.append({'outcome': label})
placebo = pd.DataFrame(rows).round(4)
placebo.to_csv(os.path.join(RES_DIR, 'ext6_its_placebo.csv'), index=False)
SUMMARY['its_placebo_outcomes'] = placebo.to_dict('records')
print(placebo.to_string(index=False), '\n')

rows = [{'left_out': 'none', **its_fit(monthly(df, 'ai_generated'))}]
for src in sorted(df['source'].unique()):
    try:
        rows.append({'left_out': src, **its_fit(monthly(df[df['source'] != src], 'ai_generated'))})
    except np.linalg.LinAlgError:
        rows.append({'left_out': src})
loso = pd.DataFrame(rows).round(4)
loso.to_csv(os.path.join(RES_DIR, 'ext7_its_leave_one_source.csv'), index=False)
SUMMARY['its_leave_one_source'] = loso.to_dict('records')
print(loso.to_string(index=False))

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
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_11_its_placebo.json'), 'w'), indent=1)
print(f'✅ Done in {SUMMARY["runtime_seconds"]} s. Send these files to Sathvik: results/ext6_its_placebo.csv, results/ext7_its_leave_one_source.csv, results/ext_summary_11_its_placebo.json')
