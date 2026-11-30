# Exported from notebooks/06_significance.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 06 · Significance
#
# **Question.** Are the differences between the models on the 400-item gold set statistically significant (McNemar exact test and paired bootstrap of macro-F1)?
#
# **Before running:** notebooks 02–04 must already have been run on the shared Drive folder `misinfo_project`
# (this notebook reads `data/processed/factchecks.csv`, `gold_labels.csv`, `labeling_rules.json` and
# `results/train_vs_val.csv`). CPU is enough (no GPU needed). Runtime about 3–6 min.
#
# **How to run:** open in Colab → *Runtime → Run all* → allow Google Drive access.
# Notebooks 06–12 are independent and write different files, so different people can run them at the same time.
#
# **Outputs** (in `misinfo_project/`): `results/ext1_significance.csv`, `results/ext_summary_06_significance.json`.
# **Send these files to Sathvik when done.**

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
NOTEBOOK = '06_significance'
MODELS_NEEDED = ['tfidf_lr', 'tfidf_wordchar_svm']   # models fitted in section 1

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
# ## 1. Reproduce the main results
#
# If these numbers match `table2_main_results.csv`, everything below is comparable with the paper.

# %%
models, preds, probs = {}, {}, {}
for task, weak_col in TASKS.items():
    for name in MODELS_NEEDED:
        t = time.time()
        m = make_model(name, task).fit(train['claim_text'], train[weak_col])
        models[(task, name)] = m
        preds[(task, name)] = m.predict(test['claim_text'])
        print(f'{task:12s} {name:20s} gold macro-F1 {mf1(test[GOLD_COL[task]], preds[(task, name)]):.3f}  ({time.time()-t:.0f}s)')
    preds[(task, 'keyword_rules')] = keyword_predict(test['claim_text'], task)
    preds[(task, 'majority')] = DummyClassifier(strategy='most_frequent').fit(
        train['claim_text'], train[weak_col]).predict(test['claim_text'])

main_path = os.path.join(RES_DIR, 'table2_main_results.csv')
if os.path.exists(main_path):
    ref = pd.read_csv(main_path).set_index(['task', 'model'])['macro_f1']
    for (task, name) in [k for k in preds if k[1] in ('tfidf_lr', 'tfidf_wordchar_svm')]:
        if (task, name) in ref.index:
            now = mf1(test[GOLD_COL[task]], preds[(task, name)])
            ok = abs(now - ref[(task, name)]) < 0.005
            print(f'{"✅" if ok else "⚠️ "} {task} {name}: now {now:.3f}, table2 {ref[(task, name)]:.3f}')

# %% [markdown]
# ## 2. Are the differences between models significant?
#
# Two paired tests on the same 400 gold items:
# * **McNemar's exact test** on which items each model gets right (accuracy);
# * a **paired bootstrap** of the macro-F1 difference (2,000 resamples of the gold set).

# %%
rows = []
for task in TASKS:
    y = test[GOLD_COL[task]].to_numpy()
    for a, b in [('tfidf_lr', 'tfidf_wordchar_svm'), ('tfidf_lr', 'keyword_rules'),
                 ('tfidf_wordchar_svm', 'keyword_rules'), ('tfidf_lr', 'majority')]:
        pa, pb = preds[(task, a)], preds[(task, b)]
        only_a = int(((pa == y) & (pb != y)).sum()); only_b = int(((pa != y) & (pb == y)).sum())
        p_mc = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        d, lo, hi, p_bs = paired_boot(y, pa, pb)
        rows.append({'task': task, 'model_a': a, 'model_b': b,
                     'macro_f1_a': round(mf1(y, pa), 3), 'macro_f1_b': round(mf1(y, pb), 3),
                     'diff': round(d, 3), 'diff_ci_low': round(lo, 3), 'diff_ci_high': round(hi, 3), 'p_bootstrap': round(p_bs, 4),
                     'acc_a': round((pa == y).mean(), 3), 'acc_b': round((pb == y).mean(), 3),
                     'only_a_correct': only_a, 'only_b_correct': only_b, 'p_mcnemar': p_mc})
sig = pd.DataFrame(rows)
sig.to_csv(os.path.join(RES_DIR, 'ext1_significance.csv'), index=False)
SUMMARY['significance'] = sig.to_dict('records')
print(sig.to_string(index=False))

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
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_06_significance.json'), 'w'), indent=1)
print(f'✅ Done in {SUMMARY["runtime_seconds"]} s. Send these files to Sathvik: results/ext1_significance.csv, results/ext_summary_06_significance.json')
