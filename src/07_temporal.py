# Exported from notebooks/07_temporal.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 07 · Temporal
#
# **Question.** Does a classifier trained only on claims from before 2024 still work on 2024–2026 claims (temporal generalisation)?
#
# **Before running:** notebooks 02–04 must already have been run on the shared Drive folder `misinfo_project`
# (this notebook reads `data/processed/factchecks.csv`, `gold_labels.csv`, `labeling_rules.json` and
# `results/train_vs_val.csv`). CPU is enough (no GPU needed). Runtime about 2–4 min.
#
# **How to run:** open in Colab → *Runtime → Run all* → allow Google Drive access.
# Notebooks 06–12 are independent and write different files, so different people can run them at the same time.
#
# **Outputs** (in `misinfo_project/`): `results/ext2_temporal.csv`, `results/ext_summary_07_temporal.json`.
# **Send these files to Sathvik when done.**

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
NOTEBOOK = '07_temporal'
MODELS_NEEDED = ['tfidf_lr']   # models fitted in section 1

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
# ## 2. Temporal generalisation: train on the past, test on 2024+
#
# A deployed triage model is trained on yesterday's claims and used on tomorrow's. We train TF-IDF + LR only on
# claims published **before 1 Jan 2024** and test on the gold items from **2024 onwards**, and compare with the main
# model (trained on all years) on exactly the same items. Same C as the main model (no re-tuning).

# %%
CUT = pd.Timestamp('2024-01-01')
past_train = train[train['date'] < CUT]
recent_test = test[test['date'] >= CUT].reset_index(drop=True)
idx_recent = test.index[test['date'] >= CUT]
rows = []
for task, weak_col in TASKS.items():
    y = recent_test[GOLD_COL[task]].to_numpy()
    m_past = make_model('tfidf_lr', task).fit(past_train['claim_text'], past_train[weak_col])
    p_past = m_past.predict(recent_test['claim_text'])
    p_all = preds[(task, 'tfidf_lr')][idx_recent]
    d, lo, hi, p_bs = paired_boot(y, p_all, p_past)
    row = {'task': task, 'n_train_past': len(past_train), 'n_train_all': len(train), 'n_test_2024plus': len(y),
           'macro_f1_all_years': round(mf1(y, p_all), 3), 'macro_f1_past_only': round(mf1(y, p_past), 3),
           'diff_all_minus_past': round(d, 3), 'diff_ci_low': round(lo, 3), 'diff_ci_high': round(hi, 3), 'p_bootstrap': round(p_bs, 4),
           'acc_all_years': round((p_all == y).mean(), 3), 'acc_past_only': round((p_past == y).mean(), 3)}
    if task == 'manipulation':
        row['ai_train_examples_past'] = int((past_train[weak_col] == 'ai_generated').sum())
        row['ai_train_examples_all'] = int((train[weak_col] == 'ai_generated').sum())
        row['ai_f1_all_years'] = round(class_f1(y, p_all, 'ai_generated'), 3)
        row['ai_f1_past_only'] = round(class_f1(y, p_past, 'ai_generated'), 3)
        row['ai_recall_past_only'] = round(((p_past == 'ai_generated') & (y == 'ai_generated')).sum() / max(1, (y == 'ai_generated').sum()), 3)
        row['ai_recall_all_years'] = round(((p_all == 'ai_generated') & (y == 'ai_generated')).sum() / max(1, (y == 'ai_generated').sum()), 3)
    rows.append(row)
temporal = pd.DataFrame(rows)
temporal.to_csv(os.path.join(RES_DIR, 'ext2_temporal.csv'), index=False)
SUMMARY['temporal'] = temporal.to_dict('records')
print(temporal.T.to_string())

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
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_07_temporal.json'), 'w'), indent=1)
print(f'✅ Done in {SUMMARY["runtime_seconds"]} s. Send these files to Sathvik: results/ext2_temporal.csv, results/ext_summary_07_temporal.json')
