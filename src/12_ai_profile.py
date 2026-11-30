# Exported from notebooks/12_ai_profile.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 12 · Ai profile
#
# **Question.** What do AI fakes look like: AI share by language (English vs Hindi) per year, and the format, topic and platforms of AI fakes vs other fakes since 2023?
#
# **Before running:** notebooks 02–04 must already have been run on the shared Drive folder `misinfo_project`
# (this notebook reads `data/processed/factchecks.csv`, `gold_labels.csv`, `labeling_rules.json` and
# `results/train_vs_val.csv`). CPU is enough (no GPU needed). Runtime about 1 min.
#
# **How to run:** open in Colab → *Runtime → Run all* → allow Google Drive access.
# Notebooks 06–12 are independent and write different files, so different people can run them at the same time.
#
# **Outputs** (in `misinfo_project/`): `results/ext8_ai_by_lang.csv`, `results/ext9_ai_profile.csv`, `results/ext9b_ai_format_by_year.csv`, `figures/ext_ai_profile.png`, `results/ext_summary_12_ai_profile.json`.
# **Send these files to Sathvik when done.**

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
NOTEBOOK = '12_ai_profile'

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
# ## 1. What do AI fakes look like?
#
# AI share by site language per year (with 95% Wilson CIs), and the format, topic and platform profile of
# AI-generated fakes compared with all other fakes, 2023 onwards.

# %%
def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return c - h, c + h

rows = []
for lang in sorted(df[lang_col].unique()):
    for y in FULL_YEARS:
        f = df[(df[lang_col] == lang) & (df['year'] == y)]
        if len(f) < 30:
            continue
        k = int((f['manipulation_weak'] == 'ai_generated').sum())
        lo, hi = wilson(k, len(f))
        rows.append({'lang': lang, 'year': y, 'n': len(f), 'ai': k, 'share_pct': round(100 * k / len(f), 2),
                     'ci_low_pct': round(100 * lo, 2), 'ci_high_pct': round(100 * hi, 2)})
by_lang = pd.DataFrame(rows)
by_lang.to_csv(os.path.join(RES_DIR, 'ext8_ai_by_lang.csv'), index=False)
SUMMARY['ai_by_lang'] = by_lang.to_dict('records')
print(by_lang.to_string(index=False), '\n')

rec = df[df['year'] >= 2023].copy()
rec['group'] = np.where(rec['manipulation_weak'] == 'ai_generated', 'ai_generated', 'other_fakes')
plat_cols = [c for c in rec.columns if c.startswith('on_')]
rows = []
for dim, col in [('media_type', 'media_type'), ('topic', 'topic_weak')]:
    tab = pd.crosstab(rec[col], rec['group'], normalize='columns').mul(100).round(1)
    for val, r in tab.iterrows():
        rows.append({'dimension': dim, 'value': val, 'ai_generated_pct': r.get('ai_generated', 0), 'other_fakes_pct': r.get('other_fakes', 0)})
for c in plat_cols:
    t = rec.groupby('group')[c].mean().mul(100).round(1)
    rows.append({'dimension': 'platform_mentioned', 'value': c[3:], 'ai_generated_pct': t.get('ai_generated', 0), 'other_fakes_pct': t.get('other_fakes', 0)})
profile = pd.DataFrame(rows)
profile['n_ai'] = int((rec['group'] == 'ai_generated').sum()); profile['n_other'] = int((rec['group'] == 'other_fakes').sum())
profile.to_csv(os.path.join(RES_DIR, 'ext9_ai_profile.csv'), index=False)
SUMMARY['ai_profile_2023plus'] = profile.to_dict('records')
print(profile.to_string(index=False))

# AI fakes by format per year (counts), for the figure
fmt_year = pd.crosstab(df.loc[df['manipulation_weak'] == 'ai_generated', 'year'],
                       df.loc[df['manipulation_weak'] == 'ai_generated', 'media_type'])
fmt_year = fmt_year[fmt_year.index >= 2023]
fmt_year.to_csv(os.path.join(RES_DIR, 'ext9b_ai_format_by_year.csv'))

fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
for lang, st in zip(sorted(by_lang['lang'].unique()), ['-o', '--s', ':^']):
    d = by_lang[by_lang['lang'] == lang]
    axes[0].errorbar(d['year'], d['share_pct'], yerr=[d['share_pct'] - d['ci_low_pct'], d['ci_high_pct'] - d['share_pct']],
                     fmt=st, ms=3, capsize=2, label={'en': 'English sites', 'hi': 'Hindi site'}.get(lang, lang))
axes[0].set(ylabel='AI-generated share (%)', title='(a) AI share by language')
axes[0].legend(frameon=False, fontsize=7)
(fmt_year.div(fmt_year.sum(axis=1), axis=0) * 100).plot(kind='bar', stacked=True, ax=axes[1], width=0.7)
axes[1].set(ylabel='% of AI fakes', xlabel='', title='(b) Format of AI fakes')
axes[1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1.01, 1), loc='upper left')
plt.setp(axes[1].get_xticklabels(), rotation=0)
fig.savefig(os.path.join(FIG_DIR, 'ext_ai_profile.png')); plt.close(fig)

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
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_12_ai_profile.json'), 'w'), indent=1)
print(f'✅ Done in {SUMMARY["runtime_seconds"]} s. Send these files to Sathvik: results/ext8_ai_by_lang.csv, results/ext9_ai_profile.csv, results/ext9b_ai_format_by_year.csv, figures/ext_ai_profile.png, results/ext_summary_12_ai_profile.json')
