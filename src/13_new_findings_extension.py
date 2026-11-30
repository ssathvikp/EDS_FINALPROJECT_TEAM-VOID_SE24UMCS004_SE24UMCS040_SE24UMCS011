# Exported from notebooks/13_new_findings_extension.ipynb (extension, not in the report). Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 13 · Extension (work in progress, not in the report): new findings, run end to end (about 1–1.5 hours)
#
# **Part A · The liar's dividend.** Genuine photos, videos and audio falsely dismissed as "AI" or "a deepfake": how
# often fact-checkers had to defend real media, and how this changed after generative AI arrived.
#
# **Part B · Duplicated effort and who debunks first.** How often two or more organisations debunk the same claim
# within two weeks, how many days apart, which organisation is usually first, and whether AI fakes draw more duplication.
#
# **Part C · How were the fakes proven?** Twelve kinds of evidence, AI detectors, watermarks, AI generators named and
# the certainty of each verdict, AI fakes vs other fakes, 2016–2026, English and Hindi. Extends the hand-coded
# taxonomy that Cunliffe-Jones et al. (2026) applied to 112 UK checks; AMMeBa (Dufour et al. 2024) recorded only
# whether a reverse image search was reported.
#
# **Part D · Automatic checking.** Instead of hand-checking, open AI models running **inside Colab** (nothing is sent
# anywhere) check samples of the rule-based results. The main model is first tested against our **400-item human gold
# set**, and a second, different model codes 50 articles independently for an agreement score.
#
# **Part E · Final results**, and one zip file to send.
#
# ## How to run
# 1. **Runtime → Change runtime type → T4 GPU → Save.**
# 2. **Runtime → Run all**, allow Google Drive access, and leave it running (about 1–1.5 hours).
#    Progress of the AI-model step is saved to Drive, so if Colab disconnects, just **Run all** again: it skips
#    what is already done.
# 3. At the end, download **`results/send_to_sathvik.zip`** from the project folder in Drive and send it to Sathvik.
#
# Needs: notebooks 02–04 already run on the shared Drive folder (`data/processed/factchecks.csv`, `gold_labels.csv`).
# This notebook was written after the report was finalised; its results are not part of the submitted report.

# %%
!pip -q install -U bitsandbytes accelerate

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
NOTEBOOK = 'all_new_findings'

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
# # Part A · The liar's dividend: real media falsely called AI
#
# ## A1. Find fact-checks that defend real media against an "it's AI" claim
#
# Rules are applied to the **title and claim text** (where the verdict is stated) and, for a broader net, to the
# first 1,500 characters of the body. Two tiers:
# * **strict** — the text says the media is real/genuine *and* not AI/deepfake, or that it was *falsely* called AI/deepfake;
# * **broad** — any denial that something is AI-made or a deepfake (includes "not AI, but edited"), used as an upper bound.
#
# Precision is unknown until the hand-check in part 2, so all counts below are *candidate* counts.

# %%
AI = r"(?:\bai\b|\ba\.i\.|artificial[- ]intelligence|deep ?fakes?|ai[- ]generated|ai[- ]made|ai[- ]created|synthetic(?:ally)? (?:generated|made))"
REAL = r"(?:\breal\b|genuine|authentic|original|unedited|not (?:been )?(?:manipulated|doctored|morphed|edited))"
NOT_AI = r"(?:\bnot\b|\bisn'?t\b|\bwasn'?t\b|\baren'?t\b|\bno\b)\s+(?:an?\s+|made\s+(?:with|using|by)\s+|created\s+(?:with|using|by)\s+|generated\s+(?:with|using|by)\s+)?" + AI
FALSELY = r"(?:falsely|wrongly|incorrectly|mistakenly|erroneously|misleadingly)\s+(?:being\s+)?(?:claimed|called|labell?ed|dubbed|described|branded|passed off|shared|identified|flagged|termed|dismissed)"
GAP = r"[^.?!|।]{0,90}"
EN_STRICT = [
    ('real ... not AI', REAL + GAP + NOT_AI),
    ('not AI ... real', NOT_AI + GAP + REAL),
    ('falsely called AI', FALSELY + r"[^.?!|।]{0,50}" + AI),
    ('AI claim is false', r"(?:claims?|claiming|claimed|alleg\w*)\b" + GAP + r"\b(?:is|was|are|were|being)\s+(?:an?\s+)?" + AI + GAP +
                           r"\b(?:false|misleading|wrong|incorrect|baseless|untrue)\b"),
]
HI_AI = r"(?:एआई|ए\.आई|\bAI\b|डीपफेक|डीप फेक|आर्टिफिशियल इंटेलिजेंस)"
HI_REAL = r"(?:असली|वास्तविक|सच्च|ओरिजिनल|सही वीडियो|सही तस्वीर)"
HI_STRICT = [
    ('hi: real ... AI', HI_REAL + r"[^।|]{0,80}" + HI_AI),
    ('hi: AI ... real', HI_AI + r"[^।|]{0,80}" + HI_REAL),
    ('hi: AI claim false', HI_AI + r"[^।|]{0,60}(?:दावा|बताया|बताकर)[^।|]{0,60}(?:गलत|भ्रामक|फर्जी|झूठा)"),
]
BROAD_ONLY = [('not AI (any)', NOT_AI), ('hi: AI ... not', HI_AI + r"[^।|]{0,40}(?:नहीं|नही)\b")]
REAL_VERDICT = r"^\s*(?:true|real|correct|genuine|authentic|सच|सही)\b"

def first_match(text, rules):
    for name, pat in rules:
        if re.search(pat, text, flags=re.I):
            return name
    return ''

head_text = (df['title'] + ' | ' + df['claim_text']).str.lower()
body_text = df['body'].str[:1500].str.lower()
verdict = df['verdict'].fillna('').astype(str).str.lower() if 'verdict' in df.columns else pd.Series('', index=df.index)
mentions_ai = head_text.str.contains(AI, regex=True) | head_text.str.contains(HI_AI, regex=True, flags=re.I)

df['ld_rule'] = [first_match(t, EN_STRICT + HI_STRICT) for t in head_text]
via_verdict = (df['ld_rule'] == '') & mentions_ai & verdict.str.contains(REAL_VERDICT, regex=True)
df.loc[via_verdict, 'ld_rule'] = 'verdict real + mentions AI'
# Wider rule: the headline asserts the media is genuine, and the body says someone claimed it was AI / a deepfake
TITLE_REAL = (r"\b(?:is|are|was|were)\s+(?:indeed\s+)?(?:real|genuine|authentic)\b|\b(?:real|genuine|authentic|unedited)\s+(?:video|photo|image|picture|clip|audio|footage|visuals?)\b"
              r"|असली|वास्तविक")
BODY_AI_CLAIM = (r"(?:claim\w*|alleg\w*|call\w*|label\w*|dub\w*|dismiss\w*|suggest\w*|said|saying|say|termed|believ\w*|doubt\w*)"
                 r"[^.?!|।]{0,80}" + AI + r"|" + AI + r"[^.?!|।]{0,40}(?:claim\w*|allegation\w*)"
                 r"|" + HI_AI + r"[^।|]{0,60}(?:दावा|बताया|बताकर|कहा)")
title_real = (df['title'] + ' | ' + df['claim_text']).str.contains(TITLE_REAL, regex=True, flags=re.I)
body_ai = df['body'].str.lower().str.contains(BODY_AI_CLAIM, regex=True)
via_body = (df['ld_rule'] == '') & title_real & body_ai
df.loc[via_body, 'ld_rule'] = 'title real + body AI claim'
df['ld_strict'] = df['ld_rule'] != ''
body_rule = pd.Series([first_match(t, EN_STRICT + HI_STRICT) if s == '' else '' for t, s in zip(body_text, df['ld_rule'])], index=df.index)
head_broad = pd.Series([first_match(t, BROAD_ONLY) for t in head_text], index=df.index)
df['ld_broad'] = df['ld_strict'] | (body_rule != '') | (head_broad != '')
df['ld_broad_rule'] = np.where(df['ld_strict'], df['ld_rule'], np.where(body_rule != '', 'body: ' + body_rule, head_broad))
print(f"strict candidates: {int(df['ld_strict'].sum())} | broad candidates: {int(df['ld_broad'].sum())}")
print(df.loc[df['ld_strict'], 'ld_rule'].value_counts().to_string())

# %% [markdown]
# ## A2. Trend over time, and overlap with the AI-generated label

# %%
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0, c - h), c + h

rows = []
for y in FULL_YEARS:
    f = df[df['year'] == y]
    k, kb = int(f['ld_strict'].sum()), int(f['ld_broad'].sum())
    ai = int((f['manipulation_weak'] == 'ai_generated').sum())
    lo, hi = wilson(k, len(f))
    rows.append({'year': y, 'n': len(f), 'strict': k, 'broad': kb, 'ai_generated_weak': ai,
                 'strict_per_1000': round(1000 * k / len(f), 2), 'ci_low_per_1000': round(1000 * lo, 2), 'ci_high_per_1000': round(1000 * hi, 2),
                 'broad_per_1000': round(1000 * kb / len(f), 2),
                 'strict_per_100_ai_fakes': round(100 * k / ai, 1) if ai else None,
                 'strict_labelled_ai_generated': int((f['ld_strict'] & (f['manipulation_weak'] == 'ai_generated')).sum())})
by_year = pd.DataFrame(rows)
by_year.to_csv(os.path.join(RES_DIR, 'ext10_liars_dividend_by_year.csv'), index=False)
print(by_year.to_string(index=False))

pre, post = df[df['year'] <= 2022], df[df['year'] >= 2023]
ai_lab = df['manipulation_weak'] == 'ai_generated'
SUMMARY['totals'] = {
    'strict_total': int(df['ld_strict'].sum()), 'broad_total': int(df['ld_broad'].sum()),
    'strict_up_to_2022': int(pre['ld_strict'].sum()), 'n_up_to_2022': len(pre),
    'strict_from_2023': int(post['ld_strict'].sum()), 'n_from_2023': len(post),
    'strict_per_1000_up_to_2022': round(1000 * pre['ld_strict'].mean(), 3),
    'strict_per_1000_from_2023': round(1000 * post['ld_strict'].mean(), 3),
    'strict_by_lang': df.groupby(lang_col)['ld_strict'].sum().astype(int).to_dict(),
    'strict_by_source': df.groupby('source')['ld_strict'].sum().astype(int).to_dict(),
    # how much of the AI-generated weak label is really "real media called AI"
    'ai_generated_weak_total': int(ai_lab.sum()),
    'strict_inside_ai_generated_label': int((df['ld_strict'] & ai_lab).sum()),
    'share_of_ai_label_that_is_strict_pct': round(100 * (df['ld_strict'] & ai_lab).sum() / max(1, ai_lab.sum()), 2),
    'ai_share_2024plus_pct': round(100 * ai_lab[df['year'] >= 2024].mean(), 2),
    'ai_share_2024plus_without_strict_pct': round(100 * (ai_lab & ~df['ld_strict'])[df['year'] >= 2024].mean(), 2),
}
# Rate ratio from 2023 vs up to 2022 (with a simple 95% CI on the log scale; +0.5 continuity correction)
a, b = SUMMARY['totals']['strict_from_2023'] + 0.5, SUMMARY['totals']['strict_up_to_2022'] + 0.5
rr = (a / len(post)) / (b / len(pre)); se = np.sqrt(1 / a + 1 / b)
SUMMARY['totals']['rate_ratio_from2023_vs_upto2022'] = [round(rr, 2), round(rr * np.exp(-1.96 * se), 2), round(rr * np.exp(1.96 * se), 2)]
print(json.dumps(SUMMARY['totals'], indent=1, ensure_ascii=False))

# %% [markdown]
# ## A3. Who and what do "it's AI" claims target? (2023 onwards, strict candidates vs AI fakes vs all)

# %%
rec = df[df['year'] >= 2023].copy()
rec['group'] = np.select([rec['ld_strict'], rec['manipulation_weak'] == 'ai_generated'],
                         ['real_called_ai', 'ai_generated'], 'other_fakes')
rows = []
for dim, col in [('media_type', 'media_type'), ('topic', 'topic_weak')]:
    tab = pd.crosstab(rec[col], rec['group'], normalize='columns').mul(100).round(1)
    for val, r in tab.iterrows():
        rows.append({'dimension': dim, 'value': val, **{g: r.get(g, 0) for g in ['real_called_ai', 'ai_generated', 'other_fakes']}})
for c in [c for c in rec.columns if c.startswith('on_')]:
    t = rec.groupby('group')[c].mean().mul(100).round(1)
    rows.append({'dimension': 'platform_mentioned', 'value': c[3:], **{g: t.get(g, 0) for g in ['real_called_ai', 'ai_generated', 'other_fakes']}})
profile = pd.DataFrame(rows)
for g in ['real_called_ai', 'ai_generated', 'other_fakes']:
    profile['n_' + g] = int((rec['group'] == g).sum())
profile.to_csv(os.path.join(RES_DIR, 'ext10b_liars_dividend_profile.csv'), index=False)
print(profile.to_string(index=False))

tags = rec.loc[rec['group'] == 'real_called_ai', 'tags'].str.lower().str.split(r'\s*[,;|]\s*').explode().str.strip()
top_tags = tags[tags.str.len() > 1].value_counts().head(20)
claimants = rec.loc[rec['group'] == 'real_called_ai', 'claimed_by'].fillna('').str.strip() if 'claimed_by' in rec.columns else pd.Series(dtype=str)
SUMMARY['top_tags_real_called_ai'] = top_tags.to_dict()
SUMMARY['top_claimed_by_real_called_ai'] = claimants[claimants != ''].value_counts().head(15).to_dict()
print('\nTop tags:', top_tags.to_dict())
print('Top "claimed by":', SUMMARY['top_claimed_by_real_called_ai'])

fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
ax[0].bar(by_year['year'], by_year['strict'], color='#1f5fa8', label='strict candidates')
ax[0].plot(by_year['year'], by_year['broad'], 'k--', lw=1, label='broad candidates')
ax[0].set(title='(a) Real media called AI: fact-checks per year', ylabel='articles'); ax[0].legend(frameon=False, fontsize=7)
d = by_year.dropna(subset=['strict_per_100_ai_fakes']); d = d[d['ai_generated_weak'] >= 20]
ax[1].plot(d['year'], d['strict_per_100_ai_fakes'], '-o', ms=3)
ax[1].set(title='(b) Per 100 AI-generated fact-checks', ylabel='strict candidates')
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'ext_liars_dividend.png')); plt.close(fig)

# %% [markdown]
# ## A4. Hand-check sheet A
#
# All strict candidates (up to 120, sampled evenly across years if there are more) plus 30 random *broad-only*
# candidates (to see what the strict rule misses). Fill the `label` column as described at the top.

# %%
strict = df[df['ld_strict']]
if len(strict) > 120:
    n_all = len(strict)
    strict = pd.concat([g.sample(min(len(g), max(1, round(120 * len(g) / n_all))), random_state=SEED) for _, g in strict.groupby('year')])
broad_only = df[df['ld_broad'] & ~df['ld_strict']]
broad_only = broad_only.sample(min(30, len(broad_only)), random_state=SEED)
sheet = pd.concat([strict.assign(tier='strict'), broad_only.assign(tier='broad_only')])
sheet = sheet[['doc_id', 'tier', 'ld_broad_rule', 'source', 'date', 'url', 'title', 'claim_text', 'verdict', 'manipulation_weak']].copy()
sheet['date'] = pd.to_datetime(sheet['date'].astype(str), errors='coerce', utc=True, format='mixed').dt.date
sheet['label'] = ''
sheet['note'] = ''
sheet = sheet.sample(frac=1, random_state=SEED).reset_index(drop=True)     # shuffle so labellers do not see the tier order
sheet.to_csv(os.path.join(RES_DIR, 'ext11_liars_dividend_handcheck.csv'), index=False, encoding='utf-8-sig')
SUMMARY['handcheck_rows'] = {'strict': int((sheet['tier'] == 'strict').sum()), 'broad_only': int((sheet['tier'] == 'broad_only').sum())}
print(f"Hand-check sheet written: {len(sheet)} rows ({SUMMARY['handcheck_rows']})")

# %% [markdown]
# # Part B · Duplicated effort and who debunks first
#
# ## B1. Find pairs of fact-checks of the same claim by different organisations
#
# English articles only (the Hindi site belongs to Alt News, so it cannot duplicate another organisation in its own
# language). Each article is represented by character 3–5-gram TF-IDF of its title and claim (the representation that
# worked best for claim retrieval in notebook 05). We keep every pair from **two different organisations** published at
# most **14 days apart** with cosine similarity of at least 0.35; the hand-check then tells us which similarity level
# reliably means "the same claim".

# %%
from collections import defaultdict
WINDOW_DAYS = 14
SIM_MIN = 0.35
en = df[df[lang_col] == 'en'].copy()
en['date'] = pd.to_datetime(en['date'].astype(str), errors='coerce', utc=True, format='mixed').dt.tz_localize(None)
en = en.dropna(subset=['date']).sort_values('date').reset_index(drop=True)
txt = (en['title'] + ' ' + en['claim_text']).str.lower()
txt = txt.str.replace(r'fact[- ]?check\s*[:|\-]?', ' ', regex=True).str.replace(r'\s+', ' ', regex=True)
vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, sublinear_tf=True)
Xc = vec.fit_transform(txt)
days = en['date'].values.astype('datetime64[D]').astype(np.int64)
months = en['date'].dt.to_period('M')
src = en['source'].to_numpy()
found = []
for m in sorted(months.unique()):
    A = np.where(months == m)[0]
    B = np.where((months >= m - 1) & (months <= m + 1))[0]
    S = (Xc[A] @ Xc[B].T).tocoo()
    keep = S.data >= SIM_MIN
    i, j, s = A[S.row[keep]], B[S.col[keep]], S.data[keep]
    ok = (i < j) & (src[i] != src[j]) & (np.abs(days[i] - days[j]) <= WINDOW_DAYS)
    found.append(pd.DataFrame({'i': i[ok], 'j': j[ok], 'sim': s[ok]}))
pairs = pd.concat(found).drop_duplicates(['i', 'j']).reset_index(drop=True)
pairs['lag_days'] = np.abs(days[pairs['j']] - days[pairs['i']])
first_is_i = days[pairs['i']] <= days[pairs['j']]
pairs['first_idx'] = np.where(first_is_i, pairs['i'], pairs['j'])
pairs['second_idx'] = np.where(first_is_i, pairs['j'], pairs['i'])
for k in ['i', 'j']:
    pairs[f'doc_{k}'] = en['doc_id'].to_numpy()[pairs[k]]
    pairs[f'source_{k}'] = src[pairs[k]]
pairs[['doc_i', 'doc_j', 'source_i', 'source_j', 'sim', 'lag_days']].to_csv(
    os.path.join(RES_DIR, 'ext13_duplicate_pairs_all.csv'), index=False)
print(f'{len(en):,} English fact-checks, {len(pairs):,} cross-organisation pairs with similarity >= {SIM_MIN}')
print(pd.cut(pairs['sim'], [0.35, 0.45, 0.55, 0.65, 0.75, 1.01], right=False).value_counts().sort_index().to_string())

# %% [markdown]
# ## B2. Duplication rate, lag and first mover at several similarity thresholds
#
# For a threshold *t*, an article is **duplicated** if another organisation published a pair partner with similarity
# of at least *t* within 14 days, and a **repeat** if that partner was published at least one day *earlier* (the claim
# had already been debunked elsewhere). The hand-check (B3) decides which *t* to report.

# %%
ENSITES = sorted(en['source'].unique())

def duplication(t):
    p = pairs[pairs['sim'] >= t]
    dup = np.zeros(len(en), bool); dup[p['i']] = True; dup[p['j']] = True
    late = p[p['lag_days'] >= 1]
    repeat = np.zeros(len(en), bool); repeat[late['second_idx']] = True
    first_lag = defaultdict(lambda: 10**9)                      # lag to the earliest other-org debunk, per repeat article
    for a, l in zip(late['second_idx'], late['lag_days']):
        first_lag[a] = min(first_lag[a], l)
    out = en[['doc_id', 'year', 'source', 'manipulation_weak', 'topic_weak']].copy()
    out['dup'], out['repeat'] = dup, repeat
    out['lag_to_first'] = [first_lag[k] if k in first_lag else np.nan for k in range(len(en))]
    return p, out

def summarise(t):
    p, out = duplication(t)
    rec = out[out['year'] >= 2023]
    ai = rec['manipulation_weak'] == 'ai_generated'
    dated = p[p['lag_days'] >= 1]
    wins = pd.Series(src[dated['first_idx']]).value_counts()
    appear = pd.concat([pd.Series(src[dated['first_idx']]), pd.Series(src[dated['second_idx']])]).value_counts()
    return p, out, {
        'threshold': t, 'n_pairs': len(p), 'pairs_same_day': int((p['lag_days'] == 0).sum()),
        'dup_pct_all': round(100 * out['dup'].mean(), 2), 'repeat_pct_all': round(100 * out['repeat'].mean(), 2),
        'dup_pct_2023plus_ai': round(100 * rec.loc[ai, 'dup'].mean(), 2) if ai.any() else None,
        'dup_pct_2023plus_other': round(100 * rec.loc[~ai, 'dup'].mean(), 2),
        'n_2023plus_ai': int(ai.sum()), 'n_2023plus_other': int((~ai).sum()),
        'median_lag_days_repeats': float(np.nanmedian(out['lag_to_first'])) if out['repeat'].any() else None,
        'first_mover_share': {s_: round(wins.get(s_, 0) / appear.get(s_, 1), 3) for s_ in ENSITES},
        'first_mover_n_pairs': {s_: int(appear.get(s_, 0)) for s_ in ENSITES}}

thr_rows, by_year_rows = [], []
for t in [0.45, 0.55, 0.65, 0.75]:
    p, out, row = summarise(t)
    thr_rows.append(row)
    for y in FULL_YEARS:
        f = out[out['year'] == y]
        if len(f) == 0:
            continue
        k = int(f['dup'].sum()); lo, hi = wilson(k, len(f))
        by_year_rows.append({'threshold': t, 'year': y, 'n_en': len(f), 'duplicated': k, 'dup_pct': round(100 * k / len(f), 2),
                             'ci_low': round(100 * lo, 2), 'ci_high': round(100 * hi, 2),
                             'repeat_pct': round(100 * f['repeat'].mean(), 2)})
thr_tab = pd.DataFrame(thr_rows)
dup_year = pd.DataFrame(by_year_rows)
dup_year.to_csv(os.path.join(RES_DIR, 'ext14_duplication_by_year.csv'), index=False)
thr_tab.to_json(os.path.join(RES_DIR, 'ext14b_duplication_by_threshold.json'), orient='records', indent=1)
SUMMARY['duplication_by_threshold'] = thr_rows
print(thr_tab.drop(columns=['first_mover_share', 'first_mover_n_pairs']).to_string(index=False))
print('\nFirst-mover share (threshold 0.65):', thr_rows[2]['first_mover_share'])

# duplicated share by topic and by manipulation type, 2023 onwards, at 0.65 (redone after the hand-check)
_, out65, _ = summarise(0.65)
rec65 = out65[out65['year'] >= 2023]
dup_topic = rec65.groupby('topic_weak')['dup'].agg(['mean', 'size']).rename(columns={'mean': 'dup_rate', 'size': 'n'})
dup_topic['dup_rate'] = (100 * dup_topic['dup_rate']).round(1)
dup_manip = rec65.groupby('manipulation_weak')['dup'].agg(['mean', 'size']).rename(columns={'mean': 'dup_rate', 'size': 'n'})
dup_manip['dup_rate'] = (100 * dup_manip['dup_rate']).round(1)
pd.concat([dup_topic.assign(dimension='topic'), dup_manip.assign(dimension='manipulation')]).to_csv(
    os.path.join(RES_DIR, 'ext14c_duplication_by_topic_and_type.csv'))
print(dup_topic.to_string()); print(dup_manip.to_string())

fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
for t, st in zip([0.55, 0.65, 0.75], [':', '-', '--']):
    d = dup_year[dup_year['threshold'] == t]
    ax[0].plot(d['year'], d['dup_pct'], st, marker='o', ms=3, label=f'similarity >= {t}')
ax[0].set(title='(a) English fact-checks duplicated by another org', ylabel='%'); ax[0].legend(frameon=False, fontsize=7)
dm = dup_manip.sort_values('dup_rate')
ax[1].barh(dm.index, dm['dup_rate'], color=['#c0504d' if k == 'ai_generated' else '#9a9a9a' for k in dm.index])
ax[1].set(title='(b) Duplicated share by type, 2023+ (sim >= 0.65)', xlabel='%')
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'ext_duplication.png')); plt.close(fig)

# %% [markdown]
# ## B3. Hand-check sheet B
#
# 20 random pairs from each similarity band (0.35–0.45, 0.45–0.55, 0.55–0.65, 0.65–0.75, 0.75 and above), shuffled.
# The similarity is **not** shown to labellers (it is kept in a separate key file) so it cannot bias the labels.

# %%
BANDS = [0.35, 0.45, 0.55, 0.65, 0.75, 1.01]
if len(pairs) == 0:
    raise SystemExit('No cross-organisation pairs found: check that factchecks.csv has English articles from several fact-checkers.')
pairs['band'] = pd.cut(pairs['sim'], BANDS, right=False, labels=[f'{a:.2f}-{b:.2f}' for a, b in zip(BANDS[:-1], BANDS[1:])])
samp = pd.concat([g.sample(min(20, len(g)), random_state=SEED) for _, g in pairs.groupby('band', observed=True)])
samp = samp.sample(frac=1, random_state=SEED).reset_index(drop=True)
samp['pair_id'] = [f'P{k:03d}' for k in range(len(samp))]
cols = ['date', 'source', 'title', 'claim_text', 'url']
A_ = en.loc[samp['first_idx'], cols].reset_index(drop=True).add_suffix('_first')
B_ = en.loc[samp['second_idx'], cols].reset_index(drop=True).add_suffix('_second')
sheetB = pd.concat([samp[['pair_id', 'lag_days']], A_, B_], axis=1)
for c in ['date_first', 'date_second']:
    sheetB[c] = pd.to_datetime(sheetB[c].astype(str), errors='coerce', utc=True, format='mixed').dt.date
sheetB['label'] = ''; sheetB['note'] = ''
sheetB.to_csv(os.path.join(RES_DIR, 'ext15_duplicate_pairs_handcheck.csv'), index=False, encoding='utf-8-sig')
samp[['pair_id', 'sim', 'band', 'doc_i', 'doc_j']].to_csv(os.path.join(RES_DIR, 'ext15b_duplicate_pairs_key.csv'), index=False)
SUMMARY['handcheck_B_rows'] = {str(k): int(v) for k, v in samp['band'].value_counts().sort_index().items()}
print(f'Hand-check sheet B written: {len(sheetB)} pairs', SUMMARY['handcheck_B_rows'])

# %% [markdown]
# ## Save

# %%
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o

SUMMARY['by_year'] = by_year.to_dict('records')
SUMMARY['runtime_seconds'] = round(time.time() - T0)
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_13_new_findings.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('Part A/B results saved.')

# %% [markdown]
# # Part C · How were the fakes proven? Evidence, detectors, watermarks and certainty

# %% [markdown]
# ## C1. Clean the article bodies
#
# Every site repeats some text in almost every article (donation appeals, "send us claims on WhatsApp", methodology
# footers). Such sentences can name tools that were not used in that article, so for each fact-checker we drop any
# sentence of 25+ characters that appears in at least 15% of its articles (a high bar, so that a site's habitual
# wording for real evidence, e.g. "we ran a reverse image search", is kept). The removed sentences are saved to
# `results/ext20b_boilerplate_removed.csv` so they can be checked. We also cut out the **conclusion** (the text
# after the last "Conclusion"/"निष्कर्ष" heading, else the last 800 characters), which is where certainty is judged.

# %%
from collections import Counter
df['date'] = pd.to_datetime(df['date'].astype(str), errors='coerce', utc=True, format='mixed').dt.tz_localize(None)
df = df.dropna(subset=['date']).reset_index(drop=True)
df['half'] = df['date'].dt.year.astype(str) + np.where(df['date'].dt.month <= 6, 'H1', 'H2')
SPLIT = re.compile(r'(?<=[.!?।])\s+|\n+')

def sentences(t):
    return [s.strip() for s in SPLIT.split(t) if s.strip()]

body_l = df['body'].str.lower()
BOILER_SHARE = 0.15      # a sentence is boilerplate if it appears in at least 15% of a site's articles
boiler, boiler_rows = {}, []
for src_name, idx in df.groupby('source').groups.items():
    cnt = Counter()
    for t in body_l.loc[idx]:
        cnt.update({s for s in sentences(t) if len(s) >= 25})
    thr = max(50, BOILER_SHARE * len(idx))
    boiler[src_name] = {s for s, c in cnt.items() if c >= thr}
    boiler_rows.extend({'source': src_name, 'share_of_articles': round(c / len(idx), 3), 'sentence': s}
                       for s, c in cnt.items() if c >= thr)
df['body_clean'] = [' '.join(s for s in sentences(t) if s not in boiler[src]) for t, src in zip(body_l, df['source'])]
SUMMARY['boilerplate_sentences_removed'] = {k: len(v) for k, v in boiler.items()}
pd.DataFrame(boiler_rows).sort_values(['source', 'share_of_articles'], ascending=[True, False]).to_csv(
    os.path.join(RES_DIR, 'ext20b_boilerplate_removed.csv'), index=False)
print('Boilerplate sentences removed per site:', SUMMARY['boilerplate_sentences_removed'])

CONCL = re.compile(r'\bconclusion\b|निष्कर्ष|\bto conclude\b|\bto sum up\b|\bin conclusion\b')
def conclusion(t):
    m = list(CONCL.finditer(t))
    return t[m[-1].end(): m[-1].end() + 900] if m else t[-800:]
df['concl'] = (df['title'].str.lower() + ' | ' + df['body_clean'].map(conclusion))
print(f"{(df['body_clean'].str.len() > 200).mean():.1%} of articles have a usable body")

# %% [markdown]
# ## C2. Evidence types, tools, generators and certainty (rules)
#
# Twelve evidence types: Full Fact's nine (glitches, incongruity, no corroboration, prior debunk, watermark, subject
# testimony, expert, account record, admission) plus reverse search / original found, official source, AI detector.
# English and Hindi patterns. Watermarks are split into **AI** watermarks (Sora, Gemini, Meta AI, SynthID, C2PA…) and
# ordinary **channel logos** (classic evidence in out-of-context debunks), which must not be confused.

# %%
GEN = (r"sora|veo ?\d?|gemini|nano ?banana|imagen|grok|midjourney|dall[- ·]?e|stable diffusion|\bflux\b|kling|hailuo|minimax|"
       r"runway|\bpika\b|elevenlabs|eleven ?labs|heygen|synthesia|invideo|meta ai|chatgpt|gpt-4o|firefly|ideogram|\bvidu\b|"
       r"seedance|hedra|\bwan ?2|ai studio")
DETECTORS = {
    'hive': r"\bhive\b", 'ai_or_not': r"ai or not|aiornot", 'truemedia': r"true ?media", 'deepfake_o_meter': r"deepfake[- ]?o[- ]?meter",
    'deepware': r"deepware", 'itisaar': r"itisaa?r", 'contrails': r"contrails", 'dau': r"deepfakes? analysis unit|\bdau\b",
    'hiya': r"\bhiya\b", 'loccus': r"loccus", 'resemble': r"resemble ?(?:ai|detect)", 'sightengine': r"sightengine",
    'was_it_ai': r"was ?it ?ai\b", 'illuminarty': r"illuminarty", 'truthscan': r"truthscan", 'synthid_detector': r"synthid detector",
    'generic_detector': r"(?:ai|deepfake|deep fake|ai[- ]generated content)[- ](?:detection|detector|detecting)(?: tools?| software| platforms?)?|detection tools?|एआई डिटेक्शन|डिटेक्शन टूल|डिटेक्टर",
}
OSINT = {
    'reverse_image_search': r"reverse (?:image )?search|रिवर्स (?:इमेज )?सर्च", 'google_lens': r"google lens|गूगल लेंस",
    'yandex': r"yandex", 'tineye': r"tineye", 'invid': r"invid|weverify", 'keyframes': r"key ?frames?|कीफ्रेम",
    'wayback_archive': r"wayback|archive\.org|archive\.ph|archive\.today", 'metadata_exif': r"\bexif\b|metadata|मेटाडेटा",
    'maps_streetview': r"google (?:maps|earth|street ?view)|गूगल (?:मैप|अर्थ)",
}
AI_WM = (r"synthid|c2pa|content credentials|(?:" + GEN + r"|\bai\b)[^.।]{0,40}(?:watermark|logo|label)|(?:watermark|logo|label)[^.।]{0,40}(?:"
         + GEN + r"|ai[- ]generated|made with ai|ai info|\bai\b)|वॉटरमार्क[^।]{0,40}(?:एआई|\bai\b)")
EVIDENCE = {
    'reverse_search': "|".join(OSINT[k] for k in ['reverse_image_search', 'google_lens', 'yandex', 'tineye', 'invid', 'keyframes'])
                      + r"|(?:found|traced|located) (?:the )?(?:original|same|earlier|longer)|original (?:video|image|photo|clip|post|footage)|मूल (?:वीडियो|तस्वीर)|ओरिजिनल वीडियो",
    'glitches': r"extra fingers?|six fingers|distorted|deformed|blurr(?:y|ed)|unnatural|lip[- ]?sync|robotic (?:voice|tone)|glitch|artefact|artifact|"
                r"garbled|gibberish|warped|flicker|morphing|inconsistent (?:lighting|shadows|text)|anomal|visual (?:inconsistenc|cues|errors)|"
                r"अप्राकृतिक|उंगलि|लिप[- ]?सिंक|धुंधल|गड़बड़ी",
    'incongruity': r"geolocat|landmark|signboard|does not match|did not match|doesn't match|inconsistent with|mismatch|implausible|"
                   r"physically impossible|could not have|मेल नहीं",
    'no_corroboration': r"no (?:credible |such |reliable |news |media |official )*(?:news )?reports?|did not find any (?:credible |news |media |official )*(?:report|news|evidence)|"
                        r"found no (?:credible |news |media )*(?:report|evidence)|no such (?:incident|announcement|statement|event)|not reported by|"
                        r"कोई (?:खबर|रिपोर्ट|न्यूज़)[^।]{0,30}नहीं|ऐसी कोई (?:खबर|घटना|रिपोर्ट)",
    'prior_debunk': r"(?:previously|earlier|already) (?:fact[- ]?checked|debunked)|(?:has|had|have) been (?:fact[- ]?checked|debunked) (?:before|earlier|previously)|"
                    r"similar (?:claims?|videos?|images?) (?:was|were|has been|have been) (?:debunked|fact[- ]?checked)|पहले भी[^।]{0,40}(?:फैक्ट[- ]?चेक|पड़ताल)",
    'ai_watermark': AI_WM,
    'subject_testimony': r"(?:he|she|they|the actor|the actress|the politician|the minister|the leader|the person)\s+(?:has\s+|had\s+)?(?:denied|refuted|clarified|dismissed)|"
                         r"denied (?:making|saying|the claim|the video|the remarks)|खंडन|स्पष्ट किया",
    'official_source': r"\bpolice\b|ministry|government|\bgovt\b|\bpib\b|press information bureau|spokesperson|official (?:statement|handle|account|website|x account)|"
                       r"press release|(?:spoke|speaking) to|contacted|reached out to|told (?:alt news|factly|newschecker|fact crescendo)|पुलिस|मंत्रालय|सरकार|प्रवक्ता|बात की|संपर्क",
    'expert': r"\bexperts?\b|forensic|professor|researcher|analyst|deepfakes? analysis unit|\bdau\b|iit jodhpur|hany farid|विशेषज्ञ",
    'account_record': r"(?:account|page|channel|handle|profile)\b[^.।]{0,60}\b(?:regularly|often|frequently|routinely|known for|dedicated to|speciali[sz]es|posts? (?:ai|similar|such)|shares? (?:ai|similar|such))|"
                      r"\bbio\b|describes? (?:itself|himself|herself) as|disclaimer|बायो",
    'admission': r"(?:creator|uploader|artist|the user)\b[^.।]{0,60}\b(?:admitted|confirmed|acknowledged)|"
                 r"(?:labell?ed|tagged|marked|captioned) (?:it |the (?:video|image|post) )?as (?:ai|ai-generated|satire|parody|edited)",
    'ai_detector': "|".join(DETECTORS.values()),
}
EV = list(EVIDENCE)
COMPILED = {k: re.compile(v) for k, v in EVIDENCE.items()}
for k, pat in COMPILED.items():
    df['ev_' + k] = df['body_clean'].str.contains(pat) | df['title'].str.lower().str.contains(pat)
df['logo_watermark_non_ai'] = df['body_clean'].str.contains(r"watermark|logo|वॉटरमार्क|लोगो") & ~df['ev_ai_watermark']
df['depth'] = df[['ev_' + k for k in EV]].sum(axis=1)
for k, pat in {**DETECTORS, **OSINT}.items():
    df['tool_' + k] = df['body_clean'].str.contains(pat)
df['generator_named'] = df['body_clean'].str.contains(GEN)
df['n_detectors'] = df[['tool_' + k for k in DETECTORS if k != 'generic_detector']].sum(axis=1)

L2 = r"could not (?:independently )?(?:verify|confirm|ascertain|establish|determine)|unable to (?:verify|confirm|ascertain|establish|determine)|cannot (?:independently )?(?:verify|confirm|be verified|be confirmed)|inconclusive|not (?:been )?(?:able|possible) to (?:verify|confirm|determine|ascertain)|cannot be ruled out|remains unclear|unclear whether|पुष्टि नहीं (?:कर|हो)|स्पष्ट नहीं"
L5 = r"almost certainly|highly likely|very likely|most likely|strong(?:ly)? (?:indicat|suggest|evidence)|high (?:probability|confidence|likelihood)|लगभग निश्चित"
L4 = r"\blikely\b|\bprobably\b|\bappears? to\b|\bseems? to\b|\blooks? like\b|संभवतः|शायद|प्रतीत"
L3 = r"\bmay (?:have been|be)\b|\bmight (?:have been|be)\b|\bcould (?:have been|be)\b|\bpossibly\b|\bpossible that\b|\bsuggests?\b|\bindicat(?:es?|ing)\b|हो सकता|हो सकती|संभव"
def certainty(t):
    if re.search(L2, t): return 2
    if re.search(L5, t): return 5
    if re.search(L4, t): return 4
    if re.search(L3, t): return 3
    return 6
df['certainty'] = df['concl'].map(certainty)
df['hedged'] = df['certainty'] <= 4
print(df[['ev_' + k for k in EV]].mean().mul(100).round(1).to_string())
print('certainty levels:', df['certainty'].value_counts().sort_index().to_dict())

# %% [markdown]
# ## C3. The provenance gap: evidence used for AI fakes vs other fakes (2023 onwards)

# %%
GROUPS = {'ai_generated': 'AI-generated', 'out_of_context': 'Out-of-context', 'edited': 'Edited', 'fabricated': 'Fabricated'}
rec = df[df['year'] >= 2023].copy()
rows = []
for g, gname in GROUPS.items():
    f = rec[rec['manipulation_weak'] == g]
    for k in EV + ['logo_watermark_non_ai', 'generator_named']:
        col = 'ev_' + k if k in EV else k
        kk = int(f[col].sum()); lo, hi = wilson(kk, len(f))
        rows.append({'group': gname, 'evidence': k, 'n': len(f), 'k': kk, 'pct': round(100 * kk / len(f), 1),
                     'ci_low': round(100 * lo, 1), 'ci_high': round(100 * hi, 1)})
    rows.append({'group': gname, 'evidence': 'mean_depth', 'n': len(f), 'pct': round(f['depth'].mean(), 2)})
    rows.append({'group': gname, 'evidence': 'hedged_pct', 'n': len(f), 'k': int(f['hedged'].sum()), 'pct': round(100 * f['hedged'].mean(), 1)})
by_group = pd.DataFrame(rows)
by_group.to_csv(os.path.join(RES_DIR, 'ext20_evidence_by_group.csv'), index=False)
print(by_group.pivot(index='evidence', columns='group', values='pct').to_string())

# Logistic regressions with robust (HC1) errors: each evidence type ~ AI + year + fact-checker + language, 2023+ fakes
def logit_hc1(X, y, iters=100, ridge=1e-6):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = np.clip(expit(X @ b), 1e-9, 1 - 1e-9)
        w = mu * (1 - mu)
        H = X.T @ (w[:, None] * X) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    mu = np.clip(expit(X @ b), 1e-9, 1 - 1e-9)
    bread = np.linalg.inv(X.T @ ((mu * (1 - mu))[:, None] * X) + ridge * np.eye(X.shape[1]))
    meat = X.T @ (((y - mu) ** 2)[:, None] * X)
    n, q = X.shape
    se = np.sqrt(np.diag(bread @ meat @ bread) * n / (n - q))
    return b, se

model_df = rec[rec['manipulation_weak'].isin(GROUPS)].copy()
model_df['is_ai'] = (model_df['manipulation_weak'] == 'ai_generated').astype(float)
Xd = pd.get_dummies(model_df[['year', 'source', lang_col]].astype(str), drop_first=True).astype(float)
X = np.column_stack([np.ones(len(model_df)), model_df['is_ai'].to_numpy(), Xd.to_numpy()])
rows = []
for k in EV + ['hedged']:
    y = (model_df['ev_' + k] if k in EV else model_df[k]).astype(float).to_numpy()
    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        rows.append({'outcome': k, 'note': 'too rare to model'}); continue
    try:
        b, se = logit_hc1(X, y)
        if abs(b[1]) > 7 or not np.isfinite(se[1]):
            rows.append({'outcome': k, 'note': 'separation (present in only one group): compare the shares instead',
                         'share_ai_pct': round(100 * y[model_df['is_ai'] == 1].mean(), 1), 'share_other_pct': round(100 * y[model_df['is_ai'] == 0].mean(), 1)})
            continue
        rows.append({'outcome': k, 'odds_ratio_ai': round(float(np.exp(b[1])), 3), 'ci_low': round(float(np.exp(b[1] - 1.96 * se[1])), 3),
                     'ci_high': round(float(np.exp(b[1] + 1.96 * se[1])), 3), 'p': float(2 * norm.sf(abs(b[1] / se[1]))),
                     'share_ai_pct': round(100 * y[model_df['is_ai'] == 1].mean(), 1), 'share_other_pct': round(100 * y[model_df['is_ai'] == 0].mean(), 1)})
    except np.linalg.LinAlgError:
        rows.append({'outcome': k, 'note': 'did not converge'})
reg = pd.DataFrame(rows)
reg.to_csv(os.path.join(RES_DIR, 'ext24_regressions.csv'), index=False)
SUMMARY['regressions_ai_vs_other_fakes_2023plus'] = reg.to_dict('records')
print(reg.to_string(index=False))

# %% [markdown]
# ## C4. Certainty: AI vs other fakes, and within AI fakes by format and fact-checker

# %%
cert_rows = []
for g, gname in GROUPS.items():
    f = rec[rec['manipulation_weak'] == g]
    for lvl, c in f['certainty'].value_counts().sort_index().items():
        cert_rows.append({'slice': 'group', 'value': gname, 'certainty': int(lvl), 'n': int(c), 'pct': round(100 * c / len(f), 1)})
ai_rec = rec[rec['manipulation_weak'] == 'ai_generated']
for dim in ['media_type', 'source', lang_col]:
    for val, f in ai_rec.groupby(dim):
        if len(f) < 10:
            continue
        k = int(f['hedged'].sum()); lo, hi = wilson(k, len(f))
        cert_rows.append({'slice': 'ai_by_' + dim, 'value': val, 'certainty': 'hedged(<=4)', 'n': len(f), 'k': k,
                          'pct': round(100 * k / len(f), 1), 'ci_low': round(100 * lo, 1), 'ci_high': round(100 * hi, 1)})
cert = pd.DataFrame(cert_rows)
cert.to_csv(os.path.join(RES_DIR, 'ext23_certainty.csv'), index=False)
print(cert.to_string(index=False))

# %% [markdown]
# ## C5. Timelines: what evidence AI fact-checks use, tool citations, first mentions, and date sanity checks
#
# Date checks: TrueMedia.org launched in April 2024 and shut down after 13 January 2025; IIT Jodhpur's Itisaar
# launched in February 2024. Mentions well outside those windows point to regex errors (or to articles
# discussing the tools later). Generator first-mention dates can be compared with their public release dates.

# %%
ai_all = df[df['manipulation_weak'] == 'ai_generated']
TL = ['glitches', 'ai_detector', 'ai_watermark', 'no_corroboration', 'reverse_search', 'expert', 'account_record']
tl_rows = []
for h, f in ai_all.groupby('half'):
    row = {'half': h, 'n_ai': len(f), 'generator_named_pct': round(100 * f['generator_named'].mean(), 1),
           'hedged_pct': round(100 * f['hedged'].mean(), 1), 'mean_depth': round(f['depth'].mean(), 2)}
    row.update({k + '_pct': round(100 * f['ev_' + k].mean(), 1) for k in TL})
    tl_rows.append(row)
tl_ai = pd.DataFrame(tl_rows)
tl_all = df.groupby('year').agg(n=('doc_id', 'size'), reverse_search_pct=('ev_reverse_search', 'mean'),
                                ai_detector_pct=('ev_ai_detector', 'mean'), ai_watermark_pct=('ev_ai_watermark', 'mean'),
                                glitches_pct=('ev_glitches', 'mean')).reset_index()
for c in [c for c in tl_all.columns if c.endswith('_pct')]:
    tl_all[c] = (100 * tl_all[c]).round(2)
pd.concat([tl_ai.assign(scope='ai_fakes_by_half'), tl_all.assign(scope='all_factchecks_by_year')]).to_csv(
    os.path.join(RES_DIR, 'ext21_evidence_timeline.csv'), index=False)
print(tl_ai.to_string(index=False))

tool_cols = ['tool_' + k for k in list(DETECTORS) + list(OSINT)]
tools = df.groupby('half')[tool_cols].sum().astype(int)
tools.columns = [c[5:] for c in tools.columns]
tools.to_csv(os.path.join(RES_DIR, 'ext22_tool_mentions_by_half.csv'))
by_src = df[df['year'] >= 2023].groupby('source')[tool_cols].mean().mul(100).round(2)
by_src.columns = [c[5:] for c in by_src.columns]
by_src.to_csv(os.path.join(RES_DIR, 'ext22c_tool_mentions_by_source_2023plus_pct.csv'))
first = {}
for k in list(DETECTORS) + list(OSINT):
    d = df.loc[df['tool_' + k], 'date']
    first[k] = {'first_mention': str(d.min().date()) if len(d) else None, 'n_articles': int(len(d))}
gen_first = {}
for name in ['sora', 'veo', 'gemini', 'nano banana', 'grok', 'midjourney', 'dall', 'stable diffusion', 'kling', 'hailuo', 'runway',
             'elevenlabs', 'heygen', 'meta ai', 'chatgpt', 'firefly', 'seedance', 'hedra']:
    d = df.loc[df['body_clean'].str.contains(r'\b' + name.replace(' ', r'\s?')), 'date']
    gen_first[name] = {'first_mention': str(d.min().date()) if len(d) else None, 'n_articles': int(len(d))}
pd.DataFrame([{'kind': 'tool', 'name': k, **v} for k, v in first.items()] +
             [{'kind': 'generator', 'name': k, **v} for k, v in gen_first.items()]).to_csv(
    os.path.join(RES_DIR, 'ext22b_first_mentions.csv'), index=False)
checks = {
    'truemedia_before_2024_04': int((df['tool_truemedia'] & (df['date'] < '2024-04-01')).sum()),
    'truemedia_2024_04_to_2025_01': int((df['tool_truemedia'] & (df['date'] >= '2024-04-01') & (df['date'] < '2025-02-01')).sum()),
    'truemedia_after_2025_01': int((df['tool_truemedia'] & (df['date'] >= '2025-02-01')).sum()),
    'itisaar_before_2024_02': int((df['tool_itisaar'] & (df['date'] < '2024-02-01')).sum()),
    'itisaar_from_2024_02': int((df['tool_itisaar'] & (df['date'] >= '2024-02-01')).sum()),
    'any_detector_before_2022': int((df['ev_ai_detector'] & (df['year'] < 2022)).sum()),
}
SUMMARY['date_sanity_checks'] = checks
SUMMARY['first_mentions'] = {'tools': first, 'generators': gen_first}
print('Date checks:', checks)

# %% [markdown]
# ## C6. Detector scores and disagreement
#
# Among articles that name an AI detector: how many report a numeric score, what the scores are, how many cite two or
# more detectors, and how often the article admits that detectors disagreed or were inconclusive.

# %%
DET_ANY = re.compile("|".join(v for k, v in DETECTORS.items() if k != 'generic_detector'))
SCORE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?(?:%|percent|प्रतिशत)")
DISAGREE = re.compile(r"(?:mixed|conflicting|contradictory|varying|inconsistent|inconclusive|different) (?:results?|verdicts?|outcomes?|readings?)|"
                      r"(?:tools?|detectors?) (?:disagreed|differed|gave different)|while (?:another|other) (?:tool|detector)|अलग[- ]अलग नतीजे")
det = df[df['ev_ai_detector']].copy()
scores, has_score, disagree = [], [], []
for t in det['body_clean']:
    found = []
    for m in DET_ANY.finditer(t):
        for s in SCORE.finditer(t[m.start(): m.end() + 120]):
            v = float(s.group(1))
            if 0 <= v <= 100:
                found.append(v)
    scores.extend(found); has_score.append(bool(found)); disagree.append(bool(DISAGREE.search(t)))
det['has_score'], det['disagreement'] = has_score, disagree
scores = np.array(scores)
det_summary = {
    'articles_naming_a_detector': int(len(det)),
    'share_with_numeric_score': round(float(np.mean(has_score)), 3) if len(det) else None,
    'n_scores': int(len(scores)), 'median_score': float(np.median(scores)) if len(scores) else None,
    'share_scores_ge_90': round(float((scores >= 90).mean()), 3) if len(scores) else None,
    'share_citing_2plus_named_detectors': round(float((det['n_detectors'] >= 2).mean()), 3) if len(det) else None,
    'share_admitting_disagreement_or_inconclusive': round(float(np.mean(disagree)), 3) if len(det) else None,
    'by_manipulation': det['manipulation_weak'].value_counts().to_dict(),
}
pd.DataFrame([det_summary]).to_csv(os.path.join(RES_DIR, 'ext25_detector_scores.csv'), index=False)
SUMMARY['detectors'] = det_summary
print(json.dumps(det_summary, indent=1))

# %% [markdown]
# ## C7. Figures

# %%
show = ['reverse_search', 'no_corroboration', 'glitches', 'ai_detector', 'ai_watermark', 'expert', 'account_record',
        'official_source', 'subject_testimony', 'prior_debunk', 'incongruity', 'admission']
pv = by_group[by_group['evidence'].isin(show)].pivot(index='evidence', columns='group', values='pct').reindex(show)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={'width_ratios': [1.4, 1]})
yy = np.arange(len(show))
for off, (gname, colr) in zip([-0.2, 0, 0.2], [('AI-generated', '#1f5fa8'), ('Out-of-context', '#9a9a9a'), ('Edited', '#d9a441')]):
    if gname in pv:
        ax[0].barh(yy + off, pv[gname], height=0.2, color=colr, label=gname)
ax[0].set_yticks(yy); ax[0].set_yticklabels(show); ax[0].invert_yaxis()
ax[0].set(xlabel='% of fact-checks stating this evidence (2023–2026)', title='(a) Evidence used, by kind of fake')
ax[0].legend(frameon=False, fontsize=7)
cg = cert[cert['slice'] == 'group'].pivot(index='value', columns='certainty', values='pct').fillna(0)
cg = cg.reindex([g for g in ['AI-generated', 'Out-of-context', 'Edited', 'Fabricated'] if g in cg.index])
left = np.zeros(len(cg))
for lvl, colr in zip([6, 5, 4, 3, 2], ['#1f5fa8', '#5b8ac2', '#9db8dc', '#d9a441', '#c0504d']):
    if lvl in cg:
        ax[1].barh(cg.index, cg[lvl], left=left, color=colr, label=str(lvl)); left += cg[lvl].to_numpy()
ax[1].invert_yaxis(); ax[1].set(xlabel='% of fact-checks', title='(b) Certainty of the conclusion')
ax[1].legend(title='level', frameon=False, fontsize=7, ncol=5, loc='lower center', bbox_to_anchor=(0.5, -0.45))
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'ext_verification_evidence.png')); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 2.8))
d = tl_ai[tl_ai['n_ai'] >= 20]
for k, st in zip(['glitches', 'ai_detector', 'ai_watermark', 'no_corroboration', 'reverse_search'], ['-o', '-s', '-^', '--', ':']):
    ax.plot(d['half'], d[k + '_pct'], st, ms=3, label=k)
ax.set(ylabel='% of AI fact-checks', title='Evidence cited in AI fact-checks, by half-year')
ax.legend(frameon=False, fontsize=7); plt.setp(ax.get_xticklabels(), rotation=45)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'ext_verification_timeline.png')); plt.close(fig)

# %% [markdown]
# ## C8. Hand-check sheet C (150 articles, stratified)
#
# Strata (with target sizes): AI fakes 2023+ (60), out-of-context 2023+ (30), edited 2023+ (20), other 2023+ (10),
# any article before 2023 (15), Hindi 2023+ (15). Each stratum's population size and sample size are saved in the key
# file, so the hand-coded prevalences can be weighted back to the corpus. Regex results are **not** shown to labellers.

# %%
N_TARGET = {'hindi_2023plus': 15, 'pre2023': 15, 'ai_2023plus': 60, 'ooc_2023plus': 30, 'edited_2023plus': 20, 'other_2023plus': 10}
def stratum(r):
    if r['year'] >= 2023 and r[lang_col] == 'hi': return 'hindi_2023plus'
    if r['year'] < 2023: return 'pre2023'
    return {'ai_generated': 'ai_2023plus', 'out_of_context': 'ooc_2023plus', 'edited': 'edited_2023plus'}.get(r['manipulation_weak'], 'other_2023plus')
df['stratum'] = df.apply(stratum, axis=1)
usable = df[df['body_clean'].str.len() > 200]
parts = []
for s_, n_ in N_TARGET.items():
    pool_s = usable[usable['stratum'] == s_]
    take = pool_s.sample(min(n_, len(pool_s)), random_state=SEED)
    parts.append(take.assign(N_stratum=len(df[df['stratum'] == s_]), n_stratum=len(take)))
sampC = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
sampC['row_id'] = [f'C{k + 1:03d}' for k in range(len(sampC))]
sheetC = sampC[['row_id', 'url', 'title', 'claim_text']].copy()
sheetC['conclusion_excerpt'] = sampC['concl'].str[:700]
for k in EV:
    sheetC['ev_' + k] = ''
sheetC['certainty'] = ''; sheetC['note'] = ''
sheetC.to_csv(os.path.join(RES_DIR, 'ext26_verification_handcheck.csv'), index=False, encoding='utf-8-sig')
keyC = sampC[['row_id', 'doc_id', 'stratum', 'N_stratum', 'n_stratum', 'manipulation_weak', 'year', 'certainty'] + ['ev_' + k for k in EV]]
keyC.to_csv(os.path.join(RES_DIR, 'ext26b_verification_handcheck_key.csv'), index=False)
SUMMARY['handcheck_C_rows'] = sampC['stratum'].value_counts().to_dict()
print(f'Hand-check sheet C written: {len(sheetC)} articles', SUMMARY['handcheck_C_rows'])

# %% [markdown]
# ## Save

# %%
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

SUMMARY['evidence_overall_pct'] = df[['ev_' + k for k in EV]].mean().mul(100).round(2).to_dict()
SUMMARY['certainty_overall'] = df['certainty'].value_counts().sort_index().to_dict()
SUMMARY['runtime_seconds'] = round(time.time() - T0)
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_14_verification.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('Part C results saved.')

# %% [markdown]
# # Part D · Automatic checking with open AI models (replaces hand-checking)
#
# The rules above produced three check sheets (A, B, C). Here an open model running inside Colab fills them, after
# first being tested against our 400-item human gold set. A second, different model codes 50 rows of sheet C
# independently, which gives an inter-coder agreement.

# %% [markdown]
# ## D1. Load the models
#
# On a T4 GPU the models load in 4-bit (about 5.5 GB and 2.5 GB). Without a GPU the notebook falls back to much
# smaller models on CPU, which is slow and less accurate, so please switch to the T4 runtime.

# %%
from sklearn.metrics import cohen_kappa_score, f1_score as _f1
MOCK = os.environ.get('MOCK_LLM') == '1'          # only used for offline testing of this notebook
MODEL_1, MODEL_2 = 'Qwen/Qwen2.5-7B-Instruct', 'microsoft/Phi-3.5-mini-instruct'
if not MOCK:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    GPU = torch.cuda.is_available()
    if not GPU:
        print('⚠️  No GPU found. Runtime -> Change runtime type -> T4 GPU is strongly recommended. Falling back to small CPU models.')
        MODEL_1, MODEL_2 = 'Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct'
    else:
        print('GPU:', torch.cuda.get_device_name(0))

_loaded = {}
def load(name):
    if name in _loaded:
        return _loaded[name]
    for other in list(_loaded):                     # keep one model in memory at a time
        del _loaded[other]
    if not MOCK:
        import gc; gc.collect(); torch.cuda.empty_cache() if GPU else None
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = 'left'
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if GPU:
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map='auto')
        else:
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        model.eval()
        _loaded[name] = (tok, model)
    else:
        _loaded[name] = (None, None)
    return _loaded[name]

SYSTEM = ('You are a careful research assistant annotating Indian fact-check articles (English or Hindi). '
          'Answer ONLY with one JSON object, no other text.')

def parse_json(s):
    m = re.search(r'\{.*\}', s, re.S)
    if not m:
        return None
    t = m.group(0)
    for cand in (t, re.sub(r',\s*([}\]])', r'\1', t), t.replace("'", '"')):
        try:
            return json.loads(cand)
        except Exception:
            pass
    return None

def run_llm(name, task, items, make_prompt, max_new_tokens, batch_size, mock_fn):
    """items: list of (id, payload). Answers are cached in results/llm_cache_<task>_<model>.jsonl so a rerun resumes."""
    cache_path = os.path.join(RES_DIR, f"llm_cache_{task}_{name.split('/')[-1]}.jsonl")
    done = {}
    if os.path.exists(cache_path):
        for line in open(cache_path, encoding='utf-8'):
            r = json.loads(line); done[r['id']] = r
    todo = [(i, p) for i, p in items if i not in done]
    print(f'{task} with {name}: {len(done)} cached, {len(todo)} to do')
    if todo:
        tok, model = load(name)
        t0 = time.time()
        with open(cache_path, 'a', encoding='utf-8') as fh:
            for b in range(0, len(todo), batch_size):
                chunk = todo[b:b + batch_size]
                if MOCK:
                    outs = [json.dumps(mock_fn(p)) for _, p in chunk]
                else:
                    texts = [tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': make_prompt(p)}],
                                                     tokenize=False, add_generation_prompt=True) for _, p in chunk]
                    enc = tok(texts, return_tensors='pt', padding=True).to(model.device)
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
                    outs = tok.batch_decode(gen[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
                for (i, _), o in zip(chunk, outs):
                    r = {'id': i, 'raw': o, 'parsed': parse_json(o)}
                    done[i] = r; fh.write(json.dumps(r, ensure_ascii=False) + '\n')
                fh.flush()
                if (b // batch_size) % 10 == 0:
                    el = time.time() - t0; rate = (b + len(chunk)) / max(el, 1e-6)
                    print(f'  {b + len(chunk)}/{len(todo)}  ({el / 60:.1f} min, ~{(len(todo) - b - len(chunk)) / max(rate, 1e-6) / 60:.0f} min left)')
    bad = sum(1 for i, _ in items if done[i]['parsed'] is None)
    if bad:
        print(f'  {bad} answers could not be parsed and are left empty')
    return {i: done[i]['parsed'] for i, _ in items}

body_by_doc = dict(zip(df['doc_id'], df['body']))
meta_by_doc = df.set_index('doc_id')[['title', 'claim_text', 'verdict', 'source', 'date']].to_dict('index')
def excerpt(doc_id, n):
    t = re.sub(r'\s+', ' ', str(body_by_doc.get(doc_id, '')))
    return t[:n]
SUMMARY['models'] = {'coder_1': MODEL_1, 'coder_2': MODEL_2, 'mock': MOCK}

# %% [markdown]
# ## D2. How reliable is the model? Check against the 400-item human gold set
#
# Same input as our classifiers (title + claim text), zero-shot, with the same label definitions used for the gold set.

# %%
MANIP = ['ai_generated', 'edited', 'fabricated', 'out_of_context', 'satire', 'other']
TOPIC = ['politics', 'communal', 'health', 'scam_finance', 'entertainment_sports', 'international', 'disaster_accident', 'other']
DEFS = ('Manipulation type (how the content was faked): ai_generated = made or altered with AI (deepfake, voice clone, AI image); '
        'edited = doctored/morphed/cropped/spliced without AI; fabricated = invented quote, fake document, fake screenshot or fake news report; '
        'out_of_context = genuine media shared with a false date, place or story; satire = parody or satire taken as real; other = none of these.\n'
        'Topic: politics; communal (religion/caste/community conflict); health; scam_finance (fraud, fake schemes, money); '
        'entertainment_sports; international (other countries, foreign affairs, wars abroad, India-Pakistan); '
        'disaster_accident (natural disasters, accidents, crashes); other.')
def gold_prompt(p):
    return (f'{DEFS}\n\nFact-check title: {p["title"]}\nClaim: {p["claim"]}\n\n'
            f'Return JSON: {{"manipulation": one of {MANIP}, "topic": one of {TOPIC}}}')
gtest = df.merge(gold, on='doc_id')
items = [(r.doc_id, {'title': r.title[:300], 'claim': r.claim_text[:500], 'gm': r.gold_manipulation, 'gt': r.gold_topic}) for r in gtest.itertuples()]
mock_rng = np.random.default_rng(0)
gold_ans = run_llm(MODEL_1, 'gold', items, gold_prompt, 40, 16,
                   lambda p: {'manipulation': p['gm'] if mock_rng.random() < .6 else 'other', 'topic': p['gt'] if mock_rng.random() < .65 else 'other'})
rows = []
for task, col, labels, key in [('manipulation', 'gold_manipulation', MANIP, 'manipulation'), ('topic', 'gold_topic', TOPIC, 'topic')]:
    y = gtest[col].to_numpy()
    pred = np.array([str((gold_ans.get(d) or {}).get(key, 'other')).strip().lower() for d in gtest['doc_id']])
    pred = np.where(np.isin(pred, labels), pred, 'other')
    rows.append({'task': task, 'model': MODEL_1, 'n': len(y), 'accuracy': round(float((pred == y).mean()), 3),
                 'macro_f1': round(float(_f1(y, pred, average='macro', zero_division=0)), 3), 'kappa': round(float(cohen_kappa_score(y, pred)), 3),
                 'ai_class_f1': round(float(_f1(y == 'ai_generated', pred == 'ai_generated', zero_division=0)), 3) if task == 'manipulation' else None})
    gtest['llm_' + task] = pred
gold_check = pd.DataFrame(rows)
gold_check.to_csv(os.path.join(RES_DIR, 'ext30_llm_gold_check.csv'), index=False)
gtest[['doc_id', 'gold_manipulation', 'llm_manipulation', 'gold_topic', 'llm_topic']].to_csv(os.path.join(RES_DIR, 'ext30b_llm_gold_predictions.csv'), index=False)
SUMMARY['gold_check'] = gold_check.to_dict('records')
print(gold_check.to_string(index=False))
print('For comparison (paper, gold set): TF-IDF+LR macro-F1 0.550 type / 0.614 topic; keyword rules 0.184 / 0.588.')

# %% [markdown]
# ## D3. Fill sheet A (Part A): genuine media falsely called AI?

# %%
pA = os.path.join(RES_DIR, 'ext11_liars_dividend_handcheck.csv')
if not os.path.exists(pA):
    print('Sheet A not found.')
else:
    sA = pd.read_csv(pA, encoding='utf-8-sig')
    def a_prompt(p):
        return ('Read this fact-check.\n'
                f'Title: {p["title"]}\nClaim: {p["claim"]}\nVerdict field: {p["verdict"]}\nArticle (start): {p["body"]}\n\n'
                'Question: does the fact-check conclude that a photo, video or audio clip is GENUINE (real, not made with AI), '
                'AND that someone had claimed it was AI-generated or a deepfake? Answer 0 if the media really was AI-made, '
                'if it is fake in another way (edited, old, misattributed), or if no "it is AI" claim is involved.\n'
                'Return JSON: {"label": 0 or 1, "reason": "<10 words>"}')
    items = [(r.doc_id, {'title': str(r.title)[:300], 'claim': str(r.claim_text)[:400], 'verdict': str(r.verdict)[:60], 'body': excerpt(r.doc_id, 2500)})
             for r in sA.itertuples()]
    ans = run_llm(MODEL_1, 'sheetA', items, a_prompt, 40, 4, lambda p: {'label': int('real' in p['title'].lower()), 'reason': 'mock'})
    sA['label'] = [(ans.get(d) or {}).get('label', '') for d in sA['doc_id']]
    sA['note'] = ['auto: ' + str((ans.get(d) or {}).get('reason', '')) for d in sA['doc_id']]
    sA.to_csv(os.path.join(RES_DIR, 'ext11_liars_dividend_handcheck_labeled.csv'), index=False, encoding='utf-8-sig')
    SUMMARY['sheetA'] = {'rows': len(sA), 'label_1': int((pd.to_numeric(sA['label'], errors='coerce') == 1).sum())}
    print('Sheet A labelled:', SUMMARY['sheetA'])

# %% [markdown]
# ## D4. Fill sheet B (Part B): do the two fact-checks debunk the same claim?

# %%
pB = os.path.join(RES_DIR, 'ext15_duplicate_pairs_handcheck.csv')
if not os.path.exists(pB):
    print('Sheet B not found.')
else:
    sB = pd.read_csv(pB, encoding='utf-8-sig')
    keyB = pd.read_csv(os.path.join(RES_DIR, 'ext15b_duplicate_pairs_key.csv')).set_index('pair_id')
    def b_prompt(p):
        return ('Two fact-check articles from different organisations.\n'
                f'Article 1 title: {p["t1"]}\nArticle 1 claim: {p["c1"]}\nArticle 1 (start): {p["b1"]}\n\n'
                f'Article 2 title: {p["t2"]}\nArticle 2 claim: {p["c2"]}\nArticle 2 (start): {p["b2"]}\n\n'
                'Question: do both articles debunk the SAME specific claim (the same piece of media or the same false statement)? '
                'Answer 0 if they are about different claims, even if the topic or person is the same.\n'
                'Return JSON: {"label": 0 or 1, "reason": "<10 words>"}')
    items = []
    for r in sB.itertuples():
        k = keyB.loc[r.pair_id]
        first_is_i = str(meta_by_doc.get(k['doc_i'], {}).get('title', '')) == str(r.title_first)
        d1, d2 = (k['doc_i'], k['doc_j']) if first_is_i else (k['doc_j'], k['doc_i'])
        items.append((r.pair_id, {'t1': str(r.title_first)[:300], 'c1': str(r.claim_text_first)[:400], 'b1': excerpt(d1, 900),
                                  't2': str(r.title_second)[:300], 'c2': str(r.claim_text_second)[:400], 'b2': excerpt(d2, 900),
                                  'sim': float(k['sim'])}))
    ans = run_llm(MODEL_1, 'sheetB', items, b_prompt, 40, 4, lambda p: {'label': int(p['sim'] >= 0.55), 'reason': 'mock'})
    sB['label'] = [(ans.get(i) or {}).get('label', '') for i in sB['pair_id']]
    sB['note'] = ['auto: ' + str((ans.get(i) or {}).get('reason', '')) for i in sB['pair_id']]
    sB.to_csv(os.path.join(RES_DIR, 'ext15_duplicate_pairs_handcheck_labeled.csv'), index=False, encoding='utf-8-sig')
    SUMMARY['sheetB'] = {'rows': len(sB), 'label_1': int((pd.to_numeric(sB['label'], errors='coerce') == 1).sum())}
    print('Sheet B labelled:', SUMMARY['sheetB'])

# %% [markdown]
# ## D5. Fill sheet C (Part C): evidence and certainty, by two independent models

# %%
EVC = ['reverse_search', 'glitches', 'incongruity', 'no_corroboration', 'prior_debunk', 'ai_watermark', 'subject_testimony',
       'official_source', 'expert', 'account_record', 'admission', 'ai_detector']
EV_DEFS = {
    'reverse_search': 'found the original or an earlier copy (reverse image search, Google Lens, keyframes, InVID, archive)',
    'glitches': 'visual or audio tells (extra fingers, garbled text, distortions, lip-sync errors, robotic voice)',
    'incongruity': 'does not fit reality (wrong location or landmarks, weather, physically impossible)',
    'no_corroboration': 'no credible news report or official record of the event exists',
    'prior_debunk': 'the same or a similar claim was debunked before',
    'ai_watermark': 'an AI watermark, label or provenance signal (Sora/Gemini/Meta AI logo, SynthID, C2PA, AI-info label); NOT a TV channel logo',
    'subject_testimony': 'the person shown denied or clarified',
    'official_source': 'police, government, company or other official statement, or the fact-checker contacted a source',
    'expert': 'an outside expert, forensic lab or the Deepfakes Analysis Unit',
    'account_record': "the posting account's bio, past posts or disclaimer",
    'admission': 'the creator admitted it was AI, edited or satire',
    'ai_detector': 'an AI-detection tool was run (Hive, AI or Not, TrueMedia, Itisaar, etc.)',
}
CERT = ('certainty of the conclusion: 6 = states it flatly ("is AI-generated", "is false"); 5 = "almost certainly", "highly likely"; '
        '4 = "likely", "appears to be"; 3 = "may", "could", "suggests"; 2 = "could not verify", "inconclusive"; 1 = no verdict given')
pC = os.path.join(RES_DIR, 'ext26_verification_handcheck.csv')
if not os.path.exists(pC):
    print('Sheet C not found.')
else:
    sC = pd.read_csv(pC, encoding='utf-8-sig')
    keyC = pd.read_csv(os.path.join(RES_DIR, 'ext26b_verification_handcheck_key.csv')).set_index('row_id')
    def c_prompt(p):
        defs = '\n'.join(f'- {k}: {v}' for k, v in EV_DEFS.items())
        return ('Read this fact-check article. For each kind of evidence, answer 1 if the article STATES that this evidence was used '
                f'to reach its verdict, else 0.\n{defs}\nAlso give the {CERT}.\n\n'
                f'Title: {p["title"]}\nArticle: {p["body"]}\n\n'
                'Return JSON with exactly these keys: {' + ', '.join(f'"{k}": 0 or 1' for k in EVC) + ', "certainty": 1-6}')
    items = [(r.row_id, {'title': str(r.title)[:300], 'body': excerpt(keyC.loc[r.row_id, 'doc_id'], 4500),
                         'rule': keyC.loc[r.row_id].to_dict()}) for r in sC.itertuples()]
    def mock_c(p):
        out = {k: int(p['rule']['ev_' + k]) if mock_rng.random() > .1 else 1 - int(p['rule']['ev_' + k]) for k in EVC}
        out['certainty'] = int(p['rule']['certainty']); return out
    for model_name, rows_ids, out_name in [(MODEL_1, None, 'ext26_verification_handcheck_labeled.csv'),
                                           (MODEL_2, [f'C{k:03d}' for k in range(1, 51)], 'ext26_verification_handcheck_labeled_coder2.csv')]:
        it = items if rows_ids is None else [x for x in items if x[0] in set(rows_ids)]
        ans = run_llm(model_name, 'sheetC', it, c_prompt, 160, 2, mock_c)
        out = sC[sC['row_id'].isin([i for i, _ in it])].copy()
        for k in EVC + ['certainty']:
            col = 'ev_' + k if k != 'certainty' else k
            vals = []
            for i in out['row_id']:
                v = (ans.get(i) or {}).get(k, '')
                try:
                    v = int(v)
                except Exception:
                    v = ''
                vals.append(v)
            out[col] = vals
        out['note'] = 'auto: ' + model_name
        out.to_csv(os.path.join(RES_DIR, out_name), index=False, encoding='utf-8-sig')
        print(f'Sheet C labelled by {model_name}: {len(out)} rows -> {out_name}')
    SUMMARY['sheetC'] = {'rows_coder1': len(sC), 'rows_coder2': min(50, len(sC))}

# %% [markdown]
# ## Save

# %%
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o
SUMMARY['runtime_seconds'] = round(time.time() - T0)
json.dump(clean(SUMMARY), open(os.path.join(RES_DIR, 'ext_summary_15_auto_check.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('✅ Automatic labels saved.')

# %% [markdown]
# # Part E · Final results
#
# ## E1. Parts A and B: precision of the rules and the corrected duplication results

# %%
summ_path = os.path.join(RES_DIR, 'ext_summary_13_new_findings.json')
s = json.load(open(summ_path, encoding='utf-8'))

# ---- Part A: liar's dividend
lab_path = os.path.join(RES_DIR, 'ext11_liars_dividend_handcheck_labeled.csv')
if not os.path.exists(lab_path):
    print('Part A: no labelled file yet (results/ext11_liars_dividend_handcheck_labeled.csv).')
else:
    lab = pd.read_csv(lab_path, encoding='utf-8-sig')
    lab['label'] = pd.to_numeric(lab['label'], errors='coerce')
    done = lab.dropna(subset=['label'])
    print(f'Part A: {len(done)} of {len(lab)} rows labelled')
    rows = []
    for tier in ['strict', 'broad_only']:
        t = done[done['tier'] == tier]
        k, n = int((t['label'] == 1).sum()), len(t)
        lo, hi = wilson(k, n) if n else (np.nan, np.nan)
        rows.append({'tier': tier, 'n_checked': n, 'true_cases': k, 'precision': round(k / n, 3) if n else None,
                     'ci_low': round(lo, 3) if n else None, 'ci_high': round(hi, 3) if n else None})
    prec = pd.DataFrame(rows)
    sp = done[done['tier'] == 'strict'].merge(df[['doc_id', 'year', 'manipulation_weak', 'topic_weak', 'media_type']],
                                              on='doc_id', suffixes=('', '_df'))
    conf = sp[sp['label'] == 1]
    prec.to_csv(os.path.join(RES_DIR, 'ext12_liars_dividend_precision.csv'), index=False)
    conf[['doc_id', 'year', 'source', 'url', 'title', 'manipulation_weak_df', 'topic_weak', 'media_type']].to_csv(
        os.path.join(RES_DIR, 'ext12b_liars_dividend_confirmed.csv'), index=False)
    s['handcheck_A'] = clean({'precision': prec.to_dict('records'), 'confirmed_total': len(conf),
                              'confirmed_up_to_2022': int((conf['year'] <= 2022).sum()), 'confirmed_from_2023': int((conf['year'] >= 2023).sum()),
                              'confirmed_by_year': {str(k): int(v) for k, v in conf['year'].value_counts().sort_index().items()},
                              'confirmed_labelled_ai_generated': int((conf['manipulation_weak_df'] == 'ai_generated').sum()),
                              'confirmed_topics': conf['topic_weak'].value_counts().to_dict(),
                              'confirmed_media': conf['media_type'].value_counts().to_dict()})
    print(prec.to_string(index=False))

# ---- Part B: duplicated effort
labB = os.path.join(RES_DIR, 'ext15_duplicate_pairs_handcheck_labeled.csv')
if not os.path.exists(labB):
    print('Part B: no labelled file yet (results/ext15_duplicate_pairs_handcheck_labeled.csv).')
else:
    lb = pd.read_csv(labB, encoding='utf-8-sig')[['pair_id', 'label']]
    key = pd.read_csv(os.path.join(RES_DIR, 'ext15b_duplicate_pairs_key.csv'))
    lb = key.merge(lb, on='pair_id')
    lb['label'] = pd.to_numeric(lb['label'], errors='coerce')
    lb = lb.dropna(subset=['label'])
    print(f'Part B: {len(lb)} pairs labelled')
    rows = []
    for band, g in lb.groupby('band', sort=True):
        k, n = int((g['label'] == 1).sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({'band': band, 'lower': float(str(band).split('-')[0]), 'n_checked': n, 'same_claim': k,
                     'precision': round(k / n, 3), 'ci_low': round(lo, 3), 'ci_high': round(hi, 3)})
    pb = pd.DataFrame(rows).sort_values('lower').reset_index(drop=True)
    # reported threshold: the lowest band from which every band upwards has precision of at least 0.8
    ok = pb['precision'] >= 0.8
    chosen = 0.75
    for k_ in range(len(pb)):
        if ok.iloc[k_:].all():
            chosen = float(pb['lower'].iloc[k_]); break
    pb.to_csv(os.path.join(RES_DIR, 'ext16_duplicate_pairs_precision.csv'), index=False)
    print(pb.to_string(index=False)); print('Chosen threshold:', chosen)
    p, out, row = summarise(chosen)
    yr = []
    for y in FULL_YEARS:
        f = out[out['year'] == y]
        if len(f):
            k = int(f['dup'].sum()); lo, hi = wilson(k, len(f))
            yr.append({'year': y, 'n_en': len(f), 'duplicated': k, 'dup_pct': round(100 * k / len(f), 2),
                       'ci_low': round(100 * lo, 2), 'ci_high': round(100 * hi, 2), 'repeat_pct': round(100 * f['repeat'].mean(), 2)})
    pd.DataFrame(yr).to_csv(os.path.join(RES_DIR, 'ext17_duplication_final.csv'), index=False)
    rec = out[out['year'] >= 2023]
    dm = rec.groupby('manipulation_weak')['dup'].agg(['mean', 'size'])
    dt = rec.groupby('topic_weak')['dup'].agg(['mean', 'size'])
    pd.concat([dm.assign(dimension='manipulation'), dt.assign(dimension='topic')]).rename(
        columns={'mean': 'dup_rate', 'size': 'n'}).to_csv(os.path.join(RES_DIR, 'ext17b_duplication_final_by_type_topic.csv'))
    lags = out['lag_to_first'].dropna()
    row['lag_quartiles_days'] = [float(q) for q in np.percentile(lags, [25, 50, 75])] if len(lags) else None
    row['lag_share_within_1_day'] = round(float((lags <= 1).mean()), 3) if len(lags) else None
    s['handcheck_B'] = clean({'precision_by_band': pb.to_dict('records'), 'chosen_threshold': chosen, 'final': row, 'by_year': yr})
    print(json.dumps(clean(row), indent=1))

json.dump(clean(s), open(summ_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('E1 saved.')

# %% [markdown]
# ## E2. Part C: how accurate are the rules, and do the main contrasts hold on the independent labels?

# %%
from sklearn.metrics import cohen_kappa_score
p1 = os.path.join(RES_DIR, 'ext26_verification_handcheck_labeled.csv')
p2 = os.path.join(RES_DIR, 'ext26_verification_handcheck_labeled_coder2.csv')
summ_path = os.path.join(RES_DIR, 'ext_summary_14_verification.json')
if not os.path.exists(p1):
    print('No labelled file yet: upload results/ext26_verification_handcheck_labeled.csv, then run this cell again.')
else:
    key = pd.read_csv(os.path.join(RES_DIR, 'ext26b_verification_handcheck_key.csv'))
    h1 = pd.read_csv(p1, encoding='utf-8-sig')
    m = key.merge(h1[['row_id'] + ['ev_' + k for k in EV] + ['certainty']], on='row_id', suffixes=('_rule', '_human'))
    m['w'] = m['N_stratum'] / m['n_stratum']
    rows = []
    for k in EV:
        hcol, rcol = f'ev_{k}_human', f'ev_{k}_rule'
        x = m[[hcol, rcol, 'w', 'manipulation_weak']].copy()
        x[hcol] = pd.to_numeric(x[hcol], errors='coerce'); x = x.dropna(subset=[hcol])
        hv, rv = x[hcol].astype(int).to_numpy(), x[rcol].astype(int).to_numpy()
        tp, fp, fn = int(((hv == 1) & (rv == 1)).sum()), int(((hv == 0) & (rv == 1)).sum()), int(((hv == 1) & (rv == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan; rec_ = tp / (tp + fn) if tp + fn else np.nan
        ai = x['manipulation_weak'] == 'ai_generated'
        rows.append({'evidence': k, 'n': len(x), 'human_positive': int(hv.sum()), 'rule_precision': round(prec, 3), 'rule_recall': round(rec_, 3),
                     'rule_f1': round(2 * prec * rec_ / (prec + rec_), 3) if prec + rec_ else np.nan,
                     'human_pct_ai_fakes': round(100 * hv[ai.to_numpy()].mean(), 1) if ai.any() else np.nan,
                     'human_pct_other_fakes_weighted': round(100 * np.average(hv[~ai.to_numpy()], weights=x['w'][~ai]), 1) if (~ai).any() else np.nan})
    val = pd.DataFrame(rows)
    hc = pd.to_numeric(m['certainty_human'], errors='coerce')
    ok = hc.notna()
    cert_val = {'n': int(ok.sum()),
                'exact_agreement_rule_vs_human': round(float((hc[ok] == m.loc[ok, 'certainty_rule']).mean()), 3),
                'weighted_kappa_rule_vs_human': round(float(cohen_kappa_score(hc[ok].astype(int), m.loc[ok, 'certainty_rule'], weights='quadratic')), 3),
                'hedged_agreement': round(float(((hc[ok] <= 4) == (m.loc[ok, 'certainty_rule'] <= 4)).mean()), 3),
                'human_hedged_pct_ai': round(100 * float((hc[ok & (m['manipulation_weak'] == 'ai_generated')] <= 4).mean()), 1),
                'human_hedged_pct_other': round(100 * float((hc[ok & (m['manipulation_weak'] != 'ai_generated')] <= 4).mean()), 1)}
    kappas = {}
    if os.path.exists(p2):
        h2 = pd.read_csv(p2, encoding='utf-8-sig')
        both = h1.merge(h2, on='row_id', suffixes=('_c1', '_c2'))
        for k in EV + ['certainty']:
            a = pd.to_numeric(both[f'{"ev_" + k if k != "certainty" else k}_c1'], errors='coerce')
            b2 = pd.to_numeric(both[f'{"ev_" + k if k != "certainty" else k}_c2'], errors='coerce')
            okk = a.notna() & b2.notna()
            if okk.sum() >= 10 and (a[okk].nunique() > 1 or b2[okk].nunique() > 1):
                kappas[k] = round(float(cohen_kappa_score(a[okk].astype(int), b2[okk].astype(int),
                                                           weights='quadratic' if k == 'certainty' else None)), 3)
        print('Inter-coder kappa:', kappas)
    val['kappa_coders'] = val['evidence'].map(kappas)
    val.to_csv(os.path.join(RES_DIR, 'ext27_verification_validation.csv'), index=False)
    print(val.to_string(index=False)); print('Certainty:', cert_val)
    s = json.load(open(summ_path, encoding='utf-8'))
    s['handcheck_C'] = clean({'validation': val.to_dict('records'), 'certainty': cert_val, 'kappas': kappas})
    json.dump(clean(s), open(summ_path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('E2 saved.')

# %% [markdown]
# ## E3. One file to send
# Everything new (tables, summaries, figures) goes into `results/send_to_sathvik.zip`. Download that one file
# (Drive → misinfo_project → results) and send it.

# %%
import zipfile, glob
zpath = os.path.join(RES_DIR, 'send_to_sathvik.zip')
files = [f for f in glob.glob(os.path.join(RES_DIR, 'ext*')) if not f.endswith('.zip')]
files += glob.glob(os.path.join(FIG_DIR, 'ext_*.png'))
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(files):
        z.write(f, arcname=os.path.join(os.path.basename(os.path.dirname(f)), os.path.basename(f)))
print(f'✅ All done in {(time.time() - T0) / 60:.0f} min. Send this one file to Sathvik: {zpath}  ({len(files)} files inside)')
