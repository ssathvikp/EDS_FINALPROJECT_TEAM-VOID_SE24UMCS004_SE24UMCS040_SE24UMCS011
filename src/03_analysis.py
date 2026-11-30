# Exported from notebooks/03_analysis.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 03 · What gets faked in India, and is AI making it worse?
#
# Exploratory data analysis and statistical tests for **RQ1** and **RQ2**:
#
# * **RQ1** — Which topics, formats and platforms dominate debunked misinformation, and how has that changed over time?
# * **RQ2** — Has the share of **AI-generated** misinformation grown?
#
# All figures are saved to `figures/` (for the report) and key numbers to `results/analysis_summary.json`.
#
# ⚠️ Trends here use the **weak labels**. Notebook 02 measured how accurate those are against hand labels;
# mention that accuracy in the report when you present these trends.

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
import os, json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

PROJECT_DIR = os.environ.get('PROJECT_DIR', '/content/drive/MyDrive/misinfo_project')
PROC_DIR = os.path.join(PROJECT_DIR, 'data', 'processed')
FIG_DIR = os.path.join(PROJECT_DIR, 'figures')
RES_DIR = os.path.join(PROJECT_DIR, 'results')
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
MANIP_ORDER = ['ai_generated', 'edited', 'fabricated', 'out_of_context', 'satire', 'other']
MANIP_COLORS = dict(zip(MANIP_ORDER, ['#d62728', '#ff7f0e', '#9467bd', '#1f77b4', '#2ca02c', '#b0b0b0']))

df = pd.read_csv(os.path.join(PROC_DIR, 'factchecks.csv'), parse_dates=['date'])
summary = {}

def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.show()

print(len(df), 'fact-checks from', df['date'].min().date(), 'to', df['date'].max().date())

# %% [markdown]
# ## 1. Dataset overview (Table 1 in the report)

# %%
overview = (df.groupby(['source', 'site_lang'])
              .agg(articles=('doc_id', 'count'), first=('date', 'min'), last=('date', 'max'),
                   with_claim_box=('verdict', lambda s: s.notna().mean()))
              .reset_index())
overview['first'] = overview['first'].dt.date
overview['last'] = overview['last'].dt.date
overview['with_claim_box'] = (overview['with_claim_box'] * 100).round(1).astype(str) + '%'
overview.to_csv(os.path.join(RES_DIR, 'table1_dataset_overview.csv'), index=False)
summary['n_factchecks'] = int(len(df))
summary['date_range'] = [str(df['date'].min().date()), str(df['date'].max().date())]
overview

# %% [markdown]
# ## 2. Volume over time

# %%
monthly = df.groupby([df['date'].dt.to_period('M'), 'source']).size().unstack(fill_value=0)
monthly.index = monthly.index.to_timestamp()
fig, ax = plt.subplots(figsize=(11, 4))
monthly.plot(ax=ax, linewidth=1.6)
ax.set(title='Fact-checks published per month', xlabel='', ylabel='articles')
save(fig, 'fig1_volume_per_month.png')

# %% [markdown]
# ## 3. How is content faked? (manipulation types)

# %%
counts = df['manipulation_weak'].value_counts().reindex(MANIP_ORDER).fillna(0)
summary['manipulation_share_overall'] = (counts / counts.sum()).round(4).to_dict()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(counts.index[::-1], counts.values[::-1], color=[MANIP_COLORS[m] for m in counts.index[::-1]])
for i, v in enumerate(counts.values[::-1]):
    ax.text(v, i, f' {int(v)} ({v / counts.sum():.0%})', va='center', fontsize=9)
ax.set(title='Manipulation type of debunked claims (all years)', xlabel='articles')
save(fig, 'fig2_manipulation_types.png')

# %% [markdown]
# ### Share of each manipulation type per year

# %%
year_n = df['year'].value_counts()
FULL_YEARS = sorted(y for y, n in year_n.items() if n >= 50)   # years with too few articles (e.g. 2016) are left out of per-year plots
print('Articles per year:', year_n.sort_index().to_dict(), '| per-year plots use:', FULL_YEARS)
dfy = df[df['year'].isin(FULL_YEARS)]
by_year = pd.crosstab(dfy['year'], dfy['manipulation_weak'], normalize='index').reindex(columns=MANIP_ORDER).fillna(0)
fig, ax = plt.subplots(figsize=(10, 4.5))
by_year.mul(100).plot(kind='bar', stacked=True, ax=ax, color=[MANIP_COLORS[m] for m in MANIP_ORDER], width=0.8)
ax.set(title='Manipulation type by year (% of debunked claims)', xlabel='', ylabel='%')
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False)
plt.xticks(rotation=0)
save(fig, 'fig3_manipulation_by_year.png')
by_year.mul(100).round(1).to_csv(os.path.join(RES_DIR, 'manipulation_by_year_pct.csv'))
by_year.mul(100).round(1)

# %% [markdown]
# ## 4. RQ2 — Is AI-generated misinformation growing?
#
# We compute the **share** (not the count) of AI-generated items each month, so a change in how much the sites
# publish doesn't fool us. Then two tests:
#
# 1. **Mann–Kendall-style trend test** — Kendall's τ between time and the monthly share. τ > 0 with a small
#    p-value means a consistent upward trend (doesn't assume a straight line).
# 2. **Before vs after test** — compares the AI share up to 2022 (before ChatGPT and image generators became mainstream)
#    with 2024 onwards, using a **chi-square test** on a 2×2 table.

# %%
m = df.groupby(df['date'].dt.to_period('M'))
ai_monthly = pd.DataFrame({'n': m.size(), 'ai': m.apply(lambda g: (g['manipulation_weak'] == 'ai_generated').sum())})
ai_monthly = ai_monthly[ai_monthly['n'] >= 10]            # skip months with too few articles to be reliable
ai_monthly['share'] = ai_monthly['ai'] / ai_monthly['n']
ai_monthly.index = ai_monthly.index.to_timestamp()

t = np.arange(len(ai_monthly))
tau, p_tau = stats.kendalltau(t, ai_monthly['share'])
slope = stats.linregress(t, ai_monthly['share'])

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(ai_monthly.index, ai_monthly['share'] * 100, color='#d62728', alpha=0.35, label='monthly share')
ax.plot(ai_monthly.index, ai_monthly['share'].rolling(6, center=True, min_periods=3).mean() * 100,
        color='#d62728', linewidth=2.5, label='6-month rolling average')
ax.set(title=f'AI-generated content as % of debunked claims  (Kendall τ = {tau:.2f}, p = {p_tau:.1g})',
       xlabel='', ylabel='% of fact-checks')
ax.legend(frameon=False)
save(fig, 'fig4_ai_share_trend.png')

BEFORE = f"{int(df['year'].min())}–2022"
df['period'] = np.select([df['year'] <= 2022, df['year'] >= 2024], [BEFORE, '2024+'], default='2023')
table = pd.crosstab(df.loc[df['period'] != '2023', 'period'],
                    df.loc[df['period'] != '2023', 'manipulation_weak'] == 'ai_generated')
chi2, p_chi, _, _ = stats.chi2_contingency(table)
share_before = table.loc[BEFORE, True] / table.loc[BEFORE].sum() if BEFORE in table.index else np.nan
share_after = table.loc['2024+', True] / table.loc['2024+'].sum() if '2024+' in table.index else np.nan

summary['ai_trend'] = {
    'kendall_tau': round(float(tau), 3), 'kendall_p': float(p_tau),
    'slope_pct_points_per_year': round(float(slope.slope) * 12 * 100, 3),
    'before_period': BEFORE,
    'ai_share_up_to_2022_pct': round(float(share_before) * 100, 2),
    'ai_share_2024plus_pct': round(float(share_after) * 100, 2),
    'chi2': round(float(chi2), 2), 'chi2_p': float(p_chi),
}
print(json.dumps(summary['ai_trend'], indent=1))
print(f'\nAI-generated share went from {share_before:.1%} ({BEFORE}) to {share_after:.1%} (2024+)'
      f' — {share_after / share_before:.1f}× higher' if share_before > 0 else '')

# %% [markdown]
# ## 5. What is it about? (topics)

# %%
topic_counts = df['topic_weak'].value_counts()
summary['topic_share_overall'] = (topic_counts / topic_counts.sum()).round(4).to_dict()
topic_year = pd.crosstab(dfy['topic_weak'], dfy['year'], normalize='columns').mul(100)
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.heatmap(topic_year.loc[topic_counts.index], annot=True, fmt='.0f', cmap='Reds', cbar_kws={'label': '% of year'}, ax=ax)
ax.set(title='Topic of debunked claims by year (% of each year)', xlabel='', ylabel='')
save(fig, 'fig5_topics_by_year.png')

# %% [markdown]
# ## 6. Do topic and manipulation type depend on each other?
#
# **Chi-square test of independence** on the topic × manipulation table. If p is small, some topics are faked in
# typical ways (for example, politics with AI deepfakes; disasters with old videos). **Cramér's V** (0–1) says how strong
# the relationship is. The heatmap shows **standardized residuals**: red cells happen *more often than expected* if there
# were no relationship, blue cells less often.

# %%
ct = pd.crosstab(df['topic_weak'], df['manipulation_weak']).reindex(columns=MANIP_ORDER).fillna(0)
ct = ct.loc[:, ct.sum() > 0]
chi2_tm, p_tm, dof, expected = stats.chi2_contingency(ct)
n = ct.values.sum()
cramers_v = np.sqrt(chi2_tm / (n * (min(ct.shape) - 1)))
resid = (ct - expected) / np.sqrt(expected)
summary['topic_x_manipulation'] = {'chi2': round(float(chi2_tm), 1), 'dof': int(dof), 'p': float(p_tm),
                                   'cramers_v': round(float(cramers_v), 3)}
fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(resid, annot=True, fmt='.1f', cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'standardized residual'})
ax.set(title=f'Topic × manipulation (χ² = {chi2_tm:.0f}, p = {p_tm:.1g}, Cramér\'s V = {cramers_v:.2f})',
       xlabel='', ylabel='')
save(fig, 'fig6_topic_x_manipulation.png')

# %% [markdown]
# ## 7. Elections: does political misinformation rise during campaigns?
#
# The 2024 Lok Sabha election ran from the schedule announcement (16 March 2024) to results day (4 June 2024).
# We compare the share of **political** claims inside this window with the rest of 2023–2025.

# %%
win = (df['date'] >= '2024-03-16') & (df['date'] <= '2024-06-04')
around = (df['date'] >= '2023-01-01') & (df['date'] < '2026-01-01')
sub = df[around]
tab = pd.crosstab(win[around], sub['topic_weak'] == 'politics')
if tab.shape == (2, 2):
    chi2_e, p_e, _, _ = stats.chi2_contingency(tab)
    in_share = tab.loc[True, True] / tab.loc[True].sum()
    out_share = tab.loc[False, True] / tab.loc[False].sum()
    ai_in = (sub[win[around]]['manipulation_weak'] == 'ai_generated').mean()
    ai_out = (sub[~win[around]]['manipulation_weak'] == 'ai_generated').mean()
    summary['election_2024'] = {'politics_share_in_window_pct': round(in_share * 100, 1),
                                'politics_share_outside_pct': round(out_share * 100, 1),
                                'chi2': round(float(chi2_e), 2), 'p': float(p_e),
                                'ai_share_in_window_pct': round(ai_in * 100, 1),
                                'ai_share_outside_pct': round(ai_out * 100, 1)}
    print(json.dumps(summary['election_2024'], indent=1))
else:
    print('Not enough data around the 2024 election window for this test.')

# %% [markdown]
# ## 8. Formats and platforms

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
media = df['media_type'].value_counts()
axes[0].bar(media.index, media.values, color='#1f77b4')
axes[0].set(title='Format of the debunked content', ylabel='articles')
plat_cols = [c for c in df.columns if c.startswith('on_')]
plat = df[plat_cols].mean().sort_values(ascending=True) * 100
axes[1].barh([c[3:] for c in plat.index], plat.values, color='#9467bd')
axes[1].set(title='Platforms mentioned in the fact-check', xlabel='% of articles')
save(fig, 'fig7_media_and_platforms.png')
summary['media_share'] = (media / media.sum()).round(4).to_dict()
summary['platform_mention_pct'] = plat.round(1).to_dict()

# Which formats do AI fakes use? (deepfakes are mostly video and audio)
pd.crosstab(df['manipulation_weak'], df['media_type'], normalize='index').mul(100).round(1)

# %% [markdown]
# ## 9. Most common tags

# %%
tags = df['tags'].dropna().str.split(';').explode().str.strip().str.lower()
tags = tags[tags.str.len() > 1]
# leave out the sites' own housekeeping tags, which say nothing about the content
HOUSEKEEPING = {'featured', 'fact check', 'fact-check', 'factcheck', 'short check', 'fact crescendo', 'fake news',
                'viral', 'weekly wrap', 'newschecker', 'factly', 'alt news', 'india', 'news', 'trending', 'misinformation'}
tags = tags[~tags.isin(HOUSEKEEPING)]
top_tags = tags.value_counts().head(25)
summary['top_tags'] = top_tags.to_dict()
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(top_tags.index[::-1], top_tags.values[::-1], color='#e84393')
ax.set(title='25 most common tags', xlabel='articles')
save(fig, 'fig8_top_tags.png')

# %%
json.dump(summary, open(os.path.join(RES_DIR, 'analysis_summary.json'), 'w'), indent=1, default=str)
print('Saved figures to', FIG_DIR, 'and numbers to results/analysis_summary.json')

# %% [markdown]
# ## Robustness check: does the AI rise hold for each fact-checker?
# The source mix changes over time (some sites start in 2019), so we repeat the before/after comparison per source,
# again for 2019+ only, and correct the 2024+ AI share for the keyword rule's precision on the gold set.

# %%
import os, json
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

df['period'] = pd.cut(df['year'], bins=[0, 2022, 2023, 9999], labels=['up_to_2022', '2023', '2024+'])
df['is_ai'] = df['manipulation_weak'].eq('ai_generated')

rows = []
for src, g in df.groupby('source'):
    before, after = g[g['period'] == 'up_to_2022'], g[g['period'] == '2024+']
    if len(before) == 0 or len(after) == 0:
        continue
    table = [[before['is_ai'].sum(), (~before['is_ai']).sum()],
             [after['is_ai'].sum(), (~after['is_ai']).sum()]]
    p = fisher_exact(table)[1]
    rows.append({'source': src,
                 'n_up_to_2022': len(before), 'ai_pct_up_to_2022': round(100 * before['is_ai'].mean(), 2),
                 'n_2024plus': len(after), 'ai_pct_2024plus': round(100 * after['is_ai'].mean(), 2),
                 'fisher_p': float(f'{p:.2e}')})
by_source = pd.DataFrame(rows)
print('AI-generated share by source, before vs after:\n', by_source.to_string(index=False))

# Same comparison but only for 2019+ (when all four sources were publishing), so the source mix is comparable
recent = df[df['year'] >= 2019]
mix = pd.crosstab(recent['period'], recent['source'], normalize='index').round(3) * 100
print('\nSource mix (% of articles) per period, 2019+ only:\n', mix.to_string())
b = recent[recent['period'] == 'up_to_2022']['is_ai']; a = recent[recent['period'] == '2024+']['is_ai']
print(f"\n2019+ only: AI share {100*b.mean():.2f}% (2019–2022) -> {100*a.mean():.2f}% (2024+)")

# Correct the 2024+ AI share for the keyword rule's precision on the gold set (0.73: about 1 in 4 flags is wrong)
gold_path = os.path.join(PROJECT_DIR, 'data', 'processed', 'gold_labels.csv')
adj = None
if os.path.exists(gold_path):
    gold = pd.read_csv(gold_path).merge(df[['doc_id', 'manipulation_weak']], on='doc_id')
    flagged = gold[gold['manipulation_weak'] == 'ai_generated']
    precision = (flagged['gold_manipulation'] == 'ai_generated').mean()
    adj = round(100 * a.mean() * precision, 2)
    print(f'Rule precision for ai_generated on the gold set: {precision:.2f} -> '
          f'precision-adjusted AI share for 2024+: about {adj}%')

summary['ai_by_source'] = by_source.to_dict(orient='records')
summary['ai_share_2019_2022_pct_2019plus'] = round(100 * b.mean(), 2)
summary['ai_share_2024plus_pct_2019plus'] = round(100 * a.mean(), 2)
summary['ai_share_2024plus_precision_adjusted_pct'] = adj
by_source.to_csv(os.path.join(RES_DIR, 'table_ai_by_source.csv'), index=False)
json.dump(summary, open(os.path.join(RES_DIR, 'analysis_summary.json'), 'w'), indent=1, default=str)
print('\nSaved results/table_ai_by_source.csv and updated analysis_summary.json')

# %% [markdown]
# ## Did the AI share change sharply after ChatGPT? (segmented regression + confidence intervals)

# %%
# ===== Did AI fakes change sharply after ChatGPT's public launch (30 Nov 2022)? =====
# Paste as a NEW cell at the END of 03_analysis and run it (the notebook's earlier cells must have run).
from scipy.special import expit
from scipy.stats import norm

def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

def binomial_glm(X, k, n, iters=100):
    """Logistic regression on counts (k successes out of n) by IRLS, with robust (HC1) standard errors."""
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
    with np.errstate(divide='ignore', invalid='ignore'):
        dev = 2 * np.nansum(np.where(k > 0, k * np.log(k / (n * mu)), 0)
                            + np.where(n - k > 0, (n - k) * np.log((n - k) / (n * (1 - mu))), 0))
    return b, se, 2 * norm.sf(np.abs(b / se)), dev, mu

if 'dfy' not in globals():                                  # years with enough articles (leaves out 2016)
    dfy = df[df['year'].isin([y for y, c in df['year'].value_counts().items() if c >= 50])]

# --- 1. Yearly AI share with 95% confidence intervals ---
yr = dfy.groupby('year').agg(n=('manipulation_weak', 'size'),
                             ai=('manipulation_weak', lambda s: int((s == 'ai_generated').sum())))
lo, hi = wilson(yr['ai'], yr['n'])
yr['share_pct'], yr['ci_low_pct'], yr['ci_high_pct'] = 100 * yr['ai'] / yr['n'], 100 * lo, 100 * hi
print('AI-generated share per year, 95% CI:\n', yr.round(2).to_string(), '\n')
for name, mask in [('up to 2022', df['year'] <= 2022), ('2024+', df['year'] >= 2024)]:
    k, n = int((df.loc[mask, 'manipulation_weak'] == 'ai_generated').sum()), int(mask.sum())
    l, h = wilson(k, n)
    print(f'{name}: {100*k/n:.2f}% (95% CI {100*l:.2f}–{100*h:.2f}%, n = {n:,})')

# --- 2. Segmented (interrupted time series) regression on monthly counts ---
# log-odds(AI) = b0 + b1*time + b2*after + b3*time_since_launch   (time in years)
LAUNCH = pd.Timestamp('2022-12-01')
its = ai_monthly.copy()
its.index = pd.to_datetime(its.index.astype(str))
its = its[its.index >= '2017-01-01']
its['t'] = np.arange(len(its)) / 12.0

def design(frame, brk):
    after = (frame.index >= brk).astype(float)
    t_after = np.where(after == 1, frame['t'] - frame['t'][after == 1].min(), 0.0)
    return np.column_stack([np.ones(len(frame)), frame['t'], after, t_after]), after

X, after = design(its, LAUNCH)
k, n = its['ai'].to_numpy(float), its['n'].to_numpy(float)
b, se, p, deviance, mu = binomial_glm(X, k, n)
print('\nSegmented regression (logistic on monthly counts, robust SE), break at Dec 2022:')
for i, label in [(1, 'trend before launch (per year)'), (2, 'jump at launch'), (3, 'change in trend after launch (per year)')]:
    print(f'  {label:42s} odds ratio {np.exp(b[i]):9.2f}  (95% CI {np.exp(b[i]-1.96*se[i]):.2f}–{np.exp(b[i]+1.96*se[i]):.2f}), p = {p[i]:.1e}')
print('  Read: odds ratios above 1 = AI share rising; the "change in trend" term is the key test.')

# --- 3. Where does the data itself put the break? (every month 2021–2025, keep the best fit) ---
dev = {}
for c in pd.date_range('2021-01-01', '2025-06-01', freq='MS'):
    Xc, ac = design(its, c)
    if ac.sum() >= 6 and (1 - ac).sum() >= 6:
        dev[c] = binomial_glm(Xc, k, n)[3]
best = min(dev, key=dev.get)
print(f'\nBest-fitting break point in the data: {best:%b %Y} (ChatGPT public launch: 30 Nov 2022)')

# --- 4. Figure: monthly share, fitted segments, and the pre-launch trend continued ---
cf = X.copy(); cf[:, 2:] = 0
counterfactual = expit(cf @ b)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(its.index, 100 * its['share'], color='#d62728', alpha=0.3, lw=1, label='monthly share')
ax.plot(its.index, 100 * mu, color='#d62728', lw=2.5, label='segmented fit')
ax.plot(its.index[after == 1], 100 * counterfactual[after == 1], color='grey', lw=2, ls='--', label='pre-launch trend continued')
ax.axvline(LAUNCH, color='black', lw=1, ls=':')
ax.annotate('ChatGPT launch', xy=(LAUNCH, 0.95), xycoords=('data', 'axes fraction'), fontsize=9, ha='right')
ax.set(title='AI-generated share of fact-checks before and after ChatGPT', ylabel='% of fact-checks', xlabel='')
ax.legend(frameon=False, loc='upper left')
save(fig, 'fig11_chatgpt_break.png')

summary['chatgpt_break'] = {
    'break_month_tested': '2022-12', 'best_fit_break_month': f'{best:%Y-%m}',
    'odds_ratio_trend_before_per_year': round(float(np.exp(b[1])), 3), 'p_trend_before': float(p[1]),
    'odds_ratio_jump': round(float(np.exp(b[2])), 3), 'p_jump': float(p[2]),
    'odds_ratio_trend_change_per_year': round(float(np.exp(b[3])), 3), 'p_trend_change': float(p[3])}
yr.round(3).to_csv(os.path.join(RES_DIR, 'ai_share_by_year_ci.csv'))
json.dump(summary, open(os.path.join(RES_DIR, 'analysis_summary.json'), 'w'), indent=1, default=str)
print('\n✅ Saved figures/fig11_chatgpt_break.png, results/ai_share_by_year_ci.csv, updated analysis_summary.json')
