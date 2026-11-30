# Exported from notebooks/05_demo.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 05 · Demo: "Has this already been fact-checked?"
#
# Misinformation is often **recycled**: the same fake video or quote goes viral again months later. A tool that takes a
# forwarded message and finds **similar past fact-checks** helps fact-checkers and ordinary users. This is a real
# research task ("detecting previously fact-checked claims", CLEF CheckThat! lab).
#
# 1. **Evaluate** two retrieval methods automatically. Each article's *claim text* (how the rumour was worded) is
#    the query, and the system must find that article's *title* among all titles.
#    * **TF-IDF + cosine similarity**: matches shared words.
#    * **Multilingual sentence embeddings** (`paraphrase-multilingual-MiniLM-L12-v2`): match *meaning*, even with
#      different words or languages.
#
#    Metrics: **Recall@k** (is the right article in the top k?) and **MRR** (mean of 1/rank of the right article).
# 2. **Demo**: `search()` takes a message and returns the closest past fact-checks with links.

# %%
from google.colab import drive
drive.mount('/content/drive')
!pip -q install sentence-transformers

# %%
import os, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

PROJECT_DIR = os.environ.get('PROJECT_DIR', '/content/drive/MyDrive/misinfo_project')
PROC_DIR = os.path.join(PROJECT_DIR, 'data', 'processed')
RES_DIR = os.path.join(PROJECT_DIR, 'results')
os.makedirs(RES_DIR, exist_ok=True)
SEED = 42

df = pd.read_csv(os.path.join(PROC_DIR, 'factchecks.csv'), parse_dates=['date'])
df[['title', 'claim_text']] = df[['title', 'claim_text']].fillna('')
corpus = df.reset_index(drop=True)
print(len(corpus), 'fact-checks in the search index')

# %% [markdown]
# ## 1. Automatic evaluation
# Queries: up to 1,000 random articles whose claim text is a real claim, not just a copy of the title.

# %%
cand = corpus[(corpus['claim_text'].str.len() >= 30) &
              (corpus['claim_text'].str.lower() != corpus['title'].str.lower())]
queries = cand.sample(min(1000, len(cand)), random_state=SEED)
q_texts, q_targets = queries['claim_text'].tolist(), queries.index.to_numpy()

def evaluate(sim):
    """sim: (n_queries × n_corpus) similarity matrix. Returns Recall@1/5/10 and MRR."""
    target_scores = sim[np.arange(len(q_targets)), q_targets]
    ranks = (sim > target_scores[:, None]).sum(axis=1) + 1
    return {'recall@1': round(float((ranks <= 1).mean()), 4), 'recall@5': round(float((ranks <= 5).mean()), 4),
            'recall@10': round(float((ranks <= 10).mean()), 4), 'MRR': round(float((1 / ranks).mean()), 4)}

retrieval = {}
tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
T = tfidf.fit_transform(corpus['title'])
Q = tfidf.transform(q_texts)
retrieval['tfidf_char'] = evaluate((Q @ T.T).toarray())
print('TF-IDF:', retrieval['tfidf_char'])

# %%
EMB_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
encoder = None
try:
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(EMB_MODEL)
    E = encoder.encode(corpus['title'].tolist(), batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    QE = encoder.encode(q_texts, batch_size=64, normalize_embeddings=True)
    retrieval['multilingual_embeddings'] = evaluate(QE @ E.T)
    print('Embeddings:', retrieval['multilingual_embeddings'])
except ImportError:
    print('sentence-transformers not installed — skipping the embedding model (run the pip cell above).')

pd.DataFrame(retrieval).T.to_csv(os.path.join(RES_DIR, 'table4_retrieval.csv'))
json.dump({'n_queries': len(q_texts), **retrieval}, open(os.path.join(RES_DIR, 'retrieval_summary.json'), 'w'), indent=1)
pd.DataFrame(retrieval).T

# %% [markdown]
# ## 2. Search function (the demo)

# %%
def search(message, k=5):
    """Return the k past fact-checks most similar to `message`."""
    if encoder is not None:
        sims = E @ encoder.encode([message], normalize_embeddings=True)[0]
    else:
        sims = (tfidf.transform([message]) @ T.T).toarray()[0]
    top = np.argsort(-sims)[:k]
    out = corpus.loc[top, ['date', 'source', 'title', 'url']].copy()
    out.insert(0, 'similarity', np.round(sims[top], 3))
    out['date'] = out['date'].dt.date
    return out

search('Viral video shows Rahul Gandhi saying he will remove reservation')

# %% [markdown]
# ## 3. How often are debunked claims recycled?

# %%
# ===== How often are debunked claims recycled? =====
# Paste as a NEW cell at the END of 05_demo and run it (the notebook's earlier cells must have run: it uses E,
# the multilingual embeddings of all 25,198 titles). Takes about 1–3 minutes.
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

FIG_DIR = os.path.join(PROJECT_DIR, 'figures'); os.makedirs(FIG_DIR, exist_ok=True)
MIN_GAP_DAYS = 30                  # a match at least a month later counts as the claim resurfacing
THRESHOLDS = [0.80, 0.85, 0.90]    # cosine similarity of the two titles; 0.85 is the main setting
MAIN = 0.85
dates = corpus['date'].to_numpy()
src = corpus['source'].to_numpy()
lang = corpus['site_lang'].to_numpy() if 'site_lang' in corpus else np.array(['en'] * len(corpus))

# 1. For every fact-check, its 30 most similar other fact-checks (computed in chunks to save memory)
rows, cols, sims = [], [], []
for start in range(0, len(E), 1000):
    S = E[start:start + 1000] @ E.T
    for i in range(S.shape[0]):
        S[i, start + i] = -1                                   # ignore itself
    top = np.argpartition(-S, 30, axis=1)[:, :30]
    for i in range(S.shape[0]):
        keep = top[i][S[i, top[i]] >= min(THRESHOLDS)]
        rows += [start + i] * len(keep); cols += keep.tolist(); sims += S[i, keep].tolist()
pairs = pd.DataFrame({'a': rows, 'b': cols, 'sim': sims})
pairs = pairs[pairs['a'] < pairs['b']].drop_duplicates(['a', 'b'])   # each pair once
pairs['gap_days'] = np.abs((dates[pairs['b']] - dates[pairs['a']]).astype('timedelta64[D]').astype(int))
pairs['cross_site'] = src[pairs['a']] != src[pairs['b']]
pairs['cross_lang'] = lang[pairs['a']] != lang[pairs['b']]

# 2. Recycling rates at each threshold
def later_match(p):
    """For each fact-check, the gap (days) to the closest EARLIER fact-check of the same claim, >= MIN_GAP_DAYS."""
    p = p[p['gap_days'] >= MIN_GAP_DAYS]
    later = np.where(dates[p['a']] > dates[p['b']], p['a'], p['b'])
    return pd.Series(p['gap_days'].to_numpy(), index=later).groupby(level=0).min()

table = []
for t in THRESHOLDS:
    pt = pairs[pairs['sim'] >= t]
    g = later_match(pt)
    rec = pt[pt['gap_days'] >= MIN_GAP_DAYS]
    table.append({'threshold': t, 'similar_pairs': len(pt), 'resurfaced_factchecks': len(g),
                  'resurfaced_pct': round(100 * len(g) / len(corpus), 2),
                  'median_gap_months': round(g.median() / 30.4, 1) if len(g) else None,
                  'cross_site_pct': round(100 * rec['cross_site'].mean(), 1) if len(rec) else None,
                  'cross_language_pct': round(100 * rec['cross_lang'].mean(), 1) if len(rec) else None})
table = pd.DataFrame(table)
print('Recycling of debunked claims (a later fact-check of the same claim, at least 30 days apart):')
print(table.to_string(index=False))

# 3. Main setting: which manipulation types and topics resurface most
main = later_match(pairs[pairs['sim'] >= MAIN])
corpus['resurfaced'] = corpus.index.isin(main.index)
by_type = corpus.groupby('manipulation_weak')['resurfaced'].mean().mul(100).round(1).sort_values(ascending=False)
by_topic = corpus.groupby('topic_weak')['resurfaced'].mean().mul(100).round(1).sort_values(ascending=False)
print(f'\n% of fact-checks that re-debunk an earlier claim (threshold {MAIN}), by manipulation type:\n', by_type.to_string())
print('\n... by topic:\n', by_topic.to_string())

# 4. The most recycled claims (groups of linked fact-checks)
p = pairs[(pairs['sim'] >= MAIN) & (pairs['gap_days'] >= MIN_GAP_DAYS)]
G = coo_matrix((np.ones(len(p)), (p['a'], p['b'])), shape=(len(corpus), len(corpus)))
_, labels = connected_components(G, directed=False)
corpus['claim_group'] = labels
sizes = corpus.groupby('claim_group').size()
big = sizes[sizes > 1].sort_values(ascending=False).head(10)
print('\nMost-recycled claims:')
for gid, size in big.items():
    grp = corpus[corpus['claim_group'] == gid].sort_values('date')
    print(f'  {size:3d} fact-checks, {grp["date"].min():%Y}–{grp["date"].max():%Y}, {grp["source"].nunique()} site(s): {grp["title"].iloc[0][:100]}')

# 5. Figure: how long until a debunked claim comes back
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(main / 30.4, bins=np.arange(1, 121, 3), color='#1f77b4')
ax.set(title=f'Time until a debunked claim is debunked again (n = {len(main):,})',
       xlabel='months after the earlier fact-check', ylabel='fact-checks')
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'fig12_recycling_gap.png'), dpi=150); plt.show()

# 6. Save, plus 60 random pairs to check by hand (precision of the 0.85 threshold)
table.to_csv(os.path.join(RES_DIR, 'table5_recycling.csv'), index=False)
sample = pairs[pairs['sim'] >= MAIN].sample(min(60, (pairs['sim'] >= MAIN).sum()), random_state=SEED)
check = pd.DataFrame({'sim': sample['sim'].round(3).to_numpy(), 'gap_days': sample['gap_days'].to_numpy(),
                      'title_a': corpus['title'].to_numpy()[sample['a']], 'date_a': corpus['date'].dt.date.to_numpy()[sample['a']],
                      'title_b': corpus['title'].to_numpy()[sample['b']], 'date_b': corpus['date'].dt.date.to_numpy()[sample['b']],
                      'same_claim (yes/no)': ''})
check.to_csv(os.path.join(RES_DIR, 'recycling_pairs_to_check.csv'), index=False)
json.dump({'thresholds': table.to_dict(orient='records'), 'main_threshold': MAIN, 'min_gap_days': MIN_GAP_DAYS,
           'resurfaced_pct_by_manipulation': by_type.to_dict(), 'resurfaced_pct_by_topic': by_topic.to_dict()},
          open(os.path.join(RES_DIR, 'recycling_summary.json'), 'w'), indent=1)
print('\n✅ Saved results/table5_recycling.csv, recycling_summary.json, recycling_pairs_to_check.csv and figures/fig12_recycling_gap.png')
