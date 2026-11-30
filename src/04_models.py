# Exported from notebooks/04_models.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 04 · Can a model help fact-checkers triage claims? (RQ3)
#
# **Task:** given only the **claim as it circulates** (before anyone has fact-checked it), predict
# 1. its **manipulation type** (`ai_generated`, `edited`, `fabricated`, `out_of_context`, `satire`, `other`), and
# 2. its **topic** (`politics`, `communal`, `health`, …).
#
# This could help fact-checkers route incoming claims, e.g. send likely deepfakes to the team with
# AI-detection tools.
#
# **Setup**
# * **Train** on the weak (keyword) labels of all non-gold articles.
# * **Test** on the hand-labelled **gold** set (notebook 02). Testing on human labels is what makes the numbers trustworthy.
# * Main metric: **macro-F1** (the average F1 over classes, so rare classes count as much as common ones).
#   Accuracy alone would reward always guessing the most common class.
#
# **Models** (simple → complex, as the course recommends)
# 1. Majority class: always predict the most common label.
# 2. Keyword rules: notebook 02's rules applied to the claim text.
# 3. TF-IDF + Logistic Regression.
# 4. TF-IDF (words + character n-grams) + linear SVM. Character n-grams help with Hinglish spellings and Hindi.
# 5. **MuRIL** (a BERT model trained by Google on 17 Indian languages) fine-tuned on our data. Needs a GPU:
#    *Runtime → Change runtime type → T4 GPU*.
#
# **Ablations:** input field (claim vs title vs claim+article), feature type, training-set size, adding Hindi data.

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
import os, re, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore', category=UserWarning)

PROJECT_DIR = os.environ.get('PROJECT_DIR', '/content/drive/MyDrive/misinfo_project')
PROC_DIR = os.path.join(PROJECT_DIR, 'data', 'processed')
FIG_DIR = os.path.join(PROJECT_DIR, 'figures')
RES_DIR = os.path.join(PROJECT_DIR, 'results')
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)
SEED = 42
RUN_TRANSFORMER = True          # set False to skip MuRIL (e.g. no GPU available)
sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})

df = pd.read_csv(os.path.join(PROC_DIR, 'factchecks.csv'), parse_dates=['date'])
for c in ('title', 'claim_text', 'body', 'tags'):
    df[c] = df[c].fillna('')
df['claim_body'] = df['claim_text'] + ' ' + df['body'].str[:1500]
rules = json.load(open(os.path.join(PROC_DIR, 'labeling_rules.json'), encoding='utf-8'))
TASKS = {'manipulation': 'manipulation_weak', 'topic': 'topic_weak'}

# %% [markdown]
# ## 1. Train / validation / test split

# %%
gold_path = os.path.join(PROC_DIR, 'gold_labels.csv')
if os.path.exists(gold_path):
    gold = pd.read_csv(gold_path)
    test = df.merge(gold, on='doc_id')
    TEST_IS_GOLD = True
    print(f'Gold test set: {len(test)} hand-labelled items')
else:
    # Fallback before annotation is finished: test on a random 15% with weak labels (preliminary results only!)
    test = df.sample(frac=0.15, random_state=SEED).copy()
    test['gold_manipulation'] = test['manipulation_weak']
    test['gold_topic'] = test['topic_weak']
    TEST_IS_GOLD = False
    print('⚠️  No gold_labels.csv yet — using weak labels as a PRELIMINARY test set. Re-run after annotation.')

pool = df[~df['doc_id'].isin(test['doc_id'])]
pool = pool[pool['claim_text'].str.len() >= 20]           # need a usable claim text
strat = pool['manipulation_weak'] if pool['manipulation_weak'].value_counts().min() >= 2 else None
train, val = train_test_split(pool, test_size=0.1, random_state=SEED, stratify=strat)
test = test[test['claim_text'].str.len() >= 20]
print(f'train {len(train)}  |  validation {len(val)}  |  test {len(test)}')
GOLD_COL = {'manipulation': 'gold_manipulation', 'topic': 'gold_topic'}

# %% [markdown]
# ## 2. Models

# %%
def tfidf_word():
    # token_pattern keeps Devanagari vowel signs inside words (the default pattern splits Hindi words apart)
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True,
                           token_pattern=r'(?u)[\w\u0900-\u097F]{2,}')

def tfidf_char():
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=80000, sublinear_tf=True)

def make_model(name, C=None):
    if name == 'majority':
        return DummyClassifier(strategy='most_frequent')
    if name == 'tfidf_lr':
        return make_pipeline(tfidf_word(), LogisticRegression(C=C or 4.0, max_iter=3000, class_weight='balanced'))
    if name == 'tfidf_char_lr':
        return make_pipeline(tfidf_char(), LogisticRegression(C=C or 4.0, max_iter=3000, class_weight='balanced'))
    if name == 'tfidf_wordchar_svm':
        return make_pipeline(make_union(tfidf_word(), tfidf_char()), LinearSVC(C=C or 0.5, class_weight='balanced'))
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

def scores(y_true, y_pred):
    return {'accuracy': round(accuracy_score(y_true, y_pred), 4),
            'macro_f1': round(f1_score(y_true, y_pred, average='macro', zero_division=0), 4),
            'weighted_f1': round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4)}

def tune_C(name, X_tr, y_tr, X_val, y_val, grid):
    """Pick the regularization strength C with the best validation macro-F1."""
    best = max(grid, key=lambda C: f1_score(y_val, make_model(name, C).fit(X_tr, y_tr).predict(X_val),
                                             average='macro', zero_division=0))
    return best

# %% [markdown]
# ## 2b. Sanity check: can the model fit a tiny dataset?
#
# Lecture advice: before using the full data, confirm the model reaches (almost) perfect
# accuracy on a small, learnable sample. If it cannot, something is wrong with the
# labels, features or code.

# %%
tiny = train.groupby(TASKS['topic']).head(10)   # 10 claims per topic
tiny_model = make_model('tfidf_lr', C=100).fit(tiny['claim_text'], tiny[TASKS['topic']])
tiny_acc = accuracy_score(tiny[TASKS['topic']], tiny_model.predict(tiny['claim_text']))
print(f'Tiny dataset: {len(tiny)} claims, training accuracy = {tiny_acc:.2f}')
print('✅ The pipeline can fit a small dataset.' if tiny_acc >= 0.95 else
      '❌ Cannot fit even a tiny dataset: check the claim_text and label columns.')

# %% [markdown]
# ## 3. Main results (claim text as input)
#
# For each learned model we also record training and validation macro-F1
# (`results/train_vs_val.csv`) to check for underfitting or overfitting.
# The gold test set is used only once, after C has been chosen on validation.

# %%
results, predictions, fitted, fit_check = [], {}, {}, []
for task, weak_col in TASKS.items():
    X_tr, y_tr = train['claim_text'], train[weak_col]
    X_val, y_val = val['claim_text'], val[weak_col]
    X_te, y_te = test['claim_text'], test[GOLD_COL[task]]

    preds = {'majority': make_model('majority').fit(X_tr, y_tr).predict(X_te),
             'keyword_rules': keyword_predict(X_te, task)}
    for name, grid in (('tfidf_lr', [0.5, 2, 8]), ('tfidf_wordchar_svm', [0.1, 0.5, 2])):
        C = tune_C(name, X_tr, y_tr, X_val, y_val, grid)
        model = make_model(name, C).fit(X_tr, y_tr)
        fitted[(task, name)] = model
        preds[name] = model.predict(X_te)
        tr_f1 = f1_score(y_tr, model.predict(X_tr), average='macro', zero_division=0)
        va_f1 = f1_score(y_val, model.predict(X_val), average='macro', zero_division=0)
        fit_check.append({'task': task, 'model': name, 'C': C, 'train_macro_f1': round(tr_f1, 4),
                          'val_macro_f1': round(va_f1, 4), 'gap': round(tr_f1 - va_f1, 4)})
        print(f'{task:12s} {name:20s} best C = {C}   train F1 {tr_f1:.3f} | val F1 {va_f1:.3f}')
    for name, p in preds.items():
        results.append({'task': task, 'model': name, 'input': 'claim_text', **scores(y_te, p)})
        predictions[(task, name)] = p

pd.DataFrame(fit_check).to_csv(os.path.join(RES_DIR, 'train_vs_val.csv'), index=False)
print('A large train-validation gap means overfitting; low scores on both mean underfitting.')
res = pd.DataFrame(results)
res.to_csv(os.path.join(RES_DIR, 'table2_main_results.csv'), index=False)
res.pivot(index='model', columns='task', values='macro_f1')

# %% [markdown]
# ## 4. MuRIL (fine-tuned transformer)
#
# We fine-tune `google/muril-base-cased` for 3 epochs, keeping the epoch with the best validation macro-F1.
# The loss is weighted by class frequency, as with `class_weight='balanced'` above. Takes about 5–15 minutes per task
# on a Colab T4 GPU.

# %%
def finetune_transformer(task, model_name='google/muril-base-cased', epochs=3, lr=3e-5, batch_size=16, max_len=128):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    weak_col = TASKS[task]
    labels = sorted(train[weak_col].unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels)).to(device)

    def batches(texts, ys=None, shuffle=False):
        idx = np.arange(len(texts))
        if shuffle:
            np.random.default_rng(SEED).shuffle(idx)
        for i in range(0, len(idx), batch_size):
            j = idx[i:i + batch_size]
            enc = tok([texts[k] for k in j], truncation=True, padding=True, max_length=max_len, return_tensors='pt')
            enc = {k: v.to(device) for k, v in enc.items()}
            yield enc, (torch.tensor([ys[k] for k in j], device=device) if ys is not None else None)

    tr_texts, tr_y = train['claim_text'].tolist(), [lab2id[l] for l in train[weak_col]]
    counts = np.bincount(tr_y, minlength=len(labels))
    weights = torch.tensor(len(tr_y) / (len(labels) * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr_texts) / batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    def predict(texts):
        model.eval(); out = []
        with torch.no_grad():
            for enc, _ in batches(texts):
                out.extend(model(**enc).logits.argmax(-1).tolist())
        return np.array([labels[i] for i in out])

    best_f1, best_state = -1, None
    for ep in range(epochs):
        model.train(); t0 = time.time(); total = 0
        for enc, y in batches(tr_texts, tr_y, shuffle=True):
            loss = loss_fn(model(**enc).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
        val_f1 = f1_score(val[weak_col], predict(val['claim_text'].tolist()), average='macro', zero_division=0)
        print(f'  epoch {ep + 1}: train loss {total:.1f}, validation macro-F1 {val_f1:.3f} ({time.time() - t0:.0f}s)')
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return predict(test['claim_text'].tolist())

if RUN_TRANSFORMER:
    try:
        import torch
        if not torch.cuda.is_available():
            print('⚠️  No GPU found: MuRIL will be very slow. Switch to a T4 GPU runtime, or set RUN_TRANSFORMER = False.')
        for task in TASKS:
            print(f'Fine-tuning MuRIL for {task} …')
            p = finetune_transformer(task)
            predictions[(task, 'muril')] = p
            results.append({'task': task, 'model': 'muril', 'input': 'claim_text', **scores(test[GOLD_COL[task]], p)})
        res = pd.DataFrame(results)
        res.to_csv(os.path.join(RES_DIR, 'table2_main_results.csv'), index=False)
    except ImportError:
        print('PyTorch/transformers not installed — skipping MuRIL.')

MODEL_ORDER = ['majority', 'keyword_rules', 'tfidf_lr', 'tfidf_wordchar_svm', 'muril']
table2 = res.pivot_table(index='model', columns='task', values=['accuracy', 'macro_f1'])
table2 = table2.reindex([m for m in MODEL_ORDER if m in table2.index])
table2

# %% [markdown]
# ## 5. Ablations (with the fast TF-IDF + Logistic Regression model)
#
# **A. Input field.** Titles and article bodies contain the fact-checker's verdict ("…is a deepfake"), so a model
# reading them gets the answer for free. That's useless for triage, where only the claim exists. Comparing the inputs
# shows how much of the "easy" accuracy is **leakage**.

# %%
abl = []
for task, weak_col in TASKS.items():
    for field in ('claim_text', 'title', 'claim_body'):
        m = make_model('tfidf_lr').fit(train[field], train[weak_col])
        abl.append({'ablation': 'input field', 'setting': field, 'task': task,
                    **scores(test[GOLD_COL[task]], m.predict(test[field]))})

# B. Features: words vs characters vs both
for task, weak_col in TASKS.items():
    for name in ('tfidf_lr', 'tfidf_char_lr', 'tfidf_wordchar_svm'):
        m = make_model(name).fit(train['claim_text'], train[weak_col])
        abl.append({'ablation': 'features', 'setting': name, 'task': task,
                    **scores(test[GOLD_COL[task]], m.predict(test['claim_text']))})

# C. Training-set size (learning curve)
for task, weak_col in TASKS.items():
    for frac in (0.1, 0.25, 0.5, 1.0):
        sub = train.sample(frac=frac, random_state=SEED) if frac < 1 else train
        m = make_model('tfidf_lr').fit(sub['claim_text'], sub[weak_col])
        abl.append({'ablation': 'train size', 'setting': f'{int(frac * 100)}% ({len(sub)})', 'task': task,
                    **scores(test[GOLD_COL[task]], m.predict(test['claim_text']))})

# D. Does adding Hindi-site data help on the (English) test set?
for task, weak_col in TASKS.items():
    for setting, sub in (('English sites only', train[train['site_lang'] == 'en']), ('English + Hindi sites', train)):
        if sub[weak_col].nunique() > 1:
            m = make_model('tfidf_wordchar_svm').fit(sub['claim_text'], sub[weak_col])
            abl.append({'ablation': 'languages', 'setting': setting, 'task': task,
                        **scores(test[GOLD_COL[task]], m.predict(test['claim_text']))})

abl = pd.DataFrame(abl)
abl.to_csv(os.path.join(RES_DIR, 'table3_ablations.csv'), index=False)
abl.pivot_table(index=['ablation', 'setting'], columns='task', values='macro_f1', sort=False)

# %%
lc = abl[abl['ablation'] == 'train size'].copy()
lc['n'] = lc['setting'].str.extract(r'\((\d+)\)').astype(int)
fig, ax = plt.subplots(figsize=(6, 3.8))
for task, g in lc.groupby('task'):
    ax.plot(g['n'], g['macro_f1'], marker='o', label=task)
ax.set(xscale='log', xlabel='training examples (log scale)', ylabel='macro-F1 on test set',
       title='Learning curve (TF-IDF + Logistic Regression)')
ax.legend(frameon=False)
fig.savefig(os.path.join(FIG_DIR, 'fig9_learning_curve.png')); plt.show()

# %% [markdown]
# ## 6. Error analysis
#
# * **Per-class report**: which classes are easy and which are hard?
# * **Confusion matrix**: which classes get mixed up?
# * **Top words per class**: what has the linear model learned? This also shows whether it relies on sensible cues.
# * A CSV of **misclassified examples** to read through and describe in the report.

# %%
best = res.sort_values('macro_f1', ascending=False).drop_duplicates('task').set_index('task')['model'].to_dict()
print('Best model per task:', best)
for task in TASKS:
    y_true, y_pred = test[GOLD_COL[task]], predictions[(task, best[task])]
    print(f'\n=== {task} — {best[task]} ===')
    print(classification_report(y_true, y_pred, zero_division=0))
    labs = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labs)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labs, yticklabels=labs, ax=ax)
    ax.set(xlabel='predicted', ylabel='true (gold)', title=f'Confusion matrix — {task} ({best[task]})')
    plt.xticks(rotation=40, ha='right')
    fig.savefig(os.path.join(FIG_DIR, f'fig10_confusion_{task}.png')); plt.show()

    errors = test.assign(true=y_true.values, pred=y_pred)
    errors = errors[errors['true'] != errors['pred']][['doc_id', 'url', 'claim_text', 'true', 'pred']]
    errors.to_csv(os.path.join(RES_DIR, f'errors_{task}.csv'), index=False)
    print(f'{len(errors)} errors saved to results/errors_{task}.csv')

# %%
top_words = {}
for task in TASKS:
    pipe = fitted[(task, 'tfidf_lr')]
    vec, clf = pipe.steps[0][1], pipe.steps[-1][1]
    vocab = np.array(vec.get_feature_names_out())
    top_words[task] = {cls: vocab[np.argsort(clf.coef_[i])[-12:][::-1]].tolist() for i, cls in enumerate(clf.classes_)}
    print(f'\n=== {task}: most indicative words per class ===')
    for cls, words in top_words[task].items():
        print(f'{cls:22s} {", ".join(words)}')
json.dump(top_words, open(os.path.join(RES_DIR, 'top_words_per_class.json'), 'w'), ensure_ascii=False, indent=1)

# %%
json.dump({'test_is_gold': TEST_IS_GOLD, 'n_train': len(train), 'n_val': len(val), 'n_test': len(test),
           'best_model': best,
           'main_results': res.to_dict('records')},
          open(os.path.join(RES_DIR, 'model_summary.json'), 'w'), indent=1)
print('Saved results/ table2_main_results.csv, table3_ablations.csv, model_summary.json')
