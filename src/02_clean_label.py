# Exported from notebooks/02_clean_label.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 02 · Cleaning, automatic ("weak") labels, and the annotation set
#
# This notebook:
# 1. **Merges** the raw files from all sources into one clean table (`data/processed/factchecks.csv`).
# 2. Extracts useful fields: the **claim text** (what was circulating), language, platforms mentioned, media type.
# 3. Gives every article two **weak labels** using keyword rules:
#    - **`manipulation`** — *how* the content was faked: `ai_generated`, `edited`, `fabricated`, `out_of_context`, `satire`, `other`
#    - **`topic`** — *what* it is about: `politics`, `communal`, `health`, `international`, `disaster_accident`, `scam_finance`, `entertainment_sports`, `other`
# 4. Exports a random **annotation sample** for the team to label by hand (our *gold standard* test set), plus guidelines.
# 5. After annotation: measures **inter-annotator agreement** (Cohen's kappa) and **how accurate the keyword rules are**.
#
# **Why weak labels?** Hand-labelling 8,000 articles is impossible in a week. Rules give *approximate* labels for
# everything (good for trends and training); a few hundred hand labels tell us how good those rules are and give a
# trustworthy test set. This is called *weak supervision*.

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
import os, re, json, warnings
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')

PROJECT_DIR = os.environ.get('PROJECT_DIR', '/content/drive/MyDrive/misinfo_project')
RAW_DIR = os.path.join(PROJECT_DIR, 'data', 'raw')
PROC_DIR = os.path.join(PROJECT_DIR, 'data', 'processed')
ANN_DIR = os.path.join(PROJECT_DIR, 'annotation')
for d in (PROC_DIR, ANN_DIR):
    os.makedirs(d, exist_ok=True)
START_DATE = '2016-01-01'
MIN_RECORDS = 10000          # project requirement
RANDOM_SEED = 42

def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

# %% [markdown]
# ## 1. Load and merge all sources

# %%
raw_records = []
for fname in sorted(os.listdir(RAW_DIR)):
    if fname.endswith('.jsonl'):
        recs = read_jsonl(os.path.join(RAW_DIR, fname))
        print(f'{fname:20s} {len(recs):6d} records')
        raw_records.extend(recs)
print('Total raw records:', len(raw_records))

# %% [markdown]
# ## 2. Clean and build a common format
#
# * WordPress posts come as HTML → convert to plain text.
# * **Claim text** = the claim as it circulated, *before* the fact-checker's verdict:
#   - BOOM: the *Claim* box.
#   - Alt News: the first paragraph, which usually describes the viral post. We cut it at phrases like
#     "Alt News found" so the verdict doesn't leak into it.
# * We keep `title` and `body` separately: they contain the verdict ("…is a deepfake"), so models
#   trained on them would be "cheating" for the triage task. (We test exactly this in notebook 04.)

# %%
VERDICT_CUT = re.compile(r'\b((alt news|fact crescendo|factly|newschecker|dfrac) (found|has|could|noticed|performed|did|ran|traced|team)|boom (found|fact.?checked)|'
                         r'we found|on fact.?checking|fact.?check|however,? (the|this)|in reality|in fact)\b', re.I)

def html_paragraphs(html):
    soup = BeautifulSoup(html or '', 'lxml')
    return [p.get_text(' ', strip=True) for p in soup.find_all('p') if len(p.get_text(strip=True)) > 30]

def wp_claim(paragraphs):
    if not paragraphs:
        return ''
    first = paragraphs[0]
    m = VERDICT_CUT.search(first)
    return first[:m.start()].strip() if m and m.start() > 40 else first

SOURCE_NAMES = {'altnews': 'alt_news', 'boom': 'boom', 'factcrescendo': 'fact_crescendo', 'factly': 'factly',
                'newschecker': 'newschecker', 'dfrac': 'dfrac'}

def as_list(x):
    return x if isinstance(x, list) else []

rows = []
for r in raw_records:
    if r['source'] == 'boom':
        body = r.get('body') or ''
        claim = r.get('claim') or ''
        if not claim:                                   # fallback if the claim box was missing
            claim = wp_claim(body.split('\n'))
    else:
        paras = html_paragraphs(r.get('content_html'))
        body = '\n'.join(paras)
        claim = wp_claim(paras)
    rows.append({
        'source': SOURCE_NAMES.get(r['source'].split('_')[0], r['source']),
        'site_lang': 'hi' if r['source'].endswith('_hi') else 'en',
        'url': r['url'],
        'date': r.get('date'),
        'title': (r.get('title') or '').strip(),
        'claim_text': claim.strip(),
        'claimed_by': r.get('claimed_by'),
        'verdict': r.get('verdict'),
        'tags': '; '.join(as_list(r.get('tags'))),
        'categories': '; '.join(as_list(r.get('categories'))),
        'body': body,
    })
df = pd.DataFrame(rows)

def parse_date(s):
    """WordPress dates are Indian local time without a timezone; BOOM's include +05:30. Convert all to IST."""
    try:
        ts = pd.Timestamp(s)
    except (ValueError, TypeError):
        return pd.NaT
    return ts.tz_convert('Asia/Kolkata').tz_localize(None) if ts.tzinfo is not None else ts

df['date'] = pd.to_datetime(df['date'].map(parse_date), errors='coerce')
before = len(df)
print('missing dates:', df['date'].isna().sum(), '| before START_DATE:', (df['date'] < START_DATE).sum(),
      '| empty titles:', (df['title'].str.len() == 0).sum())
df = df.dropna(subset=['date'])
df = df[(df['date'] >= START_DATE) & (df['title'].str.len() > 0)]
n = len(df)
df = df.drop_duplicates(subset='url').drop_duplicates(subset=['source', 'title'])
print('duplicates removed:', n - len(df))
print(f'Kept {len(df)} of {before} records')

# %% [markdown]
# **Keeping only fact-checks.** Sites also publish explainers, data stories, opinion and media-literacy pieces
# (Factly in particular publishes a lot of data journalism). Three rules:
# 1. drop posts whose **categories** mark them as non-fact-checks (explainers, opinion, podcasts, data stories, …);
# 2. for sites that are *not* pure fact-checkers (everything except Alt News), keep a post only if its categories,
#    title or first paragraph contain fact-check words (fake, false, misleading, viral, claim, morphed, deepfake, …);
# 3. drop posts whose title is in a script other than Latin or Devanagari (e.g. Telugu), which our models don't cover.

# %%
for src, g in df.groupby('source'):
    cats = g['categories'].fillna('').str.split('; ').explode()
    print(f'{src}: most common categories ->', ', '.join(f'{c} ({n})' for c, n in cats[cats != ''].value_counts().head(8).items()))

NON_FACTCHECK = re.compile(r'\b(opinions?|explainers?|analysis|media literacy|weekly wraps?|podcasts?|newsletters?|'
                           r'interviews?|announcements?|careers?|data stories|data|stories|features?|reviews?|'
                           r'government|govt|policy|budget|rti|infographics?|videos? explainers?)\b', re.I)
FACTCHECK_WORDS = re.compile(r'\b(fake|false(ly)?|misleading|misinformation|fact.?checks?|hoax|myths?|rumou?rs?|viral|'
                             r'claims?|claimed|morphed|edited|doctored|deepfakes?|ai.generated|old (video|photo|image)|'
                             r'unrelated|out of context|satire|scam|fabricated|not true|no,|debunk)', re.I)
PURE_FACTCHECKERS = {'alt_news'}

cat_bad = df['categories'].fillna('').str.contains(NON_FACTCHECK) & \
          ~df['categories'].fillna('').str.contains(r'fake|fact.?check|misinformation', case=False)
text_for_check = df['categories'].fillna('') + ' ' + df['title'] + ' ' + df['claim_text'].fillna('')
no_fc_words = ~df['source'].isin(PURE_FACTCHECKERS) & ~text_for_check.str.contains(FACTCHECK_WORDS)
other_script = df['title'].map(lambda t: len(re.findall(r'[\u0980-\u0DFF]', t)) > len(t) * 0.3)

print('\nRemoved: non-fact-check category', cat_bad.sum(), '| no fact-check words', (no_fc_words & ~cat_bad).sum(),
      '| other script (e.g. Telugu)', (other_script & ~cat_bad & ~no_fc_words).sum())
is_fc = ~(cat_bad | no_fc_words | other_script)
print('Removed non-fact-check posts:', (~is_fc).sum())
df = df[is_fc].copy()

print(df['source'].value_counts().to_string(), '\n')
if len(df) >= MIN_RECORDS:
    print(f'✅ Final dataset: {len(df):,} records — meets the {MIN_RECORDS:,}-record minimum.')
else:
    print(f'❌ Final dataset: {len(df):,} records — BELOW the {MIN_RECORDS:,}-record minimum. '
          f'Re-run notebook 01 (it continues scraping BOOM) and then run this notebook again.')

# %% [markdown]
# ## 3. Extra features: language, platforms, media type, time

# %%
def script_lang(text):
    """'hi' if mostly Devanagari letters, else 'en' (covers Hinglish written in Latin script)."""
    letters = re.findall(r'[A-Za-zऀ-ॿ]', text or '')
    if not letters:
        return 'unknown'
    dev = sum('ऀ' <= ch <= 'ॿ' for ch in letters)
    return 'hi' if dev / len(letters) > 0.5 else 'en'

PLATFORMS = {
    'whatsapp': r'whats\s?app|व्हाट्सएप',
    'facebook': r'facebook|फेसबुक',
    'x_twitter': r'twitter|\btweet|\bon x\b|x \(formerly|x handle|x user|ट्विटर',
    'instagram': r'instagram|इंस्टाग्राम',
    'youtube': r'youtube|यूट्यूब',
    'telegram': r'telegram',
    'threads': r'\bthreads\b',
}
MEDIA = [  # first match wins
    ('video', r'\bvideo|clip\b|footage|reel|वीडियो'),
    ('image', r'\bphoto|image|picture|pic\b|तस्वीर|फ़ोटो|फोटो'),
    ('audio', r'\baudio|voice note|ऑडियो'),
    ('text', r'screenshot|tweet|post|message|quote|letter|notice|news ?card|statement|बयान|मैसेज'),
]

text_all = (df['title'] + ' ' + df['claim_text'] + ' ' + df['body']).str.lower()
df['lang'] = df['title'].map(script_lang)
for name, pat in PLATFORMS.items():
    df[f'on_{name}'] = text_all.str.contains(pat, regex=True)
title_claim = (df['title'] + ' ' + df['claim_text']).str.lower()
df['media_type'] = 'other'
for name, pat in reversed(MEDIA):          # reversed so the first rule in MEDIA wins
    df.loc[title_claim.str.contains(pat, regex=True), 'media_type'] = name
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.to_period('M').astype(str)
df[['lang', 'media_type']].value_counts().head(10)

# %% [markdown]
# ## 4. Weak labels (keyword rules)
#
# Rules look at the **title + tags + body** (where the fact-checker states the verdict). They are checked **in order**,
# and the first matching rule wins, e.g. a "doctored AI video" counts as `ai_generated`.
#
# | Label | Meaning | Example signals |
# |---|---|---|
# | `ai_generated` | Made or altered with AI (deepfakes, voice clones, AI images) | deepfake, AI-generated, voice clone |
# | `edited` | Real media manipulated by editing | doctored, morphed, cropped, edited, spliced |
# | `fabricated` | Invented content: fake quotes, letters, screenshots, news cards | did not say, fake letter, fabricated |
# | `satire` | Satire or parody taken as real | satire, parody |
# | `out_of_context` | Real but old or unrelated media shared with a false story | old video, unrelated, from 2019, not from |
# | `other` | Anything else (false statistics, misleading claims…) | — |
#
# The rules are saved to `labeling_rules.json` and reused as a **baseline model** in notebook 04.

# %%
MANIPULATION_RULES = [
    ('ai_generated', r'deep\s?fake|ai[- ]generated|generated (using|with|by) ai|made (using|with) ai|\bai[- ](voice|image|video|clone|tool)|'
                     r'voice[- ]clon|artificial intelligence|synthetic (video|image|voice)|ai से बन|एआई|डीपफेक'),
    ('edited',       r'doctored|morphed|photoshop|\bedited\b|\bediting\b|cropped|clipped|spliced|altered|manipulated|digitally|'
                     r'superimposed|एडिट|छेड़छाड़'),
    ('fabricated',   r'fabricated|did not say|didn\'t say|never said|fake (quote|letter|notice|circular|screenshot|tweet|'
                     r'news ?card|statement|account|order|document|message)|made[- ]up|फर्जी (बयान|पत्र|स्क्रीनशॉट)'),
    ('satire',       r'satir|parody|व्यंग्य'),
    ('out_of_context', r'\bold (video|photo|image|clip|picture)|unrelated|not from|falsely (linked|shared|viral|claimed)|'
                       r'shared as|passed off|from \d{4}|years? old|does not show|doesn\'t show|misleading(ly)? shared|'
                       r'पुराना|पुरानी|असंबंधित'),
]

TOPIC_RULES = [
    ('scam_finance',  r'scam|fraud|phishing|lottery|free (recharge|laptop|scheme|money)|\bloans?\b|\bbank|\brbi\b|\bupi\b|investment|'
                      r'job offer|government scheme|yojana|योजना|ठगी'),
    ('health',        r'covid|corona|vaccin|cancer|\bcures?\b|disease|virus|\bdoctors?\b|hospital|medicine|health|diabetes|'
                      r'outbreak|स्वास्थ्य|वैक्सीन|कोरोना'),
    ('disaster_accident', r'flood|earthquake|cyclone|landslide|\bfire\b|blaze|accident|crash|collapse|stampede|'
                          r'heavy rain|tsunami|बाढ़|भूकंप|हादसा'),
    ('communal',      r'communal|hindu|muslim|islam|temple|mosque|masjid|church|christian|love jihad|\bmob\b|lynch|\briot|'
                      r'religio|\bcows?\b|hijab|namaz|मुस्लिम|हिंदू|मंदिर|मस्जिद|सांप्रदायिक'),
    ('international', r'pakistan|bangladesh|china|israel|gaza|palestin|ukraine|russia|\busa\b|\bu\.s\.|united states|america|nepal|sri lanka|'
                      r'afghanistan|\biran\b|\bwar\b|\barmy\b|military|पाकिस्तान|बांग्लादेश|चीन'),
    ('politics',      r'\bbjp\b|congress|\baap\b|election|\bpolls?\b|\bvot(e|es|er|ers|ing)\b|minister|\bmp\b|\bmla\b|\bmodi\b|rahul gandhi|'
                      r'kejriwal|amit shah|yogi|mamata|party|parliament|lok sabha|campaign|चुनाव|भाजपा|कांग्रेस|मोदी'),
    ('entertainment_sports', r'\bactor|actress|bollywood|\bfilm|movie|cricket|kohli|dhoni|celebrit|singer|olympic|'
                             r'world cup|ipl|football|अभिनेता|क्रिकेट'),
]

def apply_rules(texts, rules, default='other'):
    labels = pd.Series(default, index=texts.index)
    for name, pattern in reversed(rules):            # reversed: earlier rules overwrite later ones (first rule wins)
        labels[texts.str.contains(pattern, regex=True, flags=re.I)] = name
    return labels

# Manipulation: title + tags + first 1500 characters of the body (where the verdict is explained)
label_text = (df['title'] + ' | ' + df['tags'] + ' | ' + df['body'].str[:1500]).str.lower()
df['manipulation_weak'] = apply_rules(label_text, MANIPULATION_RULES)
# Topic: what the claim is about (claim + title + tags)
topic_text = (df['claim_text'] + ' | ' + df['title'] + ' | ' + df['tags']).str.lower()
df['topic_weak'] = apply_rules(topic_text, TOPIC_RULES)

json.dump({'manipulation': MANIPULATION_RULES, 'topic': TOPIC_RULES},
          open(os.path.join(PROC_DIR, 'labeling_rules.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

print(df['manipulation_weak'].value_counts(), '\n')
print(df['topic_weak'].value_counts())

# %%
df = df.sort_values('date').reset_index(drop=True)
df['doc_id'] = [f'd{i:05d}' for i in range(len(df))]
df.to_csv(os.path.join(PROC_DIR, 'factchecks.csv'), index=False)
print('Saved', len(df), 'fact-checks →', os.path.join(PROC_DIR, 'factchecks.csv'))
df[['date', 'source', 'title', 'claim_text', 'manipulation_weak', 'topic_weak']].sample(8, random_state=1)

# %% [markdown]
# ## 5. Annotation sample (hand labels = gold standard)
#
# We sample **400 English fact-checks**, balanced so rare labels like `satire` still appear, and split them between the
# **3 team members**. **60 items are labelled by two people** so we can measure agreement.
#
# Each person gets an Excel file `annotation/annotate_personN.xlsx` with **dropdown menus** for the two label columns,
# so labels can't be mistyped. **How to annotate:**
# 1. In Google Drive, open `misinfo_project/annotation/annotate_personN.xlsx`. It opens in Google Sheets and
#    your edits save straight back into the same file.
# 2. For each row, read the `title` and `claim_text` (open the `url` if unsure) and pick `gold_manipulation` and
#    `gold_topic` from the dropdowns. The *Guidelines* tab explains each label.
# 3. That's it. Notebook 02 reads the file directly. (If Google made a separate Google-Sheets copy instead, use
#    *File → Download → Microsoft Excel*, name it `done_personN.xlsx`, and upload it to the same `annotation` folder.)
#
# ⚠️ The sheets are created **only once**. Re-running this notebook never overwrites them, so labels are safe.
# ⏱️ About 30 seconds per item → ~153 items per person ≈ 75 minutes.

# %%
ANNOTATORS = ['person1', 'person2', 'person3']     # Person 1 = team lead; see the team guide for who is who
N_GOLD, N_OVERLAP = 400, 60
MANIP_LABELS = ['ai_generated', 'edited', 'fabricated', 'out_of_context', 'satire', 'other']
TOPIC_LABELS = ['politics', 'communal', 'health', 'international', 'disaster_accident', 'scam_finance',
                'entertainment_sports', 'other']
ids_path = os.path.join(ANN_DIR, 'gold_ids.json')

def write_annotation_sheet(sheet, path):
    """Excel file with dropdowns for the two label columns + a Guidelines tab."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = 'Label these'
    headers = list(sheet.columns)
    ws.append(headers)
    for row in sheet.itertuples(index=False):
        ws.append([str(v) if v is not None else '' for v in row])
    widths = {'doc_id': 9, 'date': 11, 'source': 9, 'url': 30, 'title': 55, 'claim_text': 70,
              'gold_manipulation': 20, 'gold_topic': 22, 'notes': 25}
    for i, h in enumerate(headers, 1):
        col = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col].width = widths.get(h, 15)
        ws.cell(row=1, column=i).font = Font(bold=True, color='FFFFFF')
        ws.cell(row=1, column=i).fill = PatternFill('solid', fgColor='2D1B3D' if not h.startswith('gold') else 'C2185B')
    for r in range(2, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True, vertical='top')
        url_cell = ws.cell(row=r, column=headers.index('url') + 1)
        url_cell.hyperlink = url_cell.value
        url_cell.font = Font(color='1155CC', underline='single')
    ws.freeze_panes = 'B2'
    for label_col, options in (('gold_manipulation', MANIP_LABELS), ('gold_topic', TOPIC_LABELS)):
        col = ws.cell(row=1, column=headers.index(label_col) + 1).column_letter
        dv = DataValidation(type='list', formula1='"' + ','.join(options) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle='Pick from the list',
                            error='Please choose one of the labels in the dropdown.')
        ws.add_data_validation(dv)
        dv.add(f'{col}2:{col}{ws.max_row}')
    g = wb.create_sheet('Guidelines')
    for line in GUIDELINES.strip().split('\n'):
        g.append([line])
    g.column_dimensions['A'].width = 120
    wb.save(path)

# %%
GUIDELINES = """# Annotation guidelines

Label each item with ONE manipulation type and ONE topic. Use the claim, title and (if needed) the article.

## gold_manipulation — HOW was it faked?
- ai_generated   : created or altered with AI — deepfake video, AI voice clone, AI-generated image.
- edited         : real media changed by editing — doctored, morphed, cropped, spliced, captions changed.
- fabricated     : content invented from scratch — fake quote, fake letter/notice/circular, fake tweet screenshot, fake news card.
- satire         : satire or parody that people believed was real.
- out_of_context : genuine media/information that is old, from another place, or unrelated, shared with a false story.
- other          : none of the above (e.g. false statistics, misleading interpretation, true claims).
If several apply, choose the FIRST that applies in this list.

## gold_topic — WHAT is it about?
- politics             : parties, politicians, elections, government decisions.
- communal             : religion, caste or community conflict.
- health               : diseases, cures, vaccines, medicine, food safety.
- international        : other countries, wars, foreign leaders, India's relations with other countries.
- disaster_accident    : floods, earthquakes, fires, accidents, collapses.
- scam_finance         : scams, fake schemes, banking, money, jobs.
- entertainment_sports : film, celebrities, cricket and other sports.
- other                : anything else.
If several apply, choose the MAIN subject of the claim.
"""
open(os.path.join(ANN_DIR, 'annotation_guidelines.md'), 'w').write(GUIDELINES)

if os.path.exists(ids_path):
    print('Annotation sheets already exist — NOT overwriting them (labels are safe).')
else:
    en = df[df['site_lang'] == 'en']
    per_label = N_GOLD // en['manipulation_weak'].nunique()
    parts = [g.sample(min(len(g), per_label), random_state=RANDOM_SEED) for _, g in en.groupby('manipulation_weak')]
    gold = pd.concat(parts)
    if len(gold) < N_GOLD:                                   # top up randomly if some labels were small
        gold = pd.concat([gold, en.drop(gold.index).sample(min(N_GOLD - len(gold), len(en) - len(gold)),
                                                           random_state=RANDOM_SEED)])
    gold = gold.sample(frac=1, random_state=RANDOM_SEED)   # shuffle so labels aren't grouped

    overlap_ids = gold['doc_id'].iloc[:N_OVERLAP].tolist()
    rest = gold['doc_id'].iloc[N_OVERLAP:].tolist()
    cols = ['doc_id', 'date', 'source', 'url', 'title', 'claim_text']
    assignment = {}
    n = len(ANNOTATORS)
    for k, name in enumerate(ANNOTATORS):
        mine = rest[k::n]
        # each overlap item goes to exactly two annotators (pairs rotate: 1+2, 2+3, 3+1)
        mine += [d for j, d in enumerate(overlap_ids) if j % n in (k, (k + 1) % n)]
        sheet = gold[gold['doc_id'].isin(mine)][cols].copy()
        sheet['date'] = sheet['date'].astype(str).str[:10]
        sheet['gold_manipulation'] = ''
        sheet['gold_topic'] = ''
        sheet['notes'] = ''
        write_annotation_sheet(sheet, os.path.join(ANN_DIR, f'annotate_{name}.xlsx'))
        assignment[name] = len(sheet)
    json.dump({'gold_ids': gold['doc_id'].tolist(), 'overlap_ids': overlap_ids}, open(ids_path, 'w'))
    print('Annotation sheets created. Items per person:', assignment)

# %% [markdown]
# ## 6. After annotation: agreement and rule accuracy
#
# Run this section (or simply *Run all* again) once everyone has finished labelling.
#
# * **Cohen's kappa** measures agreement between two annotators beyond chance (0 = chance, 1 = perfect;
#   above 0.6 is usually called "substantial").
# * We then compare the **weak labels with the gold labels**. This tells us how much to trust the trends we compute
#   from the weak labels in notebook 03.

# %%
from sklearn.metrics import cohen_kappa_score, classification_report

def read_sheet(path):
    return pd.read_excel(path, sheet_name=0) if path.endswith('.xlsx') else pd.read_csv(path)

def normalise(v):
    v = str(v).strip().lower().replace('-', '_').replace(' ', '_')
    return np.nan if v in ('', 'nan', 'none') else v

# For each person use done_personN.(xlsx|csv) if it exists, otherwise their annotate_personN.xlsx (edited in place)
frames = []
for name in ANNOTATORS:
    candidates = [f'done_{name}.xlsx', f'done_{name}.csv', f'annotate_{name}.xlsx']
    path = next((os.path.join(ANN_DIR, c) for c in candidates if os.path.exists(os.path.join(ANN_DIR, c))), None)
    if path is None:
        continue
    sheet = read_sheet(path)
    sheet['gold_manipulation'] = sheet['gold_manipulation'].map(normalise)
    sheet['gold_topic'] = sheet['gold_topic'].map(normalise)
    filled = sheet.dropna(subset=['gold_manipulation', 'gold_topic'])
    print(f'{name}: {len(filled)} of {len(sheet)} rows labelled  ({os.path.basename(path)})')
    bad = filled[~filled['gold_manipulation'].isin(MANIP_LABELS) | ~filled['gold_topic'].isin(TOPIC_LABELS)]
    if len(bad):
        print(f'   ⚠️ {len(bad)} rows have unknown labels and are ignored:', bad[['doc_id', 'gold_manipulation', 'gold_topic']].values.tolist()[:5])
        filled = filled.drop(bad.index)
    frames.append(filled.assign(annotator=name))

if not frames or sum(len(f) for f in frames) == 0:
    print('No labels yet — come back after annotating.')
else:
    ann = pd.concat(frames, ignore_index=True)
    print('Annotations loaded:', len(ann), 'from', sorted(ann['annotator'].unique()))

    # Agreement on doubly-annotated items
    dup = ann[ann.duplicated('doc_id', keep=False)].sort_values(['doc_id', 'annotator'])
    pairs = dup.groupby('doc_id').head(2)
    a, b = pairs.groupby('doc_id').nth(0), pairs.groupby('doc_id').nth(1)
    a, b = a.set_index('doc_id'), b.set_index('doc_id')
    common = a.index.intersection(b.index)
    agreement = {}
    for c in ('gold_manipulation', 'gold_topic'):
        if len(common) > 1:
            k = cohen_kappa_score(a.loc[common, c], b.loc[common, c])
            acc = (a.loc[common, c] == b.loc[common, c]).mean()
            agreement[c] = {'items': len(common), 'kappa': round(k, 3), 'raw_agreement': round(acc, 3)}
    print('Inter-annotator agreement:', agreement)
    json.dump(agreement, open(os.path.join(ANN_DIR, 'agreement.json'), 'w'), indent=1)

    # Save disagreements so the team can look at them (useful examples for the report)
    if len(common):
        dis = pd.DataFrame({'doc_id': common,
                            'manip_a': a.loc[common, 'gold_manipulation'].values, 'manip_b': b.loc[common, 'gold_manipulation'].values,
                            'topic_a': a.loc[common, 'gold_topic'].values, 'topic_b': b.loc[common, 'gold_topic'].values})
        dis = dis[(dis.manip_a != dis.manip_b) | (dis.topic_a != dis.topic_b)]
        dis.merge(df[['doc_id', 'title', 'url']], on='doc_id').to_csv(os.path.join(ANN_DIR, 'disagreements.csv'), index=False)
        print(len(dis), 'disagreements saved to annotation/disagreements.csv')

    # One gold label per item: where two people disagree, the lower-numbered person's label is kept
    gold_final = ann.sort_values('annotator').drop_duplicates('doc_id')[['doc_id', 'gold_manipulation', 'gold_topic']]
    gold_final.to_csv(os.path.join(PROC_DIR, 'gold_labels.csv'), index=False)
    print('Gold labels saved:', len(gold_final))

    merged = df.merge(gold_final, on='doc_id')
    for weak, goldc in (('manipulation_weak', 'gold_manipulation'), ('topic_weak', 'gold_topic')):
        print(f'\n=== How good are the keyword rules? {weak} vs {goldc} ===')
        print(classification_report(merged[goldc], merged[weak], zero_division=0))
