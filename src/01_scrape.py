# Exported from notebooks/01_scrape.ipynb. Run the notebook in Google Colab; this file is for reading.

# %% [markdown]
# # 01 · Scraping Indian fact-check websites
#
# **Project:** Mapping misinformation in India: what gets faked, and is AI making it worse?
#
# This notebook builds our dataset by collecting fact-check articles from:
#
# | Source | How | What we get |
# |---|---|---|
# | **Alt News** (English) | Public WordPress REST API (`/wp-json/wp/v2/posts`) | title, date, full text, categories, tags |
# | **Alt News** (Hindi) | Same API on `/hindi/` | same, in Hindi |
# | **Fact Crescendo** (English) | Public WordPress REST API | title, date, full text, categories, tags |
# | **BOOM** | Listing pages `/fact-check/1, /2, …` + each article page | title, date, **claim box** (claim, claimed by, verdict), tags, text |
# | *Factly, Newschecker, DFRAC* (optional) | WordPress REST API | tried; skipped automatically if blocked or disallowed |
#
# **Minimum dataset size: 10,000 records.** We collect from 2016 onwards and from several sources; the final cell checks
# the total against the 10,000 minimum (we aim for 12,000+ raw records because cleaning removes duplicates and non-fact-checks).
#
# **Responsible scraping** — before scraping a site we **check its `robots.txt` automatically** and skip it if our pages are disallowed; we identify ourselves
# with a User-Agent, wait between requests, and use the data for academic research only (we don't republish articles).
#
# Everything is saved to Google Drive as it goes, so if Colab disconnects you can just **re-run the notebook
# and it resumes** where it stopped.
#
# ⏱️ Expect roughly 2–3 hours for the full scrape (the WordPress sources take minutes; BOOM is slower because it needs one request per article). Run it in the background and start the
# annotation guidelines meanwhile. Use *Runtime → Run all*.

# %%
# Mount Google Drive so data survives Colab restarts
from google.colab import drive
drive.mount('/content/drive')

# %%
import os, re, json, time, random
from datetime import datetime
import requests
from bs4 import BeautifulSoup

# ----------------------------- CONFIG -----------------------------
PROJECT_DIR = os.environ.get('PROJECT_DIR', '/content/drive/MyDrive/misinfo_project')
RAW_DIR = os.path.join(PROJECT_DIR, 'data', 'raw')
os.makedirs(RAW_DIR, exist_ok=True)

START_DATE = '2016-01-01'   # collect articles published on/after this date (long history = more records + a before/after-AI comparison)
DELAY = 1.0                 # seconds to wait between requests (be polite!)
BOOM_MAX_PAGES = 1500       # BOOM listing pages to walk (~18 articles each); the loop also stops when it passes START_DATE
BOOM_MAX_ARTICLES = 7000    # cap on BOOM article pages per run (~2 h). Re-running continues where it stopped.
MIN_RECORDS = 10000         # project requirement: the final dataset must have at least this many records
TEST_MODE = False           # True = only a few pages per source (to check everything works quickly)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (academic research project on misinformation; contact via university) '
                  'Python-requests',
    'Accept-Language': 'en-IN,en;q=0.9,hi;q=0.8',
}
print('Saving raw data to', RAW_DIR)

# %% [markdown]
# ## Helper functions
# `get()` retries failed requests with a growing wait (*exponential backoff*) and always sleeps `DELAY`
# seconds between requests. `append_jsonl()` writes one JSON record per line, which is safe to resume.

# %%
session = requests.Session()
session.headers.update(HEADERS)

def get(url, params=None, retries=4):
    """GET a URL politely, retrying on errors. Returns a Response or None."""
    for attempt in range(retries):
        try:
            time.sleep(DELAY + random.uniform(0, 0.5))
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code in (400, 404):         # e.g. asked for a page past the last one
                return r
            print(f'  HTTP {r.status_code} for {r.url} (attempt {attempt + 1})')
        except requests.RequestException as e:
            print(f'  Error {e.__class__.__name__} for {url} (attempt {attempt + 1})')
        time.sleep(2 ** attempt * 3)
    return None

def append_jsonl(path, record):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def html_to_text(html):
    return BeautifulSoup(html or '', 'lxml').get_text(' ', strip=True)

from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser
_robots = {}

def robots_allows(url):
    """Check the site's robots.txt before scraping. Unreachable robots.txt = allowed (standard practice)."""
    parts = urlsplit(url)
    root = f'{parts.scheme}://{parts.netloc}'
    if root not in _robots:
        rp = RobotFileParser()
        r = get(root + '/robots.txt', retries=1)
        rp.parse(r.text.splitlines() if (r is not None and r.status_code == 200) else [])
        _robots[root] = rp
    return _robots[root].can_fetch(HEADERS['User-Agent'], url)

# %% [markdown]
# ## 1. WordPress sites (Alt News English, Alt News Hindi, optionally Factly)
#
# WordPress sites have a public JSON API. We ask for 100 posts per page, newest first, published after `START_DATE`.
# The response header `X-WP-TotalPages` tells us how many pages there are. Category and tag **IDs** are then
# converted into names with two more API calls.

# %%
WP_SOURCES = {
    'altnews_en':       'https://www.altnews.in/wp-json/wp/v2',
    'altnews_hi':       'https://www.altnews.in/hindi/wp-json/wp/v2',
    'factcrescendo_en': 'https://english.factcrescendo.com/wp-json/wp/v2',
    # optional sources: skipped automatically if blocked, disallowed by robots.txt, or not WordPress
    'factly':           'https://factly.in/wp-json/wp/v2',
    'newschecker_en':   'https://newschecker.in/wp-json/wp/v2',
    'dfrac_en':         'https://dfrac.org/en/wp-json/wp/v2',
}

def wp_term_names(api, taxonomy, ids):
    """Turn a set of category/tag IDs into {id: name} using the API (100 at a time)."""
    names, ids = {}, sorted(ids)
    for i in range(0, len(ids), 100):
        chunk = ids[i:i + 100]
        r = get(f'{api}/{taxonomy}', params={'include': ','.join(map(str, chunk)), 'per_page': 100,
                                              '_fields': 'id,name'})
        if r is not None and r.status_code == 200:
            for t in r.json():
                names[t['id']] = BeautifulSoup(t['name'], 'lxml').get_text()
    return names

def scrape_wordpress(source, api):
    out_path = os.path.join(RAW_DIR, f'{source}.jsonl')
    done = {rec['id'] for rec in read_jsonl(out_path)}
    print(f'\n=== {source}: {len(done)} posts already saved ===')

    if not robots_allows(f'{api}/posts'):
        print(f'  robots.txt of {source} disallows its API — skipping.')
        return
    params = {'per_page': 100, 'after': START_DATE + 'T00:00:00', 'orderby': 'date', 'order': 'desc',
              '_fields': 'id,date,link,title,content,excerpt,categories,tags'}
    first = get(f'{api}/posts', params={**params, 'page': 1})
    if first is None or first.status_code != 200 or not first.headers.get('X-WP-TotalPages'):
        print(f'  Could not reach {source} (status {getattr(first, "status_code", None)}). Skipping.')
        return
    total_pages = int(first.headers.get('X-WP-TotalPages', 1))
    if TEST_MODE:
        total_pages = min(total_pages, 2)
    print(f'  {first.headers.get("X-WP-Total", "?")} posts in {total_pages} pages')

    new_posts = []
    for page in range(1, total_pages + 1):
        r = first if page == 1 else get(f'{api}/posts', params={**params, 'page': page})
        if r is None or r.status_code != 200:
            print(f'  stopped at page {page}')
            break
        batch = [p for p in r.json() if p['id'] not in done]
        new_posts.extend(batch)
        print(f'  page {page}/{total_pages}: {len(batch)} new posts')
        if not batch and page > 1 and len(done) > 0:
            print('  reached posts we already have — stopping early')
            break

    if not new_posts:
        return
    cat_ids = {c for p in new_posts for c in p.get('categories', [])}
    tag_ids = {t for p in new_posts for t in p.get('tags', [])}
    cats = wp_term_names(api, 'categories', cat_ids)
    tags = wp_term_names(api, 'tags', tag_ids)

    for p in new_posts:
        append_jsonl(out_path, {
            'source': source,
            'id': p['id'],
            'url': p['link'],
            'date': p['date'],
            'title': html_to_text(p['title']['rendered']),
            'content_html': p['content']['rendered'],
            'excerpt': html_to_text(p['excerpt']['rendered']),
            'categories': [cats.get(c, str(c)) for c in p.get('categories', [])],
            'tags': [tags.get(t, str(t)) for t in p.get('tags', [])],
            'scraped_at': datetime.now().isoformat(timespec='seconds'),
        })
    print(f'  saved {len(new_posts)} new posts → {out_path}')

# %%
for source, api in WP_SOURCES.items():
    scrape_wordpress(source, api)

def count_records():
    return {f: len(read_jsonl(os.path.join(RAW_DIR, f))) for f in sorted(os.listdir(RAW_DIR)) if f.endswith('.jsonl')}
wp_total = sum(count_records().values())
print(f'\nWordPress sources total so far: {wp_total:,} records (target: {MIN_RECORDS:,}+ after cleaning; BOOM comes next)')

# %% [markdown]
# ## 2. BOOM
#
# BOOM is not WordPress, so we scrape HTML:
# 1. Walk the listing pages `https://www.boomlive.in/fact-check/1`, `/2`, … and collect article links
#    (they look like `/fact-check/<slug>-<number>`).
# 2. Open each article and extract: title, publish date, the **claim box** (*Claim*, *Claimed By*, *Fact Check* verdict),
#    tags and the article text.
#
# BOOM's `robots.txt` allows these pages (it only blocks things like search and `?page=` URLs, which we don't use).

# %%
BOOM_BASE = 'https://www.boomlive.in'
ARTICLE_RE = re.compile(r'^(?:https://www\.boomlive\.in)?/fact-check/([a-z0-9-]+-\d+)/?$')

def boom_listing_links(page_html):
    soup = BeautifulSoup(page_html, 'lxml')
    links = []
    for a in soup.find_all('a', href=True):
        m = ARTICLE_RE.match(a['href'].split('?')[0].split('#')[0])
        if m:
            url = f'{BOOM_BASE}/fact-check/{m.group(1)}'
            if url not in links:
                links.append(url)
    return links

def _meta(soup, **attrs):
    tag = soup.find('meta', attrs=attrs)
    return tag['content'].strip() if tag and tag.get('content') else None

def _jsonld_items(soup):
    items = []
    for s in soup.find_all('script', type='application/ld+json'):
        try:
            data = json.loads(s.string or '')
        except (json.JSONDecodeError, TypeError):
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            d = stack.pop()
            if isinstance(d, dict):
                items.append(d)
                stack.extend(d.get('@graph', []) if isinstance(d.get('@graph'), list) else [])
            elif isinstance(d, list):
                stack.extend(d)
    return items

BOX_LABELS = {'claim', 'claimed by', 'fact check', 'fact-check', 'rating'}

def _next_value(lines, start):
    """First line from `start` on that is real text (not just ':' and not another box label)."""
    for line in lines[start:start + 4]:
        v = line.strip().strip(':-–|').strip()
        if v and v.lower() not in BOX_LABELS:
            return v
    return None

def _box_value(lines, label):
    """Find 'Claim' / 'Claimed By' / 'Fact Check' in the page text and return the value next to it."""
    for i, line in enumerate(lines):
        low = line.lower().strip().rstrip(':').strip()
        if low == label.lower():
            return _next_value(lines, i + 1)
        if line.lower().startswith(label.lower() + ':'):
            return line.split(':', 1)[1].strip() or _next_value(lines, i + 1)
    return None

def parse_boom_article(html, url):
    soup = BeautifulSoup(html, 'lxml')
    rec = {'source': 'boom', 'url': url, 'id': url.rsplit('-', 1)[-1]}

    # --- title & date: Open Graph / article meta tags, then JSON-LD as a fallback ---
    rec['title'] = _meta(soup, property='og:title') or (soup.h1.get_text(' ', strip=True) if soup.h1 else None)
    rec['date'] = _meta(soup, property='article:published_time')
    rec['tags'] = [t['content'] for t in soup.find_all('meta', attrs={'property': 'article:tag'}) if t.get('content')]

    claim = claimed_by = verdict = None
    for item in _jsonld_items(soup):
        typ = item.get('@type')
        typ = typ if isinstance(typ, list) else [typ]
        if 'ClaimReview' in typ:
            claim = claim or item.get('claimReviewed')
            rating = item.get('reviewRating') or {}
            verdict = verdict or rating.get('alternateName')
            author = (item.get('itemReviewed') or {}).get('author') or {}
            claimed_by = claimed_by or (author.get('name') if isinstance(author, dict) else None)
        if any(t in ('NewsArticle', 'Article') for t in typ if t):
            rec['date'] = rec['date'] or item.get('datePublished')
            if not rec['tags'] and item.get('keywords'):
                kw = item['keywords']
                rec['tags'] = kw if isinstance(kw, list) else [k.strip() for k in str(kw).split(',')]

    # --- the visible claim box: "Claim … Claimed By … Fact Check: False" ---
    lines = [l.strip() for l in soup.get_text('\n').split('\n') if l.strip()]
    claim = claim or _box_value(lines, 'Claim')
    claimed_by = claimed_by or _box_value(lines, 'Claimed By')
    verdict = verdict or _box_value(lines, 'Fact Check')
    rec.update({'claim': claim, 'claimed_by': claimed_by, 'verdict': verdict})

    # --- tags shown as links (e.g. /tags/deepfake) if meta tags were missing ---
    if not rec['tags']:
        rec['tags'] = sorted({a.get_text(' ', strip=True) for a in soup.find_all('a', href=True)
                              if re.search(r'/tags?/', a['href']) and a.get_text(strip=True)})

    # --- article text: paragraphs inside the main article (fallback: all long paragraphs) ---
    body = soup.find('article') or soup
    paras = [p.get_text(' ', strip=True) for p in body.find_all('p')]
    rec['body'] = '\n'.join(p for p in paras if len(p) > 40)
    rec['scraped_at'] = datetime.now().isoformat(timespec='seconds')
    return rec

# %% [markdown]
# ### Check the parser on 3 articles first
# Look at the output: `title`, `date`, `claim`, `verdict` and `tags` should be filled in.
# If `claim` or `verdict` are empty for every article, BOOM's page layout differs from what we expect —
# run the debug cell below and adjust `_box_value` (or send the output to whoever maintains the code).

# %%
r = get(f'{BOOM_BASE}/fact-check/1')
sample_links = boom_listing_links(r.text)[:3] if r is not None else []
print(f'{len(sample_links)} sample links:', *sample_links, sep='\n  ')
for url in sample_links:
    resp = get(url)
    if resp is not None and resp.status_code == 200:
        rec = parse_boom_article(resp.text, url)
        print({k: (v[:100] + '…' if isinstance(v, str) and len(v) > 100 else v)
               for k, v in rec.items() if k != 'scraped_at'})

# %%
# DEBUG (only if claim/verdict came out empty): show the page text around the word "Claim"
if sample_links:
    resp = get(sample_links[0])
    text = BeautifulSoup(resp.text, 'lxml').get_text('\n') if resp is not None else ''
    i = text.find('Claim')
    print(text[max(0, i - 300): i + 600] if i >= 0 else 'The word "Claim" was not found on the page')

# %% [markdown]
# ### Collect all article links, then scrape each article
# Links are saved to `boom_links.json` and articles to `boom.jsonl`, so both steps resume after a disconnect.

# %%
links_path = os.path.join(RAW_DIR, 'boom_links.json')
all_links = json.load(open(links_path)) if os.path.exists(links_path) else []
seen = set(all_links)
max_pages = 3 if TEST_MODE else BOOM_MAX_PAGES
empty_pages = 0

if not robots_allows(f'{BOOM_BASE}/fact-check/1'):
    print('robots.txt disallows BOOM fact-check pages — skipping BOOM'); max_pages = 0
for page in range(1, max_pages + 1):
    r = get(f'{BOOM_BASE}/fact-check/{page}')
    if r is None or r.status_code != 200:
        print(f'listing page {page}: failed, stopping'); break
    links = boom_listing_links(r.text)
    new = [l for l in links if l not in seen]
    all_links.extend(new); seen.update(new)
    print(f'listing page {page}: {len(links)} links, {len(new)} new (total {len(all_links)})')
    empty_pages = empty_pages + 1 if not links else 0
    if empty_pages >= 3:
        print('3 empty pages in a row — reached the end'); break
    if page % 10 == 0:
        json.dump(all_links, open(links_path, 'w'))
json.dump(all_links, open(links_path, 'w'))
print('Total BOOM article links:', len(all_links))

# %%
boom_path = os.path.join(RAW_DIR, 'boom.jsonl')
done_urls = {rec['url'] for rec in read_jsonl(boom_path)}
todo = [u for u in all_links if u not in done_urls]
todo = todo[:(30 if TEST_MODE else BOOM_MAX_ARTICLES)]
print(f'{len(done_urls)} already scraped, {len(todo)} to go in this run')

too_old = 0
for i, url in enumerate(todo, 1):
    resp = get(url)
    if resp is None or resp.status_code != 200:
        continue
    rec = parse_boom_article(resp.text, url)
    append_jsonl(boom_path, rec)
    if rec.get('date') and rec['date'][:10] < START_DATE:
        too_old += 1
        if too_old >= 20:            # listing is newest-first, so many old articles = we're done
            print('Reached articles older than START_DATE — stopping'); break
    if i % 50 == 0:
        print(f'  {i}/{len(todo)} scraped (latest: {rec.get("date", "")[:10]} {rec.get("title", "")[:60]})')
print('BOOM done:', len(read_jsonl(boom_path)), 'articles saved')

# %% [markdown]
# ## 3. Summary of what we collected

# %%
total = 0
for fname in sorted(os.listdir(RAW_DIR)):
    if fname.endswith('.jsonl'):
        recs = read_jsonl(os.path.join(RAW_DIR, fname))
        total += len(recs)
        dates = sorted(r['date'][:10] for r in recs if r.get('date'))
        span = f'{dates[0]} → {dates[-1]}' if dates else 'no dates'
        print(f'{fname:22s} {len(recs):6d} articles   {span}')
print(f'{"TOTAL":22s} {total:6d} articles')
if TEST_MODE:
    print('\n(TEST_MODE: small numbers are expected. Set TEST_MODE = False for the full scrape.)')
elif total >= 12000:
    print(f'\n✅ {total:,} raw records — comfortably above the {MIN_RECORDS:,} minimum (some are removed in cleaning).')
elif total >= MIN_RECORDS:
    print(f'\n⚠️ {total:,} raw records — just above {MIN_RECORDS:,}. Cleaning removes some, so run this notebook once more '
          f'(BOOM continues where it stopped) to add a safety margin.')
else:
    print(f'\n❌ Only {total:,} raw records — below the {MIN_RECORDS:,} minimum. Run this notebook again: BOOM continues '
          f'where it stopped (up to {BOOM_MAX_ARTICLES:,} more articles per run).')
