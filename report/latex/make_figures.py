"""Publication figures for the paper, drawn from the project's results files.

All numbers come from files in ./data (copied unchanged from the notebook outputs).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Times-like serif to match the paper body (TeX Gyre Termes)
for f in ["/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf"]:
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Liberation Serif", "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
ACCENT, GREY, DARK = "#1f5fa8", "#9a9a9a", "#333333"
COL, FULL = 3.45, 7.1   # inches: one column, full text width


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---------- Figure: AI share by year (a) and by source (b) ----------
y = pd.read_csv("data/ai_share_by_year_ci.csv")
src = json.load(open("data/analysis_summary.json"))["ai_by_source"]
names = {"newschecker": "Newschecker", "factly": "Factly", "alt_news": "Alt News",
         "fact_crescendo": "Fact Crescendo"}

fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.95), gridspec_kw={"width_ratios": [1.45, 1]})
post = y["year"] >= 2023
for mask, colr in [(~post, GREY), (post, ACCENT)]:
    d = y[mask]
    a.errorbar(d["year"], d["share_pct"], yerr=[d["share_pct"] - d["ci_low_pct"], d["ci_high_pct"] - d["share_pct"]],
               fmt="o", ms=3.2, color=colr, ecolor=colr, elinewidth=1.0, capsize=1.5)
for _, r in y[y["year"] >= 2022].iterrows():
    off = (-3, 6) if r.year == 2022 else (4, -2)
    a.annotate(f"{r.share_pct:.1f}%", (r.year, r.share_pct), xytext=off, textcoords="offset points",
               fontsize=6.5, color=DARK, ha="right" if r.year == 2022 else "left")
a.axvline(2022.5, color=DARK, lw=0.7, ls=(0, (3, 2)))
a.text(2022.4, 15.2, "ChatGPT released\n30 Nov 2022", ha="right", va="top", fontsize=6.3, color=DARK)
a.set_xticks(y["year"]); a.set_xticklabels([str(v) if v < 2026 else "2026*" for v in y["year"]])
a.set_ylabel("AI-generated share (%)"); a.set_ylim(-0.5, 16.8)
a.set_title("(a) Share of fact-checks per year, 95% Wilson CI", loc="left")
a.grid(axis="y", lw=0.3, color="#dddddd")

order = sorted(src, key=lambda r: -r["ai_pct_2024plus"])
pos = np.arange(len(order)); w = 0.38
for i, r in enumerate(order):
    for j, (n, pct, colr) in enumerate([(r["n_up_to_2022"], r["ai_pct_up_to_2022"], GREY),
                                         (r["n_2024plus"], r["ai_pct_2024plus"], ACCENT)]):
        k = round(pct * n / 100); lo, hi = wilson(k, n)
        b.barh(i + (w / 2 if j == 0 else -w / 2), pct, height=w, color=colr,
               xerr=[[pct - 100 * lo], [100 * hi - pct]], error_kw={"elinewidth": 0.7, "capsize": 1.2})
    k2 = round(r["ai_pct_2024plus"] * r["n_2024plus"] / 100); hi2 = 100 * wilson(k2, r["n_2024plus"])[1]
    b.text(hi2 + 0.8, i - w / 2, f"{r['ai_pct_2024plus']:.1f}%", va="center", fontsize=6.5)
    b.text(0.8, i + w / 2, f"{r['ai_pct_up_to_2022']:.2f}%", va="center", fontsize=5.8, color="#666666")
b.set_yticks(pos); b.set_yticklabels([names[r["source"]] for r in order]); b.invert_yaxis()
b.set_xlabel("AI-generated share (%)"); b.set_xlim(0, 34)
b.set_title("(b) By fact-checker", loc="left")
b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=ACCENT)],
         labels=["up to 2022", "2024–2026"], frameon=False, loc="lower right")
b.grid(axis="x", lw=0.3, color="#dddddd")
fig.tight_layout(w_pad=1.5)
fig.savefig("fig/fig_ai_share.pdf")
plt.close(fig)

# ---------- Figure: manipulation type by year ----------
m = pd.read_csv("data/manipulation_by_year_pct.csv")
cols = ["out_of_context", "edited", "ai_generated", "fabricated", "satire", "other"]
labels = {"out_of_context": "out-of-context", "edited": "edited", "ai_generated": "AI-generated",
          "fabricated": "fabricated", "satire": "satire", "other": "other"}
colors = {"out_of_context": "#4a7fb8", "edited": "#e3a44a", "ai_generated": "#c0392b",
          "fabricated": "#8e6bb5", "satire": "#6aa56a", "other": "#d6d6d6"}
fig, ax = plt.subplots(figsize=(COL, 1.85))
bottom = np.zeros(len(m))
for c in cols:
    ax.bar(m["year"], m[c], bottom=bottom, color=colors[c], width=0.72, label=labels[c], linewidth=0)
    bottom += m[c].to_numpy()
ax.set_xticks(m["year"]); ax.set_xticklabels([f"'{str(v)[2:]}" + ("*" if v == 2026 else "") for v in m["year"]])
ax.set_ylabel("% of fact-checks"); ax.set_ylim(0, 100)
ax.legend(ncol=1, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left", handlelength=1.0)
fig.savefig("fig/fig_manip_year.pdf")
plt.close(fig)

# ---------- Figure: learning curve (a) and confusion matrix (b) ----------
ab = pd.read_csv("data/table3_ablations.csv")
lc = ab[ab["ablation"] == "train size"].copy()
lc["n"] = lc["setting"].str.extract(r"\((\d+)\)").astype(int)
g = pd.read_csv("data/gold_labels.csv")
e = pd.read_csv("data/errors_manipulation.csv"); e["doc_id"] = e["doc_id"].astype(str)
d = g.rename(columns={"ai_manipulation": "true"})[["doc_id", "true"]].copy()
d["pred"] = d["true"]
err = dict(zip(e["doc_id"], e["pred"]))
d.loc[d["doc_id"].isin(err), "pred"] = d.loc[d["doc_id"].isin(err), "doc_id"].map(err)
assert (d["true"] != d["pred"]).sum() == len(e) == 173
cls = ["ai_generated", "edited", "fabricated", "out_of_context", "satire", "other"]
short = ["AI-gen.", "edited", "fabric.", "out-of-ctx", "satire", "other"]
cm = pd.crosstab(d["true"], d["pred"]).reindex(index=cls, columns=cls, fill_value=0).to_numpy()
rown = cm / cm.sum(axis=1, keepdims=True)

fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.05), gridspec_kw={"width_ratios": [1, 1]})
for task, colr, mk in [("manipulation", ACCENT, "o"), ("topic", GREY, "s")]:
    s = lc[lc["task"] == task].sort_values("n")
    a.plot(s["n"], s["macro_f1"], marker=mk, ms=3.2, lw=1.1, color=colr, label=task)
    a.annotate(f"{s['macro_f1'].iloc[-1]:.2f}", (s["n"].iloc[-1], s["macro_f1"].iloc[-1]),
               xytext=(4, -2), textcoords="offset points", fontsize=6.5)
a.set_xscale("log"); a.set_xticks(lc["n"].unique()); a.set_xticklabels([f"{v:,}" for v in sorted(lc["n"].unique())])
a.minorticks_off(); a.set_xlabel("training claims (log scale)"); a.set_ylabel("gold macro-F1")
a.set_ylim(0.25, 0.68); a.legend(frameon=False, loc="lower right"); a.grid(lw=0.3, color="#dddddd")
a.set_title("(a) Learning curve, TF-IDF + LR (default C)", loc="left")
im = b.imshow(rown, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(cls)):
    for j in range(len(cls)):
        b.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=6.3,
               color="white" if rown[i, j] > 0.55 else DARK)
b.set_xticks(range(len(cls))); b.set_xticklabels(short, rotation=30, ha="right")
b.set_yticks(range(len(cls))); b.set_yticklabels(short)
b.set_xlabel("predicted"); b.set_ylabel("gold")
b.set_title("(b) Confusion matrix, manipulation (counts)", loc="left")
for s in b.spines.values():
    s.set_visible(False)
fig.tight_layout(w_pad=2.0)
fig.savefig("fig/fig_models.pdf")
plt.close(fig)
print("figures written")

# ======================= additional figures =======================
summ = json.load(open("data/analysis_summary.json"))

# ---------- Corpus profile: format, platforms, topics ----------
fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 1.55), gridspec_kw={"width_ratios": [1, 1.15, 1.25]})
media = summ["media_share"]
mk = sorted(media, key=lambda k: -media[k]); mv = [100 * media[k] for k in mk]
a.barh(mk, mv, color=[ACCENT if k == "video" else GREY for k in mk], height=0.6)
for i, v in enumerate(mv):
    a.text(v + 1, i, f"{v:.1f}%" if v < 1 else f"{v:.0f}%", va="center", fontsize=6.5)
a.invert_yaxis(); a.set_xlim(0, 68); a.set_xlabel("% of fact-checks"); a.set_title("(a) Format of debunked content", loc="left")
plat = {k.replace("on_", "").replace("x_twitter", "X/Twitter").replace("whatsapp", "WhatsApp").replace("youtube", "YouTube")
        .replace("facebook", "Facebook").replace("instagram", "Instagram").replace("telegram", "Telegram").replace("threads", "Threads"): v
        for k, v in summ["platform_mention_pct"].items()}
pk = sorted(plat, key=lambda k: -plat[k]); pv = [plat[k] for k in pk]
b.barh(pk, pv, color=GREY, height=0.6)
for i, v in enumerate(pv):
    b.text(v + 1, i, f"{v:.0f}%" if v >= 1 else f"{v:.1f}%", va="center", fontsize=6.5)
b.invert_yaxis(); b.set_xlim(0, 72); b.set_xlabel("% of fact-checks naming platform"); b.set_title("(b) Platforms named in the article", loc="left")
top = summ["topic_share_overall"]
tl = {"other": "other", "communal": "communal", "politics": "politics", "international": "international", "health": "health",
      "disaster_accident": "disaster/accident", "entertainment_sports": "entertainment/sports", "scam_finance": "scam/finance"}
tk = sorted(top, key=lambda k: -top[k]); tv = [100 * top[k] for k in tk]
c.barh([tl[k] for k in tk], tv, color=[GREY if k == "other" else ACCENT for k in tk], height=0.6)
for i, v in enumerate(tv):
    c.text(v + 0.6, i, f"{v:.0f}%", va="center", fontsize=6.5)
c.invert_yaxis(); c.set_xlim(0, 28); c.set_xlabel("% of fact-checks (weak labels)"); c.set_title("(c) Topic", loc="left")
for ax in (a, b, c):
    ax.tick_params(axis="y", length=0)
fig.tight_layout(w_pad=1.2)
fig.savefig("fig/fig_corpus.pdf"); plt.close(fig)

# ---------- Top tags ----------
tags = list(summ["top_tags"].items())[:20]
fig, ax = plt.subplots(figsize=(COL, 2.55))
ax.barh([t for t, _ in tags], [n for _, n in tags], color=GREY, height=0.65)
for i, (_, n) in enumerate(tags):
    ax.text(n + 4, i, str(n), va="center", fontsize=6.2)
ax.invert_yaxis(); ax.set_xlabel("fact-checks carrying the tag"); ax.set_xlim(0, 385)
ax.tick_params(axis="y", length=0, labelsize=6.6)
fig.savefig("fig/fig_tags.pdf"); plt.close(fig)

# ---------- Gold-set composition ----------
gm = pd.read_csv("data/gold_meta.csv"); gm["year"] = pd.to_datetime(gm["date"]).dt.year
ct = pd.crosstab(gm["year"], gm["source"]).reindex(range(2016, 2027), fill_value=0)
srcs = ["factly", "alt_news", "newschecker", "fact_crescendo"]
scol = {"factly": "#4a7fb8", "alt_news": "#9cc0e4", "newschecker": "#e3a44a", "fact_crescendo": "#bdbdbd"}
fig, ax = plt.subplots(figsize=(COL, 1.55))
bot = np.zeros(len(ct))
for s_ in srcs:
    ax.bar(ct.index, ct[s_], bottom=bot, color=scol[s_], width=0.72, label=f"{names[s_]} ({ct[s_].sum()})", linewidth=0)
    bot += ct[s_].to_numpy()
for x, v in zip(ct.index, bot):
    ax.text(x, v + 1, str(int(v)), ha="center", fontsize=6)
ax.axvline(2022.5, color=DARK, lw=0.7, ls=(0, (3, 2)))
ax.set_xticks(ct.index); ax.set_xticklabels([f"'{str(v)[2:]}" for v in ct.index]); ax.set_ylabel("gold items"); ax.set_ylim(0, 98)
ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=2)
fig.savefig("fig/fig_gold.pdf"); plt.close(fig)

# ---------- Topic confusion matrix ----------
et = pd.read_csv("data/errors_topic.csv"); et["doc_id"] = et["doc_id"].astype(str)
dt = g.rename(columns={"ai_topic": "true"})[["doc_id", "true"]].copy(); dt["pred"] = dt["true"]
errt = dict(zip(et["doc_id"], et["pred"]))
dt.loc[dt["doc_id"].isin(errt), "pred"] = dt.loc[dt["doc_id"].isin(errt), "doc_id"].map(errt)
assert (dt["true"] != dt["pred"]).sum() == len(et) == 145
tcls = ["politics", "communal", "international", "health", "disaster_accident", "entertainment_sports", "scam_finance", "other"]
tshort = ["politics", "communal", "internat.", "health", "disaster", "ent./sports", "scam/fin.", "other"]
cmt = pd.crosstab(dt["true"], dt["pred"]).reindex(index=tcls, columns=tcls, fill_value=0).to_numpy()
rnt = cmt / cmt.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(COL, 2.45))
ax.imshow(rnt, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(tcls)):
    for j in range(len(tcls)):
        ax.text(j, i, str(cmt[i, j]), ha="center", va="center", fontsize=6.2, color="white" if rnt[i, j] > 0.55 else DARK)
ax.set_xticks(range(len(tcls))); ax.set_xticklabels(tshort, rotation=35, ha="right")
ax.set_yticks(range(len(tcls))); ax.set_yticklabels(tshort); ax.set_xlabel("predicted"); ax.set_ylabel("gold")
for s_ in ax.spines.values():
    s_.set_visible(False)
fig.savefig("fig/fig_topic_conf.pdf"); plt.close(fig)
print("extra figures written")

# ---------- Train / validation / gold macro-F1 ----------
tv = pd.read_csv("data/train_vs_val.csv"); t2 = pd.read_csv("data/table2_main_results.csv")
rows = []
for _, r in tv.iterrows():
    gold = t2[(t2["task"] == r["task"]) & (t2["model"] == r["model"])]["macro_f1"].iloc[0]
    rows.append((r["task"], r["model"], r["train_macro_f1"], r["val_macro_f1"], gold))
fig, ax = plt.subplots(figsize=(COL, 1.6))
labels_ = [f"{'type' if t == 'manipulation' else 'topic'}\n{'LR' if m == 'tfidf_lr' else 'SVM'}" for t, m, *_ in rows]
x = np.arange(len(rows)); w = 0.26
for k, (lab, colr) in enumerate([("train (weak)", "#d0d0d0"), ("validation (weak)", GREY), ("gold test", ACCENT)]):
    vals = [r[2 + k] for r in rows]
    ax.bar(x + (k - 1) * w, vals, width=w, color=colr, label=lab, linewidth=0)
    for xi, v in zip(x, vals):
        ax.text(xi + (k - 1) * w, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.6)
ax.set_xticks(x); ax.set_xticklabels(labels_); ax.set_ylim(0, 1.12); ax.set_ylabel("macro-F1")
ax.legend(frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.savefig("fig/fig_trainval.pdf"); plt.close(fig)
print("trainval written")


# ================= Extension analyses (notebooks 06-12; numbers in data/ext_results.json) =================
X = json.load(open("data/ext_results.json"))

# ---------- Forest plot: ITS jump at Dec 2022 by outcome and with each fact-checker left out ----------
rows = []
for r in X["its_leave_one_out"]:
    lab = "AI-generated (all sites)" if r["left_out"] == "none" else "AI-gen., without " + names[r["left_out"]]
    rows.append((lab, r["jump"], r["jlo"], r["jhi"], r["pj"], ACCENT))
pretty = {"edited": "Edited", "fabricated": "Fabricated", "out_of_context": "Out-of-context",
          "satire": "Satire", "other": "Other"}
for r in X["its_placebo"]:
    if r["outcome"] != "ai_generated":
        rows.append((pretty[r["outcome"]] + " (placebo)", r["jump"], r["jlo"], r["jhi"], r["pj"], GREY))
fig, ax = plt.subplots(figsize=(COL, 2.15))
ypos = np.arange(len(rows))[::-1].astype(float)
ypos[5:] -= 0.6                                    # gap between the AI rows and the placebo rows
for yy, (lab, est, lo, hi, p, c) in zip(ypos, rows):
    ax.plot([lo, hi], [yy, yy], color=c, lw=1.1)
    ax.plot(est, yy, "o", color=c, ms=3.6 if c == ACCENT else 3.2)
    ax.text(260, yy, f"{est:.1f}", va="center", ha="right", fontsize=6.5, color=DARK)
ax.axvline(1, color=DARK, lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_xlim(0.4, 300)
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
ax.set_yticks(ypos); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("Odds ratio of the jump at ChatGPT's release (95% CI, log scale)")
ax.tick_params(axis="y", length=0)
fig.savefig("fig/fig_ext_its.pdf"); plt.close(fig)

# ---------- AI share by language (a) and profile of AI vs other fakes, 2023+ (b) ----------
bl = pd.DataFrame(X["ai_by_lang"], columns=["lang", "year", "n", "k", "share", "lo", "hi"])
prof = X["ai_profile_2023plus"]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1, 1.35]})
for lang, colr, mk, lab in [("en", ACCENT, "o", "English sites (3 fact-checkers)"), ("hi", "#c0504d", "s", "Hindi site (Alt News Hindi)")]:
    d = bl[bl["lang"] == lang]
    a.fill_between(d["year"], d["lo"], d["hi"], color=colr, alpha=0.15, lw=0)
    a.plot(d["year"], d["share"], "-" + mk, color=colr, ms=2.6, lw=1.0, label=lab)
a.axvline(2022.92, color=DARK, lw=0.6, ls="--")
a.text(2022.75, 8.5, "ChatGPT\nrelease", ha="right", fontsize=6.5, color=DARK)
a.set_xticks(range(2017, 2027)); a.set_xticklabels([str(v)[2:] if v != 2026 else "26*" for v in range(2017, 2027)])
a.set_ylabel("AI-generated share (%)"); a.set_ylim(0, 19); a.legend(frameon=False, loc="upper left")
a.set_title("(a) AI-generated share by site language", loc="left")
items = [("Format", "media_type", [("video", "video"), ("image", "image"), ("text", "text")]),
         ("Topic", "topic", [("international", "international"), ("politics", "politics"), ("communal", "communal"),
                             ("entertainment_sports", "entertainment/sports"), ("scam_finance", "scam/finance"), ("health", "health")]),
         ("Platform named", "platform", [("x_twitter", "X/Twitter"), ("facebook", "Facebook"), ("whatsapp", "WhatsApp")])]
labels, ai_v, ot_v, pos, p0, grp = [], [], [], [], 0.0, []
for gname, key, cats in items:
    grp.append((gname, p0 + 0.05)); p0 += 0.95
    for k, lab in cats:
        labels.append(lab); ai_v.append(prof[key][k][0]); ot_v.append(prof[key][k][1]); pos.append(p0); p0 += 1
    p0 += 0.1
pos = -np.array(pos); h = 0.38
b.barh(pos + h / 2, ai_v, height=h, color=ACCENT, label=f"AI-generated (n={prof['n_ai']:,})")
b.barh(pos - h / 2, ot_v, height=h, color=GREY, label=f"other fakes (n={prof['n_other']:,})")
for yy, v, o in zip(pos, ai_v, ot_v):
    b.text(max(v, o) + 0.8, yy, f"{v:.0f} vs {o:.0f}", va="center", fontsize=5.6, color=DARK)
b.set_yticks(pos); b.set_yticklabels(labels); b.tick_params(axis="y", length=0)
for gname, gp in grp:
    b.text(-1.5, -gp, gname, ha="right", va="center", fontsize=6.5, style="italic", fontweight="bold", color=DARK)
b.set_xlim(0, 70); b.set_xlabel("% of fact-checks in group (2023--2026)")
b.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.5))
b.set_title("(b) AI-generated vs. other fakes, 2023--2026", loc="left")
fig.tight_layout(w_pad=1.2)
fig.savefig("fig/fig_ext_profile.pdf"); plt.close(fig)
print("extension figures written")
