"""Selective, task-driven EDA for RETECO (Track 2 / sub-track 2a and Track 1 / 1a).

Every computed feature answers a question that matters for retrieval:

  Dataset checks    sizes, imbalance, empty/duplicate/short items, missing gold,
                    train/dev query overlap (leakage)
  Track 2
    F1 length       how long are turns, histories and documents? (encoder truncation, BM25 b)
    F2 overlap      how many query terms appear in the gold passages, with and
                    without history? (why BM25 jumps from ~0.18 to ~0.44)
    F3 discourse    how often do later turns depend on earlier ones? (anaphora, ellipsis)
    F4 gold sets    how many gold passages per turn, and do consecutive turns
                    share evidence?
  Track 1
    F5 query noise  HTML/URLs and long post bodies in queries
    F6 temporal     how often are explicit time expressions present?
    F7 alignment    do gold passages mention the query's years more often than
                    random passages do? (temporal features for the classical model)
    F2 overlap      lexical overlap of query with gold vs random passages

Outputs: eda_figures.pdf (all figures, one PDF, no captions), eda_stats.json,
eda_topics_track{1,2}.csv and eda_macros.tex (numbers for the LaTeX report).

Usage:
    python -m src.eda --data reteco_data --out outputs/eda --tracks 2 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from . import plotstyle as ps
from .data import (NO_HISTORY, domain_dir, list_domains, load_corpus,
                   load_topics, read_jsonl)
from .text_utils import (content_set, discourse_profile, has_html, has_url,
                         overlap_ratio, raw_tokens, strip_html, temporal_profile,
                         year_match, year_set)

BRIGHT = {"biology", "earth_science", "economics", "psychology", "robotics",
          "sustainable_living"}
WORDS_PER_512_TOKENS = 380  # ~1.35 WordPiece tokens per English word


def norm_text(t: str) -> str:
    return " ".join((t or "").lower().split())


def md5(t: str) -> str:
    return hashlib.md5(norm_text(t).encode()).hexdigest()


# ----------------------------------------------------------- corpus checks --
def corpus_checks(ids, texts, rng, sample_docs, n_neg):
    n = len(ids)
    hashes = Counter(md5(t) for t in texts)
    dup_docs = sum(c - 1 for c in hashes.values() if c > 1)
    empty = sum(1 for t in texts if not t.strip())
    idx = rng.sample(range(n), min(n, sample_docs))
    lens = [len(raw_tokens(texts[i])) for i in idx]
    short = sum(1 for x in lens if x < 10) / max(1, len(lens))
    long_ = sum(1 for x in lens if x > 2000) / max(1, len(lens))
    neg_idx = rng.sample(range(n), min(n, n_neg))
    neg_sets = [content_set(texts[i]) for i in neg_idx]
    neg_years = [year_set(texts[i]) for i in neg_idx]
    return {"n_docs": n, "dup_docs": dup_docs, "empty_docs": empty,
            "short_frac": short, "long_frac": long_, "len_sample": lens,
            "neg_sets": neg_sets, "neg_years": neg_years}


# ------------------------------------------------------------------ Track 2 --
def eda_track2(data, splits, rng, sample_docs, n_neg):
    rows, dstats = [], {}
    for dom in list_domains(data, 2):
        ids, texts = load_corpus(domain_dir(data, 2, dom))
        pos = {d: i for i, d in enumerate(ids)}
        cc = corpus_checks(ids, texts, rng, sample_docs, n_neg)
        neg = cc.pop("neg_sets"); cc.pop("neg_years")
        dstats[dom] = cc
        qtexts = defaultdict(set)
        for sp in splits:
            topics = load_topics(data, 2, dom, sp)
            conv_turns = Counter(t.conv_id for t in topics)
            prev_gold = {}
            for t in topics:
                gold_idx = [pos[g] for g in t.gold if g in pos]
                missing = len(t.gold) - len(gold_idx)
                gsets = [content_set(texts[i]) for i in gold_idx]
                q = content_set(t.query)
                qh = content_set(t.text("history"))
                qp = content_set(t.text("prev_queries"))
                hist = t.history if t.history and t.history != NO_HISTORY else ""
                negs = rng.sample(neg, min(20, len(neg)))
                prev = prev_gold.get(t.conv_id)
                cur = set(t.gold)
                jac = (len(prev & cur) / len(prev | cur)) if prev else np.nan
                prev_gold[t.conv_id] = cur
                dp = discourse_profile(t.query)
                qtexts[sp].add(norm_text(t.query))
                rows.append({
                    "split": sp, "domain": dom,
                    "source": "BRIGHT" if dom in BRIGHT else "StackExchange",
                    "qid": t.qid, "conv_id": t.conv_id, "turn_id": t.turn_id,
                    "n_turns_conv": conv_turns[t.conv_id],
                    "n_gold": len(t.gold), "missing_gold": missing,
                    "q_tokens": dp["n_tokens"], "hist_tokens": len(raw_tokens(hist)),
                    "has_anaphora": dp["has_anaphora"],
                    "ellipsis_opener": dp["ellipsis_opener"],
                    "overlap_cur": np.mean([overlap_ratio(q, g) for g in gsets]) if gsets else np.nan,
                    "overlap_hist": np.mean([overlap_ratio(qh, g) for g in gsets]) if gsets else np.nan,
                    "overlap_prevq": np.mean([overlap_ratio(qp, g) for g in gsets]) if gsets else np.nan,
                    "overlap_rand": np.mean([overlap_ratio(q, s) for s in negs]) if negs else np.nan,
                    "match_cur": np.mean([len(q & g) for g in gsets]) if gsets else np.nan,
                    "match_hist": np.mean([len(qh & g) for g in gsets]) if gsets else np.nan,
                    "match_prevq": np.mean([len(qp & g) for g in gsets]) if gsets else np.nan,
                    "match_rand": np.mean([len(q & s) for s in negs]) if negs else np.nan,
                    "match_hist_rand": np.mean([len(qh & s) for s in negs]) if negs else np.nan,
                    "gold_len": np.mean([len(raw_tokens(texts[i])) for i in gold_idx]) if gold_idx else np.nan,
                    "jaccard_prev_gold": jac,
                    "empty_query": int(not t.query.strip()),
                })
        dstats[dom]["train_dev_query_overlap"] = len(qtexts.get("train", set()) & qtexts.get("dev", set()))
    return pd.DataFrame(rows), dstats


# ------------------------------------------------------------------ Track 1 --
def eda_track1(data, splits, rng, sample_docs, n_neg):
    rows, dstats = [], {}
    for dom in list_domains(data, 1):
        ddir = domain_dir(data, 1, dom)
        ids, texts = load_corpus(ddir)
        pos = {d: i for i, d in enumerate(ids)}
        cc = corpus_checks(ids, texts, rng, sample_docs, n_neg)
        neg = cc.pop("neg_sets"); neg_years = cc.pop("neg_years")
        dstats[dom] = cc
        qtexts = defaultdict(set)
        for sp in splits:
            steps = {r["id"]: r.get("steps", []) for r in
                     read_jsonl(os.path.join(ddir, f"steps_{sp}.jsonl"))}
            for t in load_topics(data, 1, dom, sp):
                clean = strip_html(t.query)
                title = t.query.split("\n", 1)[0]
                tp = temporal_profile(clean)
                qy = year_set(clean)
                gold_idx = [pos[g] for g in t.gold if g in pos]
                gy = [year_set(texts[i]) for i in gold_idx]
                gsets = [content_set(texts[i]) for i in gold_idx]
                q = content_set(clean)
                k = rng.sample(range(len(neg)), min(30, len(neg)))
                st = steps.get(t.qid, [])
                qtexts[sp].add(norm_text(clean))
                rows.append({
                    "split": sp, "domain": dom, "qid": t.qid,
                    "n_gold": len(t.gold), "missing_gold": len(t.gold) - len(gold_idx),
                    "q_tokens_raw": len(raw_tokens(t.query)),
                    "q_tokens_clean": len(raw_tokens(clean)),
                    "title_tokens": len(raw_tokens(strip_html(title))),
                    "has_html": int(has_html(t.query)), "has_url": int(has_url(t.query)),
                    **{f"q_{a}": b for a, b in tp.items()},
                    "gold_has_year": np.mean([bool(y) for y in gy]) if gy else np.nan,
                    "rand_has_year": np.mean([bool(neg_years[i]) for i in k]) if k else np.nan,
                    "gold_year_match": np.mean([year_match(qy, y) for y in gy]) if (gy and qy) else np.nan,
                    "rand_year_match": np.mean([year_match(qy, neg_years[i]) for i in k]) if (k and qy) else np.nan,
                    "gold_year_match2": np.mean([year_match(qy, y, 2) for y in gy]) if (gy and qy) else np.nan,
                    "rand_year_match2": np.mean([year_match(qy, neg_years[i], 2) for i in k]) if (k and qy) else np.nan,
                    "overlap_cur": np.mean([overlap_ratio(q, g) for g in gsets]) if gsets else np.nan,
                    "overlap_rand": np.mean([overlap_ratio(q, neg[i]) for i in k]) if k else np.nan,
                    "gold_len": np.mean([len(raw_tokens(texts[i])) for i in gold_idx]) if gold_idx else np.nan,
                    "n_steps": len(st),
                    "step_gold_mean": np.mean([len(s.get("gold_ids", [])) for s in st]) if st else np.nan,
                    "empty_query": int(not t.query.strip()),
                    "query_years": ";".join(str(y) for y in sorted(qy)),
                })
        dstats[dom]["train_dev_query_overlap"] = len(qtexts.get("train", set()) & qtexts.get("dev", set()))
    return pd.DataFrame(rows), dstats


# ------------------------------------------------------------------ figures --
def _ci(x):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) < 2:
        return (x.mean() if len(x) else np.nan), 0.0
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def depth_label(t):
    return f"T{t}" if t < 5 else "T5+"


DEPTHS = ["T1", "T2", "T3", "T4", "T5+"]


def figs_track2(pdf, df, dstats):
    tr = df
    tr = tr.assign(depth=tr.turn_id.map(depth_label))

    # 1. turns per domain
    cnt = tr.groupby(["domain", "split"]).size().unstack(fill_value=0)
    cnt = cnt.loc[cnt.sum(axis=1).sort_values().index]
    fig, ax = ps.new("Track 2: Target Turns per Domain and Split", "Number of target turns", "Domain")
    left = np.zeros(len(cnt))
    for sp, col in (("train", ps.C1), ("dev", ps.C2)):
        if sp in cnt:
            ax.barh(cnt.index, cnt[sp], left=left, color=col, label=sp, height=0.7,
                    edgecolor=ps.SURFACE, linewidth=1)
            left += cnt[sp].values
    ax.legend(title="Split", loc="lower right"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 2. document length by domain
    doms = sorted(dstats, key=lambda d: np.median(dstats[d]["len_sample"] or [0]))
    fig, ax = ps.new("Track 2: Corpus Passage Length by Domain (random sample)",
                     "Passage length (word tokens, log scale)", "Domain")
    ax.boxplot([dstats[d]["len_sample"] or [0] for d in doms], orientation="horizontal", tick_labels=doms,
               showfliers=False, widths=0.6, patch_artist=True,
               boxprops=dict(facecolor="#dbe8f7", edgecolor=ps.C1),
               medianprops=dict(color=ps.C1, linewidth=2),
               whiskerprops=dict(color=ps.INK2), capprops=dict(color=ps.INK2))
    ax.set_xscale("log"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 3. gold vs corpus length
    med_c = {d: np.median(dstats[d]["len_sample"] or [np.nan]) for d in dstats}
    med_g = tr.groupby("domain").gold_len.median()
    doms = sorted(med_c, key=med_c.get)
    fig, ax = ps.new("Track 2: Median Length of Gold vs. Random Corpus Passages",
                     "Median passage length (word tokens)", "Domain")
    y = np.arange(len(doms))
    ax.hlines(y, [min(med_c[d], med_g.get(d, np.nan)) for d in doms],
              [max(med_c[d], med_g.get(d, np.nan)) for d in doms], color=ps.GRID, linewidth=2)
    ax.plot([med_c[d] for d in doms], y, "o", color=ps.C1, label="Random corpus passage", ms=8)
    ax.plot([med_g.get(d, np.nan) for d in doms], y, "o", color=ps.C2, label="Gold passage", ms=8)
    ax.set_yticks(y, doms); ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 4. query length by depth
    present = [d for d in DEPTHS if d in set(tr.depth)]
    fig, ax = ps.new("Track 2: Current-Turn Query Length by Turn Position",
                     "Turn position in conversation", "Query length (word tokens)")
    ax.boxplot([tr[tr.depth == d].q_tokens for d in present], tick_labels=present,
               showfliers=False, widths=0.55, patch_artist=True,
               boxprops=dict(facecolor="#dbe8f7", edgecolor=ps.C1),
               medianprops=dict(color=ps.C1, linewidth=2))
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 5. history length by depth
    fig, ax = ps.new("Track 2: Conversation History Length by Turn Position",
                     "Turn position in conversation", "History length (word tokens)")
    ax.boxplot([tr[tr.depth == d].hist_tokens for d in present], tick_labels=present,
               showfliers=False, widths=0.55, patch_artist=True,
               boxprops=dict(facecolor="#fde3d6", edgecolor=ps.C2),
               medianprops=dict(color=ps.C2, linewidth=2))
    ax.axhline(WORDS_PER_512_TOKENS, color=ps.INK2, linestyle="--", linewidth=1)
    ax.text(0.55, WORDS_PER_512_TOKENS * 1.03, "about 512 subword tokens", color=ps.INK2, fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 6a. query-term coverage, current turn
    x = np.arange(len(present))
    fig, ax = ps.new("Track 2: Share of Current-Turn Query Terms Found in Passages",
                     "Turn position in conversation", "Mean share of query terms in passage")
    for col, name, c, mk, ls in (("overlap_cur", "Gold passage", ps.C2, "o", "-"),
                                 ("overlap_rand", "Random corpus passage", ps.C1, "x", "--")):
        m = [_ci(tr[tr.depth == d][col]) for d in present]
        ax.errorbar(x, [a for a, _ in m], yerr=[b for _, b in m], marker=mk, color=c,
                    label=name, capsize=3, linewidth=2, linestyle=ls)
    ax.set_xticks(x, present); ax.set_ylim(0, 1); ax.legend(loc="upper right")
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 6b. matched distinct terms with gold, by query representation
    fig, ax = ps.new("Track 2: Distinct Terms Shared with Gold Passages, by Query Representation",
                     "Turn position in conversation", "Mean distinct content terms shared")
    for col, name, c, mk, ls in (("match_hist", "Current turn + full history", ps.C2, "s", "-"),
                                 ("match_prevq", "Current turn + previous user turns", ps.C3, "^", "-"),
                                 ("match_cur", "Current turn only", ps.C1, "o", "-"),
                                 ("match_hist_rand", "Turn + history vs. random passage", ps.INK2, "x", "--")):
        m = [_ci(tr[tr.depth == d][col]) for d in present]
        ax.errorbar(x, [a for a, _ in m], yerr=[b for _, b in m], marker=mk, color=c,
                    label=name, capsize=3, linewidth=2, linestyle=ls)
    ax.set_xticks(x, present); ax.set_ylim(bottom=0); ax.legend(loc="upper left")
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 7. discourse cues by depth
    fig, ax = ps.new("Track 2: Discourse-Dependency Cues by Turn Position",
                     "Turn position in conversation", "Share of target turns (%)")
    w = 0.38
    a = [100 * tr[tr.depth == d].has_anaphora.mean() for d in present]
    e = [100 * tr[tr.depth == d].ellipsis_opener.mean() for d in present]
    ax.bar(x - w / 2 - 0.01, a, w, color=ps.C1, label="Contains anaphoric pronoun/demonstrative")
    ax.bar(x + w / 2 + 0.01, e, w, color=ps.C2, label="Starts with ellipsis/continuation opener")
    ax.set_xticks(x, present); ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 8. gold per turn
    fig, ax = ps.new("Track 2: Number of Gold Passages per Target Turn",
                     "Gold passages per turn", "Number of target turns")
    vc = tr.n_gold.value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=ps.C1, width=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 9. jaccard consecutive turns
    j = tr.jaccard_prev_gold.dropna()
    fig, ax = ps.new("Track 2: Gold-Set Overlap Between Consecutive Turns",
                     "Jaccard similarity of gold sets (turn t vs. turn t-1)", "Number of target turns")
    ax.hist(j, bins=np.linspace(0, 1, 11), color=ps.C3, edgecolor=ps.SURFACE, linewidth=1.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)


def figs_track1(pdf, df, dstats):
    # 10. queries per domain
    cnt = df.groupby(["domain", "split"]).size().unstack(fill_value=0)
    cnt = cnt.loc[cnt.sum(axis=1).sort_values().index]
    fig, ax = ps.new("Track 1: Temporal Queries per Domain and Split", "Number of queries (log scale)", "Domain")
    left = np.zeros(len(cnt))
    for sp, col in (("train", ps.C1), ("dev", ps.C2)):
        if sp in cnt:
            ax.barh(cnt.index, cnt[sp], left=left, color=col, label=sp, height=0.7,
                    edgecolor=ps.SURFACE, linewidth=1)
            left += cnt[sp].values
    ax.set_xscale("log")
    ax.legend(title="Split", loc="lower right"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 11. query length raw vs title
    fig, ax = ps.new("Track 1: Query Length, Title vs. Full Post Body",
                     "Query length (word tokens, log scale)", "Number of queries")
    bins = np.logspace(0, np.log10(max(10, df.q_tokens_raw.max() + 1)), 30)
    ax.hist(df.title_tokens.clip(lower=1), bins=bins, color=ps.C1, alpha=0.85, label="Title line only")
    ax.hist(df.q_tokens_clean.clip(lower=1), bins=bins, color=ps.C2, alpha=0.6,
            label="Full query after HTML removal")
    ax.set_xscale("log"); ax.legend(loc="upper right")
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 12. temporal expression prevalence
    cats = [("q_has_year", "Explicit year"), ("q_has_month_date", "Month + day/year"),
            ("q_has_decade", "Decade (e.g. 1990s)"), ("q_has_century", "Century"),
            ("q_n_signal_words", "Temporal signal word")]
    vals = [100 * (df[c] > 0).mean() for c, _ in cats]
    fig, ax = ps.new("Track 1: Temporal Expressions in Queries",
                     "Share of queries containing the expression (%)", "Expression type")
    ax.barh([n for _, n in cats][::-1], vals[::-1], color=ps.C1, height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", color=ps.INK2, fontsize=9)
    ax.set_xlim(0, 110); ax.grid(axis="y", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 13. year distribution
    ys = [int(y) for s in df.query_years if s for y in s.split(";")]
    fig, ax = ps.new("Track 1: Years Mentioned in Queries",
                     "Year mentioned in query", "Number of mentions")
    if ys:
        ax.hist(ys, bins=range(min(ys) - min(ys) % 10, max(ys) + 11, 10), color=ps.C1,
                edgecolor=ps.SURFACE, linewidth=1)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 14. year alignment
    sub = df[df.q_has_year == 1]
    groups = [("Passage contains any year", "gold_has_year", "rand_has_year"),
              ("Shares an exact query year", "gold_year_match", "rand_year_match"),
              ("Year within 2 of a query year", "gold_year_match2", "rand_year_match2")]
    fig, ax = ps.new("Track 1: Year Alignment of Gold vs. Random Passages (queries with a year)",
                     "", "Share of passages (%)")
    x = np.arange(len(groups)); w = 0.38
    ax.bar(x - w / 2 - 0.01, [100 * sub[g].mean() for _, g, _ in groups], w, color=ps.C2, label="Gold passages")
    ax.bar(x + w / 2 + 0.01, [100 * sub[r].mean() for _, _, r in groups], w, color=ps.C1, label="Random corpus passages")
    ax.set_xticks(x, [n for n, _, _ in groups]); ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 15. overlap by domain
    g = df.groupby("domain")[["overlap_cur", "overlap_rand"]].mean().sort_values("overlap_cur")
    fig, ax = ps.new("Track 1: Query-Term Coverage of Gold vs. Random Passages by Domain",
                     "Mean share of query terms found in passage", "Domain")
    y = np.arange(len(g))
    ax.hlines(y, g.overlap_rand, g.overlap_cur, color=ps.GRID, linewidth=2)
    ax.plot(g.overlap_rand, y, "o", color=ps.C1, ms=8, label="Random passage")
    ax.plot(g.overlap_cur, y, "o", color=ps.C2, ms=8, label="Gold passage")
    ax.set_yticks(y, g.index); ax.set_xlim(0, 1); ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)

    # 16. steps per query
    fig, ax = ps.new("Track 1: Decomposed Retrieval Steps per Query",
                     "Number of steps", "Number of queries")
    vc = df.n_steps.value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=ps.C3, width=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(axis="x", visible=False)
    fig.tight_layout(); pdf.savefig(fig); ps.plt.close(fig)


# ------------------------------------------------------------------ summary --
def summarise(df2, ds2, df1, ds1):
    S = {}
    if df2 is not None and len(df2):
        d = df2.assign(depth=df2.turn_id.map(depth_label))
        first, later = d[d.turn_id == 1], d[d.turn_id > 1]
        S["t2"] = {
            "n_turns": int(len(d)), "n_convs": int((d.domain + "/" + d.conv_id.astype(str)).nunique()),  # ids repeat across domains
            "n_docs": int(sum(v["n_docs"] for v in ds2.values())),
            "dup_docs": int(sum(v["dup_docs"] for v in ds2.values())),
            "empty_docs": int(sum(v["empty_docs"] for v in ds2.values())),
            "empty_queries": int(d.empty_query.sum()),
            "missing_gold": int(d.missing_gold.sum()),
            "train_dev_overlap": int(sum(v["train_dev_query_overlap"] for v in ds2.values())),
            "turns_max_domain": d.domain.value_counts().idxmax(),
            "turns_max": int(d.domain.value_counts().max()),
            "turns_min_domain": d.domain.value_counts().idxmin(),
            "turns_min": int(d.domain.value_counts().min()),
            "gold_mean": float(d.n_gold.mean()), "gold_median": float(d.n_gold.median()),
            "q_len_median": float(d.q_tokens.median()),
            "hist_len_median_t3": float(d[d.turn_id == 3].hist_tokens.median()) if (d.turn_id == 3).any() else float("nan"),
            "hist_over_limit_pct": float(100 * (d.hist_tokens > WORDS_PER_512_TOKENS).mean()),
            "overlap_cur_t1": float(first.overlap_cur.mean()),
            "overlap_cur_later": float(later.overlap_cur.mean()),
            "overlap_hist_later": float(later.overlap_hist.mean()),
            "overlap_prevq_later": float(later.overlap_prevq.mean()),
            "overlap_rand": float(d.overlap_rand.mean()),
            "match_cur_later": float(later.match_cur.mean()),
            "match_prevq_later": float(later.match_prevq.mean()),
            "match_hist_later": float(later.match_hist.mean()),
            "match_hist_rand_later": float(later.match_hist_rand.mean()),
            "match_cur_tone": float(first.match_cur.mean()),
            "anaphora_t1_pct": float(100 * first.has_anaphora.mean()),
            "anaphora_later_pct": float(100 * later.has_anaphora.mean()),
            "ellipsis_t1_pct": float(100 * first.ellipsis_opener.mean()),
            "ellipsis_later_pct": float(100 * later.ellipsis_opener.mean()),
            "jaccard_mean": float(d.jaccard_prev_gold.mean()),
            "jaccard_zero_pct": float(100 * (d.jaccard_prev_gold.dropna() == 0).mean()),
            "gold_len_median": float(d.gold_len.median()),
            "corpus_len_median": float(np.median([x for v in ds2.values() for x in v["len_sample"]])),
        }
    if df1 is not None and len(df1):
        S["t1"] = {
            "n_queries": int(len(df1)),
            "n_docs": int(sum(v["n_docs"] for v in ds1.values())),
            "dup_docs": int(sum(v["dup_docs"] for v in ds1.values())),
            "empty_docs": int(sum(v["empty_docs"] for v in ds1.values())),
            "missing_gold": int(df1.missing_gold.sum()),
            "train_dev_overlap": int(sum(v["train_dev_query_overlap"] for v in ds1.values())),
            "html_pct": float(100 * df1.has_html.mean()),
            "url_pct": float(100 * df1.has_url.mean()),
            "q_len_median": float(df1.q_tokens_clean.median()),
            "title_len_median": float(df1.title_tokens.median()),
            "q_over_limit_pct": float(100 * (df1.q_tokens_clean > WORDS_PER_512_TOKENS).mean()),
            "year_pct": float(100 * df1.q_has_year.mean()),
            "signal_pct": float(100 * (df1.q_n_signal_words > 0).mean()),
            "any_temporal_pct": float(100 * ((df1.q_has_year + df1.q_has_decade + df1.q_has_century
                                              + df1.q_has_month_date + (df1.q_n_signal_words > 0)) > 0).mean()),
            "gold_year_match": float(df1.gold_year_match.mean()),
            "rand_year_match": float(df1.rand_year_match.mean()),
            "gold_has_year": float(df1.gold_has_year.mean()),
            "rand_has_year": float(df1.rand_has_year.mean()),
            "overlap_cur": float(df1.overlap_cur.mean()),
            "overlap_rand": float(df1.overlap_rand.mean()),
            "steps_mean": float(df1.n_steps.mean()),
            "gold_mean": float(df1.n_gold.mean()),
            "q_max_domain": df1.domain.value_counts().idxmax(),
            "q_max": int(df1.domain.value_counts().max()),
            "q_min_domain": df1.domain.value_counts().idxmin(),
            "q_min": int(df1.domain.value_counts().min()),
        }
    return S


def to_macros(S: dict) -> str:
    """\\newcommand{\\edaTtwoOverlapCurTone}{0.42} style macros for the report."""
    def camel(s):
        return "".join(p.capitalize() for p in s.replace("pct", "Pct").split("_"))
    digit = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
             "6": "six", "7": "seven", "8": "eight", "9": "nine"}
    lines = ["% Auto-generated by src/eda.py -- do not edit by hand."]
    for tr, vals in S.items():
        for k, v in vals.items():
            name = "eda" + ("Ttwo" if tr == "t2" else "Tone") + camel(k)
            name = "".join(digit.get(ch, ch) for ch in name)
            if isinstance(v, float):
                txt = "--" if np.isnan(v) else (f"{v:.1f}" if ("pct" in k or "len" in k or v > 5)
                                                else f"{v:.2f}")
            elif isinstance(v, int):
                txt = f"{v:,}".replace(",", "{,}")
            else:
                txt = str(v).replace("_", r"\_")
            lines.append(f"\\newcommand{{\\{name}}}{{{txt}}}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/eda")
    ap.add_argument("--tracks", nargs="+", type=int, default=[2, 1])
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--sample-docs", type=int, default=20000,
                    help="docs per domain sampled for length statistics")
    ap.add_argument("--n-neg", type=int, default=2000,
                    help="random passages per domain used as overlap/year controls")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    ps.apply()
    df1 = ds1 = df2 = ds2 = None
    with PdfPages(os.path.join(a.out, "eda_figures.pdf")) as pdf:
        if 2 in a.tracks:
            print("Track 2 EDA ...", flush=True)
            df2, ds2 = eda_track2(a.data, a.splits, rng, a.sample_docs, a.n_neg)
            df2.to_csv(os.path.join(a.out, "eda_topics_track2.csv"), index=False)
            figs_track2(pdf, df2, ds2)
        if 1 in a.tracks:
            print("Track 1 EDA ...", flush=True)
            df1, ds1 = eda_track1(a.data, a.splits, rng, a.sample_docs, a.n_neg)
            df1.to_csv(os.path.join(a.out, "eda_topics_track1.csv"), index=False)
            figs_track1(pdf, df1, ds1)
    S = summarise(df2, ds2, df1, ds1)
    per_dom = {f"t{t}": {d: {k: v for k, v in s.items() if k != "len_sample"} |
                         {"len_median": float(np.median(s["len_sample"])) if s["len_sample"] else None}
                         for d, s in (ds or {}).items()}
               for t, ds in ((2, ds2), (1, ds1)) if ds}
    with open(os.path.join(a.out, "eda_stats.json"), "w") as f:
        json.dump({"summary": S, "per_domain": per_dom}, f, indent=1, default=float)
    with open(os.path.join(a.out, "eda_macros.tex"), "w") as f:
        f.write(to_macros(S))
    print(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    main()
