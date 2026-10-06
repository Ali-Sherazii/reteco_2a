"""Doc-id leak probe for sub-track 2a (added in v2).

Finding from run 1 (5 Oct 2026): in the five StackExchange domains (drones, hardware,
law, medicalsciences, politics) passage ids embed the conversation id, e.g.
    conversation ex_3025  ->  drones_ex_3025_doc_1, drones_ex_3025_google_neg_0, Drones_ex_3025_neg_4
The conversation's own `_doc_N` passages (about 5) contained ALL of a turn's gold passages
in 95-98% of dev turns (checked against per-topic n_gold, not against the qrels).
In the six BRIGHT domains ids are file paths like `RGB_equivalent_for_smells/Sense_of_smell_4_2.txt`,
where the folder looks like a slug of the source question.

Checked after run 2 (6 Oct 2026): in BRIGHT every turn's gold sits in ONE folder of a few hundred
passages, and the folder name is a slug of the source question (the record's `original_query`).

This script measures both with the gold labels.
  StackExchange  writes the INVALID run `leak_idprior` (never a real system): BM25(+history)
                 re-ordered so that passages whose id matches `<conv_id>_doc_<n>` come first
                 (BM25 order inside each group; passages BM25 did not retrieve follow by id).
  BRIGHT         the run is copied unchanged from BM25(+history). A crude name match (share of
                 slug words found in the text, then number of words; no gold used) recovers the
                 folder only for some domains, and a wrong folder put first ruins the ranking, so
                 the folder effect is reported as statistics instead: how often the gold folder is
                 picked from `original_query` and from the turn text (current turn + history, the
                 official +Hist input), and nDCG@10 of BM25 with the picked folder first and with
                 the gold folder first (upper bound).

Outputs
  runs/t2/leak_idprior/<domain>_<split>.trec
  results/leak_stats.json
  report_generated/leak_macros.tex
Usage
  python -m src.leak_probe --data reteco_data --out outputs
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

from .data import (domain_dir, list_domains, load_corpus, load_topics, read_run,
                   restrict_gold_to_corpus, write_run)
from .metrics import _ranked, ndcg_at_k

_WORD = re.compile(r"[a-z0-9]+")


def words(text):
    return set(_WORD.findall((text or "").lower()))


def prior_run(b, prior):
    """Passages in `prior` first (base order, then unretrieved ones by id), then the rest of `b`.
    v2 fix: unretrieved prior passages used to follow set order, which changes between Python runs."""
    head = sorted(prior, key=lambda d: (-b.get(d, -1e9), d))
    order = head + [d for d in _ranked(b) if d not in prior]
    return {d: float(len(order) - i) for i, d in enumerate(order)}


def best_folder(text_words, slugs):
    """Folder whose slug words are best covered by the text: (share covered, words matched)."""
    def key(f):
        hit = len(slugs[f] & text_words)
        return (hit / len(slugs[f]) if slugs[f] else 0.0, hit, f)
    return max(slugs, key=key) if slugs else None


def id_style(ids):
    se = sum(1 for d in ids[:2000] if re.search(r"_ex_\d+_", d))
    path = sum(1 for d in ids[:2000] if "/" in d)
    return "se" if se > path else ("path" if path else "other")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--base", default="bm25_hist")
    a = ap.parse_args()
    stats = {}
    for dom in list_domains(a.data, 2):
        ids, _ = load_corpus(domain_dir(a.data, 2, dom))
        idset = set(ids)
        style = id_style(ids)
        own_doc = defaultdict(list)   # conv_id -> ids matching <conv>_doc_<n>
        own_any = Counter()           # conv_id -> number of ids carrying the conv id
        if style == "se":
            for d in ids:
                m = re.search(r"_(ex_\d+)_(doc|google_neg|neg)_\d+$", d, flags=re.I)
                if m:
                    own_any[m.group(1)] += 1
                    if m.group(2).lower() == "doc":
                        own_doc[m.group(1)].append(d)
        folder_size = Counter(d.split("/", 1)[0] for d in ids) if style == "path" else Counter()
        folder_docs = defaultdict(set)
        for d in ids if style == "path" else []:
            folder_docs[d.split("/", 1)[0]].add(d)
        slugs = {f: words(f.replace("_", " ")) for f in folder_size}
        S = {"id_style": style, "n_docs": len(ids)}
        for sp in a.splits:
            tps = restrict_gold_to_corpus(load_topics(a.data, 2, dom, sp), idset)
            base_p = os.path.join(a.out, "runs", "t2", a.base, f"{dom}_{sp}.trec")
            base = read_run(base_p) if os.path.exists(base_p) else {}
            run = {}
            if style == "se":
                cover, prec, pool, ndoc = [], [], [], []
                for t in tps:
                    od = set(own_doc.get(t.conv_id, []))
                    g = set(t.gold)
                    cover.append(len(g & od) / len(g))
                    prec.append(len(g & od) / len(od) if od else 0.0)
                    pool.append(own_any.get(t.conv_id, 0)); ndoc.append(len(od))
                    run[t.qid] = prior_run(base.get(t.qid, {}), od)
                S[sp] = {"n_topics": len(tps),
                         "gold_inside_own_doc_ids_pct": round(100 * float(np.mean([c == 1.0 for c in cover])), 1),
                         "gold_coverage_mean": round(float(np.mean(cover)), 3),
                         "own_doc_ids_that_are_gold_mean": round(float(np.mean(prec)), 3),
                         "own_doc_ids_mean": round(float(np.mean(ndoc)), 2),
                         "own_pool_mean": round(float(np.mean(pool)), 1)}
            else:
                with open(os.path.join(domain_dir(a.data, 2, dom), f"benchmark_{sp}.json"), encoding="utf-8") as f:
                    orig = {str(c["id"]): c.get("original_query", "") or "" for c in json.load(f)}
                one_folder, fsize, from_q, from_turn = [], [], [], []
                nd_base, nd_pick, nd_gold = [], [], []
                for t in tps:
                    fs = {d.split("/", 1)[0] for d in t.gold} if style == "path" else set()
                    one_folder.append(len(fs) == 1)
                    if len(fs) == 1:
                        fsize.append(folder_size[next(iter(fs))])
                    b = base.get(t.qid, {})
                    run[t.qid] = b
                    if style != "path":
                        continue
                    fq = best_folder(words(orig.get(t.conv_id, "")), slugs)
                    from_q.append(fq in fs)
                    from_turn.append(best_folder(words(t.text("history")), slugs) in fs)
                    gold_docs = set().union(*(folder_docs[f] for f in fs))
                    nd_base.append(ndcg_at_k(_ranked(b), t.gold, 10))
                    nd_pick.append(ndcg_at_k(_ranked(prior_run(b, folder_docs.get(fq, set()))), t.gold, 10))
                    nd_gold.append(ndcg_at_k(_ranked(prior_run(b, gold_docs)), t.gold, 10))
                pct = lambda xs: round(100 * float(np.mean(xs)), 1) if xs else None
                avg = lambda xs: round(float(np.mean(xs)), 4) if xs else None
                S[sp] = {"n_topics": len(tps), "n_folders": len(folder_size),
                         "gold_in_single_folder_pct": pct(one_folder),
                         "that_folder_size_median": float(np.median(fsize)) if fsize else None,
                         "folder_from_original_query_pct": pct(from_q),
                         "folder_from_turn_text_pct": pct(from_turn),
                         "ndcg10_base": avg(nd_base),
                         "ndcg10_picked_folder_first": avg(nd_pick),
                         "ndcg10_gold_folder_first": avg(nd_gold),
                         "note": "run copied unchanged from " + a.base}
            if base:
                write_run(os.path.join(a.out, "runs", "t2", "leak_idprior", f"{dom}_{sp}.trec"),
                          run, tag="leak_idprior")
        stats[dom] = S
        print(dom, json.dumps(S))
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    json.dump(stats, open(os.path.join(a.out, "results", "leak_stats.json"), "w"), indent=1)
    se = [d for d, v in stats.items() if v["id_style"] == "se" and "dev" in v]
    gen = os.path.join(a.out, "report_generated"); os.makedirs(gen, exist_ok=True)
    with open(os.path.join(gen, "leak_macros.tex"), "w") as f:
        f.write("% Auto-generated by src/leak_probe.py\n")
        if se:
            f.write("\\newcommand{\\leakSeDomains}{%d}\n" % len(se))
            f.write("\\newcommand{\\leakGoldInsideOwnPct}{%.1f}\n" %
                    np.mean([stats[d]["dev"]["gold_inside_own_doc_ids_pct"] for d in se]))
            f.write("\\newcommand{\\leakOwnDocIds}{%.1f}\n" %
                    np.mean([stats[d]["dev"]["own_doc_ids_mean"] for d in se]))
            f.write("\\newcommand{\\leakOwnPool}{%.0f}\n" %
                    np.mean([stats[d]["dev"]["own_pool_mean"] for d in se]))
        br = [d for d, v in stats.items() if v["id_style"] == "path" and "dev" in v]
        if br:
            def dv(k):
                return np.mean([stats[d]["dev"][k] for d in br])
            f.write("\\newcommand{\\leakBrightDomains}{%d}\n" % len(br))
            f.write("\\newcommand{\\leakBrightSingleFolderPct}{%.1f}\n" % dv("gold_in_single_folder_pct"))
            f.write("\\newcommand{\\leakBrightFolders}{%.0f}\n" % dv("n_folders"))
            f.write("\\newcommand{\\leakBrightFolderSize}{%.0f}\n" % dv("that_folder_size_median"))
            f.write("\\newcommand{\\leakBrightFromQueryPct}{%.1f}\n" % dv("folder_from_original_query_pct"))
            f.write("\\newcommand{\\leakBrightFromTurnPct}{%.1f}\n" % dv("folder_from_turn_text_pct"))
            f.write("\\newcommand{\\leakBrightNdcgBase}{%.3f}\n" % dv("ndcg10_base"))
            f.write("\\newcommand{\\leakBrightNdcgPicked}{%.3f}\n" % dv("ndcg10_picked_folder_first"))
            f.write("\\newcommand{\\leakBrightNdcgGold}{%.3f}\n" % dv("ndcg10_gold_folder_first"))
    print("leak probe done:", len(se), "StackExchange domains (own doc ids),", len(br), "BRIGHT domains (folder)")


if __name__ == "__main__":
    main()
