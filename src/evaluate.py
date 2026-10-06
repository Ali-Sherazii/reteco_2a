"""Score every run, break results down, and emit LaTeX tables + macros.

Scoring follows the official protocol: nDCG@10 per topic (trec_eval
semantics, cross-checked against pytrec_eval when installed), averaged within a
domain, then macro-averaged over domains. Recall@100 and MRR are reported as
diagnostics, never for model selection.

Outputs (in --out):
  results/results.json             all aggregates
  results/per_topic_<track>.csv    one row per (system, split, topic)
  report_generated/*.tex           tables + results_macros.tex for the report
  report_figures/*.pdf             depth curve, LTR coefficients

Usage:
  python -m src.evaluate --data reteco_data --out outputs
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from . import plotstyle as ps
from .data import (domain_dir, list_domains, load_corpus, load_topics, read_run,
                   restrict_gold_to_corpus)
from .metrics import (cluster_bootstrap_macro, depth_bucket, macro_by, mean, paired_bootstrap,
                      per_topic, pytrec_ndcg10, split_gap_permutation)
from .text_utils import discourse_profile, strip_html, year_set

SYSTEM_LABEL = {
    "bm25_cur": "BM25 (current turn)", "bm25_hist": "BM25 (+ history)",
    "bm25_prevq": "BM25 (+ previous user turns)", "ltr_lr": "LR re-ranker (features)",
    "dense_cur": "E5 dense (current turn)", "dense_hist": "E5 dense (+ history tail)",
    "hybrid": "Hybrid RRF (BM25 + dense)",
    "ce_rerank": "CE MiniLM-L6 (turn + newest history)",
    "ce_rerank_uq": "CE MiniLM-L6 (turn + earlier questions)",
    "ce_bge": "CE bge-reranker-base (turn + newest history)",
    "ce_bge_uq": "CE bge-reranker-base (turn + earlier questions)",
    "bm25_raw": "BM25 (raw query)", "bm25_clean": "BM25 (HTML removed)",
    "bm25_title": "BM25 (title only)", "dense_clean": "E5 dense (cleaned query)",
    "bm25_step": "BM25 (query + step)", "dense_step": "E5 dense (query + step)",
    "leak_idprior": "INVALID: BM25 (+ history) + doc-id prior (leak probe)",
}
FAMILY = {"bm25_cur": "A", "bm25_hist": "A", "bm25_prevq": "A", "ltr_lr": "A",
          "bm25_raw": "A", "bm25_clean": "A", "bm25_title": "A", "bm25_step": "A",
          "dense_cur": "B", "dense_hist": "B", "dense_clean": "B", "dense_step": "B",
          "hybrid": "B", "ce_rerank": "B", "ce_rerank_uq": "B", "ce_bge": "B", "ce_bge_uq": "B",
          "leak_idprior": "X"}
INVALID = {"leak_idprior"}   # never selected, never bold, never "best"
ORDER = list(SYSTEM_LABEL)
REFERENCE = {2: "bm25_hist", 1: "bm25_raw", "1b": "bm25_step"}
BRIGHT = {"biology", "earth_science", "economics", "psychology", "robotics", "sustainable_living"}
OFFICIAL = {  # organizers' reference BM25 (data v1.1), nDCG@10 macro over domains
    ("2", "bm25_cur"): (0.1837, 0.1827), ("2", "bm25_hist"): (0.4539, 0.4379),
    ("1", "bm25_raw"): (0.1075, 0.1147), ("1b", "bm25_step"): (0.1024, 0.1177),
}


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def f3(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def load_gold(data, track, splits, level="query"):
    """{(domain, split): {qid: topic}} restricted to the corpus."""
    out = {}
    for dom in list_domains(data, track):
        ids, _ = load_corpus(domain_dir(data, track, dom))
        idset = set(ids)
        for sp in splits:
            tps = restrict_gold_to_corpus(load_topics(data, track, dom, sp, level), idset)
            out[(dom, sp)] = {t.qid: t for t in tps}
    return out


def score_track(runs_dir, gold, track_key):
    """Return per-topic dataframe for all systems found under runs_dir."""
    rows, xcheck = [], {}
    for sysdir in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        system = os.path.basename(sysdir)
        if (track_key == "1b") != (system in ("bm25_step", "dense_step")):
            continue
        for (dom, sp), topics in gold.items():
            p = os.path.join(sysdir, f"{dom}_{sp}.trec")
            if not os.path.exists(p):
                continue
            run = read_run(p)
            qrels = {q: dict(t.gold) for q, t in topics.items()}
            pt = per_topic(run, qrels, k_list=(10,), recall_k=(10, 100))
            off = pytrec_ndcg10({q: run[q] for q in qrels if q in run}, qrels)
            if off:
                xcheck[f"{system}/{dom}/{sp}"] = max(abs(off[q] - pt[q]["ndcg@10"]) for q in off)
            for q, m in pt.items():
                t = topics[q]
                rows.append({"system": system, "split": sp, "domain": dom, "qid": q,
                             "turn_id": t.turn_id, **m})
    return pd.DataFrame(rows), xcheck


def aggregate(df):
    """macro over domains of per-domain means, per system/split."""
    res = {}
    for (system, sp), g in df.groupby(["system", "split"]):
        per_dom = g.groupby("domain")[["ndcg@10", "recall@100", "mrr"]].mean()
        res.setdefault(system, {})[sp] = {
            "ndcg10_macro": float(per_dom["ndcg@10"].mean()),
            "recall100_macro": float(per_dom["recall@100"].mean()),
            "mrr_macro": float(per_dom["mrr"].mean()),
            "ndcg10_micro": float(g["ndcg@10"].mean()),
            "per_domain": per_dom["ndcg@10"].round(4).to_dict(),
            "n_topics": int(len(g)),
        }
        # Track 2 sub-averages by source; the two leak types and the cross-encoders differ by source
        br = [d for d in per_dom.index if d in BRIGHT]
        se = [d for d in per_dom.index if d not in BRIGHT]
        if br and se:
            res[system][sp]["ndcg10_macro_bright"] = float(per_dom.loc[br, "ndcg@10"].mean())
            res[system][sp]["ndcg10_macro_se"] = float(per_dom.loc[se, "ndcg@10"].mean())
    return res


# ------------------------------------------------------------------ tables --
def table_main(agg, track_key, caption, label):
    systems = [s for s in ORDER if s in agg]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{adjustbox}{max width=\linewidth}",
             r"\begin{tabular}{llcccc}", r"\toprule",
             r" & System & nDCG@10 (train) & nDCG@10 (dev) & R@100 (dev) & MRR (dev) \\",
             r"\midrule"]
    fam_prev = None
    best_dev = max((agg[s].get("dev", {}).get("ndcg10_macro", -1) for s in systems if s not in INVALID),
                   default=-1)
    for s in systems:
        fam = FAMILY.get(s, "?")
        if fam_prev and fam != fam_prev:
            lines.append(r"\midrule")
        fam_prev = fam
        tr = agg[s].get("train", {}); dv = agg[s].get("dev", {})
        dev_s = f3(dv.get("ndcg10_macro"))
        if dv.get("ndcg10_macro") == best_dev and s not in INVALID:
            dev_s = r"\textbf{" + dev_s + "}"
        lines.append(f"{fam} & {tex_escape(SYSTEM_LABEL.get(s, s))} & {f3(tr.get('ndcg10_macro'))} & "
                     f"{dev_s} & {f3(dv.get('recall100_macro'))} & {f3(dv.get('mrr_macro'))} \\\\")
    ref = [(k[1], v) for k, v in OFFICIAL.items() if k[0] == str(track_key)]
    if ref:
        lines.append(r"\midrule")
        for s, (a, b) in ref:
            lines.append(f"Ref. & {tex_escape(SYSTEM_LABEL.get(s, s))}, organisers' run & "
                         f"{a:.3f} & {b:.3f} & -- & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", f"\\caption{{{caption}}}",
              f"\\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def table_domain(agg, systems, split, caption, label):
    systems = [s for s in systems if s in agg and split in agg[s]]
    doms = sorted({d for s in systems for d in agg[s][split]["per_domain"]})
    col = "l" + "c" * len(systems)
    head = " & ".join(["Domain"] + [tex_escape(SYSTEM_LABEL.get(s, s)) for s in systems])
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\begin{adjustbox}{max width=\textwidth}",
             f"\\begin{{tabular}}{{{col}}}", r"\toprule", head + r" \\", r"\midrule"]
    for d in doms:
        vals = [agg[s][split]["per_domain"].get(d, np.nan) for s in systems]
        best = np.nanmax(vals) if len(vals) else np.nan
        cells = [(r"\textbf{" + f3(v) + "}") if v == best else f3(v) for v in vals]
        lines.append(" & ".join([tex_escape(d)] + cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(" & ".join(["Macro avg."] + [f3(agg[s][split]["ndcg10_macro"]) for s in systems]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", f"\\caption{{{caption}}}",
              f"\\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def table_groups(tab, caption, label, first_col):
    """tab: {group: {system: value}} -> rows = systems, columns = groups."""
    systems = [s for s in ORDER if any(s in v for v in tab.values())]
    groups = list(tab)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{adjustbox}{max width=\linewidth}",
             f"\\begin{{tabular}}{{l{'c' * len(groups)}}}", r"\toprule",
             " & ".join(["System"] + [tex_escape(str(g)) for g in groups]) + r" \\",
             r"\midrule"]
    for s in systems:
        lines.append(" & ".join([tex_escape(SYSTEM_LABEL.get(s, s))] +
                                [f3(tab[g].get(s)) for g in groups]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", f"\\caption{{{caption}}}",
              f"\\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def table_coef(path, caption, label):
    if not os.path.exists(path):
        return ""
    info = json.load(open(path))
    coef = sorted(info["coef_standardised"].items(), key=lambda x: -abs(x[1]))
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lr}", r"\toprule",
             r"Feature & Std.\ coefficient \\", r"\midrule"]
    for k, v in coef:
        lines.append(f"\\texttt{{{tex_escape(k)}}} & {v:+.3f} \\\\")
    lines += [r"\midrule", f"Regularisation $C$ & {info['C']} \\\\",
              f"Train CV nDCG@10 & {info['cv_ndcg10']:.3f} \\\\",
              r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}",
              f"\\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def macro_name(*parts):
    digit = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
             "6": "six", "7": "seven", "8": "eight", "9": "nine"}
    s = "res" + "".join(p.replace("_", " ").title().replace(" ", "") for p in parts)
    return "".join(digit.get(c, c) for c in s if c.isalnum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    a = ap.parse_args()
    res_dir = os.path.join(a.out, "results"); os.makedirs(res_dir, exist_ok=True)
    gen = os.path.join(a.out, "report_generated"); os.makedirs(gen, exist_ok=True)
    figd = os.path.join(a.out, "report_figures"); os.makedirs(figd, exist_ok=True)
    ps.apply()
    allres, macros = {}, ["% Auto-generated by src/evaluate.py -- do not edit by hand."]
    tracks = [t for t in (2, 1) if os.path.isdir(os.path.join(a.out, "runs", f"t{t}"))]

    for track in tracks:
        keys = [track] + (["1b"] if track == 1 and glob.glob(os.path.join(a.out, "runs", "t1", "bm25_step")) else [])
        for key in keys:
            gold = load_gold(a.data, track, a.splits, "step" if key == "1b" else "query")
            df, xcheck = score_track(os.path.join(a.out, "runs", f"t{track}"), gold, key)
            if df.empty:
                continue
            df.to_csv(os.path.join(res_dir, f"per_topic_t{key}.csv"), index=False)
            agg = aggregate(df)
            allres[f"t{key}"] = {"aggregate": agg,
                                 "pytrec_eval_max_abs_diff": max(xcheck.values()) if xcheck else None}

            # significance vs the reference run. v2: keyed by (domain, qid), conversations
            # resampled within domain, macro average (see metrics.cluster_bootstrap_macro)
            ref = REFERENCE.get(key)
            sig = {}
            if ref in agg:
                dv = df[df.split == "dev"]
                for s in agg:
                    if s != ref:
                        b = cluster_bootstrap_macro(dv, s, ref)
                        if b:
                            sig[s] = b
            allres[f"t{key}"]["train_dev_gap"] = {s: split_gap_permutation(df, s) for s in agg}
            allres[f"t{key}"]["bootstrap_vs_" + str(ref)] = sig
            # cross-encoder variants: the one shown in tables/figures is chosen by TRAIN score;
            # each is also compared with its own candidate list (hybrid) on dev
            ces = [s for s in ORDER if s in agg and s.startswith("ce_")]
            ce_best = max(ces, key=lambda s: agg[s].get("train", {}).get("ndcg10_macro", -1)) if ces else None
            allres[f"t{key}"]["ce_selected_by_train"] = ce_best
            ce_sig = {}
            if ces and "hybrid" in agg:
                dv = df[df.split == "dev"]
                ce_sig = {s: b for s in ces if (b := cluster_bootstrap_macro(dv, s, "hybrid"))}
                allres[f"t{key}"]["bootstrap_ce_vs_hybrid"] = ce_sig
            if ce_sig and key in (1, 2):
                lines = [r"\begin{table}[t]", r"\centering", r"\small",
                         r"\begin{adjustbox}{max width=\linewidth}",
                         r"\begin{tabular}{lcccc}", r"\toprule",
                         r"Re-ranker (query) & nDCG@10 (train) & nDCG@10 (dev) & $\Delta$ vs.\ hybrid (dev) & 95\% CI \\",
                         r"\midrule"]
                for s_ in ce_sig:
                    b = ce_sig[s_]
                    mark = r"$^\dagger$" if s_ == ce_best else ""
                    lines.append(f"{tex_escape(SYSTEM_LABEL.get(s_, s_))}{mark} & {f3(agg[s_]['train']['ndcg10_macro'])} & "
                                 f"{f3(agg[s_]['dev']['ndcg10_macro'])} & {b['delta']:+.3f} & "
                                 f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] \\\\")
                lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
                          r"\caption{Cross-encoders re-ranking the top 50 of the hybrid run (frozen, no fine-tuning). "
                          r"$\dagger$: selected by train nDCG@10. $\Delta$: dev difference to the hybrid list, paired "
                          r"bootstrap over whole conversations, macro over domains.}",
                          f"\\label{{tab:ce-t{key}}}", r"\end{table}"]
                with open(os.path.join(gen, f"tab_ce_t{key}.tex"), "w") as f:
                    f.write("\n".join(lines) + "\n")
            if sig and key in (1, 2):
                lines = [r"\begin{table}[t]", r"\centering", r"\small",
                         r"\begin{adjustbox}{max width=\linewidth}",
                         r"\begin{tabular}{lccc}", r"\toprule",
                         r"System & $\Delta$ nDCG@10 & 95\% CI & $P(\Delta\le 0)$ \\", r"\midrule"]
                for s_ in [x for x in ORDER if x in sig]:
                    b = sig[s_]
                    lines.append(f"{tex_escape(SYSTEM_LABEL.get(s_, s_))} & {b['delta']:+.3f} & "
                                 f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] & {b['p_le_zero']:.3f} \\\\")
                lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
                          f"\\caption{{Paired bootstrap on dev (2{{,}}000 resamples of whole conversations, "
                          f"stratified by domain), each system vs.\\ {tex_escape(SYSTEM_LABEL[ref])}. "
                          f"Differences are in macro-averaged nDCG@10, the official aggregate.}}",
                          f"\\label{{tab:sig-t{key}}}", r"\end{table}"]
                with open(os.path.join(gen, f"tab_sig_t{key}.tex"), "w") as f:
                    f.write("\n".join(lines) + "\n")

            for s, v in agg.items():
                for sp, m in v.items():
                    macros.append(f"\\newcommand{{\\{macro_name('t' + str(key), s, sp)}}}{{{m['ndcg10_macro']:.3f}}}")
                    for grp in ("bright", "se"):
                        if f"ndcg10_macro_{grp}" in m:
                            macros.append(f"\\newcommand{{\\{macro_name('t' + str(key), s, sp, grp)}}}"
                                          f"{{{m[f'ndcg10_macro_{grp}']:.3f}}}")
            name = {2: "Track 2 / sub-track 2a", 1: "Track 1 / sub-track 1a", "1b": "Track 1 / sub-track 1b"}[key]
            with open(os.path.join(gen, f"tab_main_t{key}.tex"), "w") as f:
                f.write(table_main(agg, key,
                                   f"{name}: nDCG@10 macro-averaged over domains (official metric). "
                                   "R@100 and MRR are diagnostics. A = classical, B = pretrained.",
                                   f"tab:main-t{key}"))
            if key in (1, 2):
                pick = (["bm25_cur", "bm25_hist", "ltr_lr", "dense_hist", "hybrid", ce_best]
                        if key == 2 else
                        ["bm25_raw", "bm25_clean", "ltr_lr", "dense_clean", "hybrid", ce_best])
                fam_sys = [s for s in pick if s in agg]
                with open(os.path.join(gen, f"tab_domain_t{key}.tex"), "w") as f:
                    f.write(table_domain(agg, fam_sys[:6], "dev",
                                         f"{name}: per-domain dev nDCG@10 (best per row in bold).",
                                         f"tab:domain-t{key}"))

            # breakdowns
            dv = df[df.split == "dev"]
            if key == 2:
                dv = dv.assign(depth=dv.turn_id.map(depth_bucket))
                tab = {d: dv[dv.depth == d].groupby("system")["ndcg@10"].mean().to_dict()
                       for d in ["T1", "T2", "T3", "T4", "T5+"] if (dv.depth == d).any()}
                allres["t2"]["by_depth_dev"] = tab
                with open(os.path.join(gen, "tab_depth_t2.tex"), "w") as f:
                    f.write(table_groups(tab, "Sub-track 2a: dev nDCG@10 by turn position "
                                              "(micro-averaged over turns at that position).",
                                         "tab:depth-t2", "Turn"))
                # anaphora split
                # v2: key by (domain, qid) -- BRIGHT domains reuse qids, v1 looked up the wrong topic
                topics = {(dom_, q): t for (dom_, _sp), v in gold.items() for q, t in v.items()}
                dv = dv.assign(ana=[("with anaphora" if discourse_profile(topics[(d_, q)].query)["has_anaphora"]
                                     else "no anaphora") for d_, q in zip(dv.domain, dv.qid)])
                tab = {g: dv[dv.ana == g].groupby("system")["ndcg@10"].mean().to_dict()
                       for g in ["no anaphora", "with anaphora"]}
                allres["t2"]["by_anaphora_dev"] = tab
                with open(os.path.join(gen, "tab_anaphora_t2.tex"), "w") as f:
                    f.write(table_groups(tab, "Sub-track 2a: dev nDCG@10 for turns with and without "
                                              "an anaphoric pronoun or demonstrative.",
                                         "tab:ana-t2", "Turns"))
                # depth figure
                fig, ax = ps.new("Sub-track 2a: Dev nDCG@10 by Turn Position",
                                 "Turn position in conversation", "nDCG@10 (dev)")
                depths = list(allres["t2"]["by_depth_dev"])
                pal = {"bm25_cur": (ps.C1, "o", "--"), "bm25_hist": (ps.C1, "o", "-"),
                       "dense_hist": (ps.C2, "s", "-"), "hybrid": (ps.C3, "^", "-"),
                       "ltr_lr": (ps.C5, "D", "-")}
                if ce_best:
                    pal[ce_best] = (ps.C4, "v", "-")
                for s, (c, mk, ls) in pal.items():
                    ys = [allres["t2"]["by_depth_dev"][d].get(s) for d in depths]
                    if any(y is not None for y in ys):
                        ax.plot(depths, [np.nan if y is None else y for y in ys], marker=mk,
                                color=c, linestyle=ls, label=SYSTEM_LABEL[s])
                ax.set_ylim(bottom=0)
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
                fig.tight_layout(); fig.savefig(os.path.join(figd, "depth_t2.pdf"), bbox_inches="tight"); ps.plt.close(fig)
            if key == 1:
                topics = {q: t for v in gold.values() for q, t in v.items()}
                dv = dv.assign(hy=dv.qid.map(lambda q: "explicit year" if year_set(
                    strip_html(topics[q].query)) else "no explicit year"))
                tab = {g: dv[dv.hy == g].groupby("system")["ndcg@10"].mean().to_dict()
                       for g in ["explicit year", "no explicit year"]}
                allres["t1"]["by_year_dev"] = tab
                with open(os.path.join(gen, "tab_year_t1.tex"), "w") as f:
                    f.write(table_groups(tab, "Sub-track 1a: dev nDCG@10 for queries with and "
                                              "without an explicit year (micro-averaged).",
                                         "tab:year-t1", "Queries"))

    # LTR coefficients
    for track in (2, 1):
        p = os.path.join(a.out, "ltr", f"ltr_t{track}.json")
        t = table_coef(p, f"Track {track}: standardised logistic-regression coefficients of the "
                          "feature re-ranker (positive = pushes a passage up).", f"tab:coef-t{track}")
        if t:
            open(os.path.join(gen, f"tab_coef_t{track}.tex"), "w").write(t)
            info = json.load(open(p))
            coef = sorted(info["coef_standardised"].items(), key=lambda x: x[1])
            fig, ax = ps.new(f"Track {track}: Feature Re-ranker Coefficients (standardised)",
                             "Coefficient (effect of +1 SD on log-odds of relevance)", "Feature")
            ax.barh([k for k, _ in coef], [v for _, v in coef],
                    color=[ps.C2 if v > 0 else ps.C1 for _, v in coef], height=0.6)
            ax.axvline(0, color=ps.INK2, linewidth=0.8); ax.grid(axis="y", visible=False)
            fig.tight_layout(); fig.savefig(os.path.join(figd, f"coef_t{track}.pdf")); ps.plt.close(fig)

    with open(os.path.join(res_dir, "results.json"), "w") as f:
        json.dump(allres, f, indent=1, default=float)
    with open(os.path.join(gen, "results_macros.tex"), "w") as f:
        f.write("\n".join(macros) + "\n")
    # console summary
    for k, v in allres.items():
        print(f"\n== {k}  (pytrec_eval max |diff| = {v.get('pytrec_eval_max_abs_diff')})")
        for s in [s for s in ORDER if s in v["aggregate"]]:
            m = v["aggregate"][s]
            print(f"  {s:<12} " + "  ".join(f"{sp}: {m[sp]['ndcg10_macro']:.4f}" for sp in m))


if __name__ == "__main__":
    main()