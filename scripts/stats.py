"""Phase 4 statistics from the scored runs (no system is re-run or re-scored here).

    python scripts/stats.py

Writes results/stats/{primary,ablations,fold_variation,split_gap}.json, results/robustness.json,
and fills the "observed" fields of results/ablations.json (hypotheses are left untouched).

Learned systems are compared on per-turn nDCG@10 averaged over their three seeds. Primary
comparisons (declared in the A3 plan): P1 Drift-PR vs BM25+history, P2 vs classical LR, P3 vs
pairwise base; paired conversation bootstrap within domains, 10,000 draws, seed 13. Ablations:
paired conversation sign-flip test stratified by domain, 10,000 permutations, Holm-corrected
over the family. |delta| < 0.01 nDCG@10 is called practically negligible whatever its CI.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data import load_turns  # noqa: E402
from src.metrics import cluster_bootstrap, holm, sign_flip_test  # noqa: E402
from src.ranking import dump  # noqa: E402

METRICS = ("ndcg10", "recall10", "recall100", "mrr10")
PRIMARY = {"P1": ("S7_drift_pr", "S2_bm25_history"), "P2": ("S7_drift_pr", "S4_classical_lr"),
           "P3": ("S7_drift_pr", "S5_pairwise_base")}
ABLATIONS = {"A1_no_prior": ("S7_drift_pr", "A1_no_prior"), "A2_no_drift": ("S7_drift_pr", "A2_no_drift"),
             "A3_prior_no_gating": ("S7_drift_pr", "A3_prior_no_gating"),
             "A4_pairwise_base": ("S7_drift_pr", "S5_pairwise_base"), "A5_pointwise_all": ("S7_drift_pr", "S6_pointwise_all"),
             "A6_no_length": ("S7_drift_pr", "A6_no_length"), "A7_no_answers": ("S7_drift_pr", "A7_no_answers"),
             "A8_history_candidates": ("S7_drift_pr", "A8_history_candidates"),
             "A9_unweighted_pairs": ("S7_drift_pr", "A9_unweighted_pairs"),
             "A10_frozen_vs_finetuned_e5": ("S11_e5ft_history", "S8_e5_history")}
NOVELTY_BINS = [(0, .25), (.25, .5), (.5, .75), (.75, 1.0001)]
ALPHA = 0.05


def load_systems(split="dev"):
    out = {}
    for p in sorted((ROOT / "results" / split / "systems").glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        out[s["name"]] = s
    return out


def seed_avg(sysobj, key="ndcg10"):
    acc = defaultdict(list)
    for r in sysobj["per_seed"]:
        for m in r["per_turn"]:
            acc[m["qid"]].append(m[key])
    return {q: float(np.mean(v)) for q, v in acc.items()}


def macro_of(vals, meta, qids=None):
    by = defaultdict(list)
    for q in (qids if qids is not None else vals):
        by[meta[q]["domain"]].append(vals[q])
    return float(np.mean([np.mean(v) for v in by.values()])) if by else float("nan")


def nbin(x):
    for lo, hi in NOVELTY_BINS:
        if lo <= x < hi:
            return f"[{lo:g},{min(hi, 1):g}{']' if hi > 1 else ')'}"


def depth(t):
    return str(t) if t < 5 else "5+"


def cell(diff, qids, min_n=30):
    v = [diff[q] for q in qids]
    d = float(np.mean(v)) if v else float("nan")
    return {"delta": d, "sign": int(np.sign(d)) if v else 0, "n_turns": len(v), "descriptive_only": len(v) < min_n}


def main():
    cfg = load_config("configs/main.json")
    systems = load_systems("dev")
    ref = systems["S7_drift_pr"]
    meta = {m["qid"]: m for m in ref["per_seed"][0]["per_turn"]}
    turns = [(q, m["domain"], m["conv_id"]) for q, m in meta.items()]
    n_draws, seed, thr = cfg["bootstrap_draws"], cfg["bootstrap_seed"], cfg["practical_threshold"]
    avg = {name: {k: seed_avg(s, k) for k in METRICS + ("candidate_recall",)} for name, s in systems.items()}
    out_dir = ROOT / "results" / "stats"

    # ---- primary comparisons
    primary = {"threshold_practically_negligible": thr, "draws": n_draws, "seed": seed,
               "unit": "conversation, resampled within domain; domain-macro statistic",
               "note": "share_le_zero is descriptive, not a calibrated p-value", "comparisons": {}}
    for pid, (a, b) in PRIMARY.items():
        diff = {q: avg[a]["ndcg10"][q] - avg[b]["ndcg10"][q] for q in meta}
        bs = cluster_bootstrap(diff, turns, n_draws, seed)
        seeds_a, seeds_b = systems[a]["per_seed"], systems[b]["per_seed"]
        per_seed = []
        for i, ra in enumerate(seeds_a):
            rb = seeds_b[i] if len(seeds_b) > 1 else seeds_b[0]
            va = {m["qid"]: m["ndcg10"] for m in ra["per_turn"]}
            vb = {m["qid"]: m["ndcg10"] for m in rb["per_turn"]}
            per_seed.append({"seed": ra["seed"], "delta": macro_of({q: va[q] - vb[q] for q in meta}, meta)})
        primary["comparisons"][pid] = {
            "a": a, "b": b, **bs, "practically_negligible": abs(bs["delta"]) < thr,
            "ci_excludes_zero": bs["ci95"][0] > 0 or bs["ci95"][1] < 0,
            "macro_a": macro_of(avg[a]["ndcg10"], meta), "macro_b": macro_of(avg[b]["ndcg10"], meta),
            "per_seed": per_seed,
            "secondary_metric_deltas": {k: macro_of({q: avg[a][k][q] - avg[b][k][q] for q in meta}, meta) for k in METRICS},
            "turns_better_tied_worse": [sum(diff[q] > 1e-12 for q in meta), sum(abs(diff[q]) <= 1e-12 for q in meta),
                                        sum(diff[q] < -1e-12 for q in meta)]}
    dump(out_dir / "primary.json", primary)

    # ---- robustness matrix
    rob = {"descriptive_below_turns": cell.__defaults__[0],
           "aggregation": {"seed": "domain-macro per seed", "source": "domain-macro within the source",
                           "depth": "mean over the turns in the cell", "novelty": "mean over the turns in the cell",
                           "metric": "domain-macro, seed-averaged"},
           "novelty_definition": "share of the question's analysed terms absent from the supplied history (Eq. 2)",
           "comparisons": {}}
    for pid, (a, b) in PRIMARY.items():
        diff = {q: avg[a]["ndcg10"][q] - avg[b]["ndcg10"][q] for q in meta}
        c = {"seed": {str(p["seed"]): {"delta": p["delta"], "sign": int(np.sign(p["delta"])), "n_turns": len(meta),
                                        "descriptive_only": False}
                      for p in primary["comparisons"][pid]["per_seed"]}}
        c["source"] = {}
        for src in ("BRIGHT", "StackExchange"):
            qs = [q for q in meta if meta[q]["source"] == src]
            d = macro_of(diff, meta, qs)
            c["source"][src] = {"delta": d, "sign": int(np.sign(d)), "n_turns": len(qs), "descriptive_only": len(qs) < 30}
        c["depth"] = {k: cell(diff, [q for q in meta if depth(meta[q]["turn"]) == k]) for k in ("1", "2", "3", "4", "5+")}
        c["novelty"] = {nbin(lo): cell(diff, [q for q in meta if nbin(meta[q]["novelty"]) == nbin(lo)]) for lo, _ in NOVELTY_BINS}
        c["metric"] = {k: {"delta": v, "sign": int(np.sign(v)), "n_turns": len(meta), "descriptive_only": False}
                       for k, v in primary["comparisons"][pid]["secondary_metric_deltas"].items()}
        cells = [x for grp in c.values() for x in grp.values()]
        c["cells_positive"] = sum(x["sign"] > 0 for x in cells)
        c["cells_total"] = len(cells)
        rob["comparisons"][pid] = c
    dump(ROOT / "results" / "robustness.json", rob)

    # ---- ablations
    abl = {"test": "paired sign-flip randomisation, conversations, stratified by domain", "permutations": n_draws,
           "seed": seed, "alpha": ALPHA, "correction": "Holm-Bonferroni over the available family",
           "threshold_practically_negligible": thr, "results": {}}
    pvals = {}
    for aid, (a, b) in ABLATIONS.items():
        if a not in avg or b not in avg:
            abl["results"][aid] = {"status": "not run", "missing": [x for x in (a, b) if x not in avg]}
            continue
        diff = {q: avg[a]["ndcg10"][q] - avg[b]["ndcg10"][q] for q in meta}
        t = sign_flip_test(diff, turns, n_draws, seed)
        bs = cluster_bootstrap(diff, turns, n_draws, seed)
        pvals[aid] = t["p_two_sided"]
        abl["results"][aid] = {"a": a, "b": b, "delta_a_minus_b": t["delta"], "p_two_sided": t["p_two_sided"],
                               "ci95": bs["ci95"], "macro_a": macro_of(avg[a]["ndcg10"], meta),
                               "macro_b": macro_of(avg[b]["ndcg10"], meta),
                               "candidate_recall_a": macro_of(avg[a]["candidate_recall"], meta),
                               "candidate_recall_b": macro_of(avg[b]["candidate_recall"], meta)}
    adj = holm(pvals)
    for aid, p in adj.items():
        r = abl["results"][aid]
        r["p_holm"] = p
        d = r["delta_a_minus_b"]
        r["outcome"] = ("opposite direction" if p < ALPHA and d < 0 else
                        "supported" if p < ALPHA and d >= thr else
                        "significant but practically negligible" if p < ALPHA else "not supported")
    # hypothesis-specific breakdowns
    data_root = ROOT / cfg["data_root"]
    if "A6_no_length" in adj:
        lens, train_lens = {}, []
        for dom in sorted({m["domain"] for m in meta.values()}):
            qrs = {sp: load_turns(str(data_root), dom, sp)[1] for sp in ("train", "dev")}
            need = {d for qr in qrs.values() for g in qr.values() for d in g}
            words = {}
            with open(data_root / "track2_recor" / dom / "documents.jsonl", encoding="utf-8") as fh:
                for line in fh:     # stream: only gold passages' lengths are kept
                    if line.strip():
                        r = json.loads(line)
                        did = str(r.get("id", r.get("doc_id")))
                        if did in need:
                            words[did] = len((r.get("content") or "").split())
            for sp, qr in qrs.items():
                for q, g in qr.items():
                    g = [d for d in g if d in words]
                    if g:
                        v = float(np.mean([words[d] for d in g]))
                        (train_lens.append(v) if sp == "train" else lens.__setitem__(q, v))
        qs = np.percentile(train_lens, [25, 50, 75]).tolist()
        diff = {q: avg["S7_drift_pr"]["ndcg10"][q] - avg["A6_no_length"]["ndcg10"][q] for q in meta}
        quart = lambda v: int(np.searchsorted(qs, v, side="right")) + 1  # noqa: E731
        abl["results"]["A6_no_length"]["by_gold_length_quartile"] = {
            "train_quartile_bounds_words": qs,
            **{f"Q{k}": cell(diff, [q for q in meta if quart(lens[q]) == k]) for k in (1, 2, 3, 4)}}
    if "A8_history_candidates" in adj:
        diff = {q: avg["S7_drift_pr"]["ndcg10"][q] - avg["A8_history_candidates"]["ndcg10"][q] for q in meta}
        abl["results"]["A8_history_candidates"]["by_novelty_bin"] = {
            nbin(lo): cell(diff, [q for q in meta if nbin(meta[q]["novelty"]) == nbin(lo)]) for lo, _ in NOVELTY_BINS}
    if "A9_unweighted_pairs" in adj:
        diff = {q: avg["S7_drift_pr"]["ndcg10"][q] - avg["A9_unweighted_pairs"]["ndcg10"][q] for q in meta}
        doms = sorted({m["domain"] for m in meta.values()}, key=lambda d: sum(meta[q]["domain"] == d for q in meta))
        abl["results"]["A9_unweighted_pairs"]["by_domain_smallest_first"] = {
            d: cell(diff, [q for q in meta if meta[q]["domain"] == d]) for d in doms}
        abl["results"]["A9_unweighted_pairs"]["by_n_gold"] = {
            k: cell(diff, [q for q in meta if (str(meta[q]["n_gold"]) if meta[q]["n_gold"] < 3 else "3+") == k])
            for k in ("1", "2", "3+")}
    dump(out_dir / "ablations.json", abl)
    reg = json.loads((ROOT / "results" / "ablations.json").read_text(encoding="utf-8"))
    for aid, r in abl["results"].items():
        if "outcome" in r:
            reg["ablations"][aid]["observed"] = {k: r[k] for k in ("delta_a_minus_b", "ci95", "p_two_sided", "p_holm",
                                                                    "outcome", "candidate_recall_a", "candidate_recall_b")}
    dump(ROOT / "results" / "ablations.json", reg)

    # ---- fold variation (training folds, out-of-fold, seed 42)
    cvdir = ROOT / "results" / "cv"
    base = json.loads((cvdir / "baselines.json").read_text(encoding="utf-8"))
    folds = {"S2_bm25_history": base["S2_bm25_history"]["fold_macro_ndcg10"]}
    fv = {"systems": {}, "differences_vs_S7": {}}
    for p in sorted(cvdir.glob("[SA]*.json")):
        c = json.loads(p.read_text(encoding="utf-8"))
        v = c["per_lambda"][str(c["chosen_lambda"])]
        folds[c["name"]] = v["fold_macro_ndcg10"]
        fv["systems"][c["name"]] = {"lambda": c["chosen_lambda"], "fold_macro_ndcg10": v["fold_macro_ndcg10"],
                                    "mean": v["mean"], "sd": v["sd"]}
    for b in ("S2_bm25_history", "S4_classical_lr", "S5_pairwise_base", "S6_pointwise_all"):
        if b in folds and "S7_drift_pr" in folds:
            d = [x - y for x, y in zip(folds["S7_drift_pr"], folds[b])]
            fv["differences_vs_S7"][b] = {"per_fold": d, "mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1)),
                                          "folds_positive": sum(x > 0 for x in d)}
    dump(out_dir / "fold_variation.json", fv)

    # ---- train-vs-dev gap of frozen systems (A1's permutation test: 1,000 permutations, seed 13)
    train = load_systems("train")
    gap = {"permutations": 1000, "seed": 13, "unit": "conversation labels permuted within domain", "systems": {}}
    for name, ts in train.items():
        if name not in systems:
            continue
        rows = [(m["domain"], m["conv_id"], m["ndcg10"], 1) for m in ts["per_seed"][0]["per_turn"]] + \
               [(m["domain"], m["conv_id"], m["ndcg10"], 0) for m in systems[name]["per_seed"][0]["per_turn"]]
        per = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0]))
        for d, c, v, is_tr in rows:
            per[d][(c, is_tr)][0] += v
            per[d][(c, is_tr)][1] += 1
            per[d][(c, is_tr)][2] = is_tr
        arrs = [(np.array([x[0] for x in cs.values()]), np.array([x[1] for x in cs.values()], float),
                 np.array([x[2] for x in cs.values()], bool)) for cs in per.values()]

        def g(labels):
            return float(np.mean([s[l].sum() / k[l].sum() - s[~l].sum() / k[~l].sum() for (s, k, _), l in zip(arrs, labels)]))
        obs = g([l for _, _, l in arrs])
        rng = np.random.default_rng(13)
        null = np.array([g([rng.permutation(l) for _, _, l in arrs]) for _ in range(1000)])
        gap["systems"][name] = {"gap_train_minus_dev": obs, "perm_p_two_sided": float((np.abs(null) >= abs(obs)).mean()),
                                "domains_positive": int(sum((s[l].sum() / k[l].sum() - s[~l].sum() / k[~l].sum()) > 0 for s, k, l in arrs))}
    dump(out_dir / "split_gap.json", gap)

    for pid, c in primary["comparisons"].items():
        print(f"{pid} {c['a']} - {c['b']}: delta {c['delta']:+.4f} CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] "
              f"share<=0 {c['share_le_zero']:.3f} negligible {c['practically_negligible']}")
    for aid, r in abl["results"].items():
        if "outcome" in r:
            print(f"{aid:28s} delta {r['delta_a_minus_b']:+.4f} p {r['p_two_sided']:.4f} holm {r['p_holm']:.4f} -> {r['outcome']}")
        else:
            print(f"{aid:28s} {r['status']}")


if __name__ == "__main__":
    main()
