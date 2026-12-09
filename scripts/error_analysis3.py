"""Phase 5: automatic error analysis of Drift-PR (seed 42) on dev, following analysis/error_rubric.md.

    python scripts/error_analysis3.py

Writes results/errors/{summary,win_loss}.json, results/errors/failures.json (one record per
failing turn with its automatic flags) and analysis/manual_sample.csv (60 failing turns,
stratified by source and primary category, seed 13, with empty human-label columns).
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data import load_documents, load_turns  # noqa: E402
from src.drift import FEATURES, rank  # noqa: E402
from src.experiment import BRIGHT, Data  # noqa: E402
from src.metrics import query_metrics  # noqa: E402
from src.ranking import dump, predict  # noqa: E402
from src.sampling import stratified_subset  # noqa: E402
from src.text_utils import analyze  # noqa: E402

SYSTEM, SEED, FAIL = "S7_drift_pr", 42, 0.5
PRIOR, GATED = FEATURES.index("prior"), FEATURES.index("gated_prior")
BINS = [(0, .25), (.25, .5), (.5, .75), (.75, 1.0001)]
CODES = ["E1", "E2", "E3", "E4", "E5"]


def sig(t):
    return hashlib.sha256(" ".join(t.lower().split()).encode()).hexdigest()


def nbin(x):
    for lo, hi in BINS:
        if lo <= x < hi:
            return f"[{lo:g},{min(hi, 1):g}{']' if hi > 1 else ')'}"


def depth(t):
    return str(t) if t < 5 else "5+"


def history(row):
    h = row["history"] if row["turn_id"] > 1 else ""
    return "" if h.strip().lower() in {"none", "no previous conversation."} else h


def overlap(row, gold, docs_terms):
    qh = set(analyze(row["query"] + " " + history(row)))
    return max(len(qh & docs_terms[g]) for g in gold)


def snip(t, n=400):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


def main():
    cfg = load_config("configs/main.json")
    data = Data(cfg["data_root"], splits=("train", "dev"))
    model = json.loads((ROOT / "checkpoints" / SYSTEM / f"seed{SEED}.json").read_text(encoding="utf-8"))
    w = dict(zip([FEATURES[i] for i in model["keep"]], model["weights"]))
    mu, sd = np.array(model["mean"]), np.array(model["scale"])
    recs = data.records("dev", "main")
    root = ROOT / cfg["data_root"]

    texts, terms, sigs, rows = {}, {}, {}, {}
    train_overlap = []
    for dom in data.domains:
        docs, _ = load_documents(root / "track2_recor" / dom / "documents.jsonl")
        texts[dom] = docs
        sigs[dom] = {d: sig(t) for d, t in docs.items()}
        need = set()
        for sp in ("train", "dev"):
            rs, _ = load_turns(str(root), dom, sp)
            for r in rs:
                rows[r["qid"]] = r
                need |= set(data.qrels.get(r["qid"], {}))
        terms[dom] = {d: set(analyze(docs[d])) for d in need}
        for r in load_turns(str(root), dom, "train")[0]:
            g = data.qrels.get(r["qid"])
            if g:
                train_overlap.append(overlap(r, g, terms[dom]))
    e5_threshold = float(np.percentile(train_overlap, 25))

    s4 = json.loads((ROOT / "results" / "dev" / "systems" / "S4_classical_lr.json").read_text(encoding="utf-8"))
    s7 = json.loads((ROOT / "results" / "dev" / "systems" / f"{SYSTEM}.json").read_text(encoding="utf-8"))
    avg = lambda s: {q: float(np.mean(v)) for q, v in _collect(s).items()}  # noqa: E731
    s4a, s7a = avg(s4), avg(s7)

    failures, all_turns = [], []
    for r in recs:
        row, dom = r["row"], r["row"]["domain"]
        scores = predict(model, r["x"])
        order = rank(scores, 100)
        ranked = [r["ids"][j] for j in order]
        gold = r["qrels"]
        m = query_metrics(ranked, gold)
        info = {"qid": row["qid"], "raw_qid": row["raw_qid"], "domain": dom, "conv_id": row["conv_id"],
                "turn": row["turn_id"], "source": "BRIGHT" if dom in BRIGHT else "StackExchange",
                "novelty": r["novelty"], "ndcg10": m["ndcg10"], "n_gold": len(gold)}
        all_turns.append(info)
        if m["ndcg10"] >= FAIL:
            continue
        flags = {}
        in_cand = [j for j, d in enumerate(r["ids"]) if d in gold]
        flags["E1"] = not in_cand
        gold_sigs = {sigs[dom][g] for g in gold}
        flags["E2"] = any(d not in gold and sigs[dom][d] in gold_sigs for d in ranked[:10])
        prev_gold = data.qrels.get(f"{dom}|{row['conv_id']}_turn_{row['turn_id'] - 1}", {})
        earlier = set()
        for t in range(1, row["turn_id"]):
            earlier |= set(data.qrels.get(f"{dom}|{row['conv_id']}_turn_{t}", {}))
        flags["E3"] = (row["turn_id"] > 1 and bool(prev_gold) and not (set(prev_gold) & set(gold))
                       and any(d not in gold and d in earlier for d in ranked[:3]))
        e4 = False
        if in_cand:
            pos_in_order = {j: i for i, j in enumerate(order)}
            best = min(in_cand, key=lambda j: pos_in_order.get(j, 10 ** 6))
            z = (r["x"] - mu) / sd
            contrib = w.get("prior", 0) * z[:, PRIOR] + w.get("gated_prior", 0) * z[:, GATED]
            best_pos = pos_in_order.get(best, 10 ** 6)
            e4 = any(contrib[j] > contrib[best] for j in order[:min(10, best_pos)] if r["ids"][j] not in gold)
        flags["E4"] = e4
        o = overlap(rows[row["qid"]], gold, terms[dom])
        flags["E5"] = o < e5_threshold
        primary = next((c for c in CODES if flags[c]), "E7")
        failures.append({**info, "miss_type": "retrieval" if flags["E1"] else "ranking", "flags": flags,
                         "primary": primary, "gold_overlap_terms": o, "top10": ranked[:10], "gold": sorted(gold),
                         "first_gold_rank": m["first_gold_rank"]})

    def counts(items):
        n = len(items)
        return {"failures": n,
                "retrieval_miss": sum(f["miss_type"] == "retrieval" for f in items),
                "ranking_miss": sum(f["miss_type"] == "ranking" for f in items),
                "flag_counts": {c: sum(f["flags"][c] for f in items) for c in CODES},
                "flag_share": {c: (sum(f["flags"][c] for f in items) / n if n else None) for c in CODES},
                "primary_counts": dict(Counter(f["primary"] for f in items))}

    def group(key):
        g = defaultdict(list)
        for f in failures:
            g[key(f)].append(f)
        tot = Counter(key(t) for t in all_turns)
        return {k: {**counts(v), "turns": tot[k], "failure_rate": len(v) / tot[k]} for k, v in sorted(g.items())}

    summary = {"system": SYSTEM, "seed": SEED, "failure_threshold_ndcg10": FAIL, "turns": len(all_turns),
               "failure_rate": len(failures) / len(all_turns), "e5_threshold_terms_train_p25": e5_threshold,
               "overall": counts(failures), "by_source": group(lambda f: f["source"]),
               "by_depth": group(lambda f: depth(f["turn"])), "by_novelty": group(lambda f: nbin(f["novelty"])),
               "rubric": "analysis/error_rubric.md"}
    dump(ROOT / "results" / "errors" / "summary.json", summary)
    dump(ROOT / "results" / "errors" / "failures.json", failures)

    # win/loss: Drift-PR vs classical LR, per turn, seed-averaged nDCG@10
    diff = {q: s7a[q] - s4a[q] for q in s7a}
    meta = {t["qid"]: t for t in all_turns}

    def wl(qs):
        v = [diff[q] for q in qs]
        return {"turns": len(v), "better": sum(x > 1e-12 for x in v), "tied": sum(abs(x) <= 1e-12 for x in v),
                "worse": sum(x < -1e-12 for x in v), "mean_delta": float(np.mean(v)) if v else None}
    win = {"a": SYSTEM, "b": "S4_classical_lr", "unit": "seed-averaged per-turn nDCG@10", "overall": wl(list(diff)),
           "by_novelty": {nbin(lo): wl([q for q in diff if nbin(meta[q]["novelty"]) == nbin(lo)]) for lo, _ in BINS},
           "by_depth": {k: wl([q for q in diff if depth(meta[q]["turn"]) == k]) for k in ("1", "2", "3", "4", "5+")},
           "by_source": {s: wl([q for q in diff if meta[q]["source"] == s]) for s in ("BRIGHT", "StackExchange")}}
    dump(ROOT / "results" / "errors" / "win_loss.json", win)

    # manual sample: 60 failures, stratified by source x primary category, proportional, seed 13
    rng = np.random.default_rng(13)
    strata = defaultdict(list)
    for f in failures:
        strata[(f["source"], f["primary"])].append(f)
    total = 60
    alloc = {k: max(1, round(total * len(v) / len(failures))) for k, v in strata.items()}
    while sum(alloc.values()) > total:
        k = max(alloc, key=lambda k: (alloc[k], k))
        alloc[k] -= 1
    while sum(alloc.values()) < total:
        k = max(strata, key=lambda k: (len(strata[k]) - alloc[k], k))
        alloc[k] += 1
    sample = []
    for k in sorted(strata):
        v = sorted(strata[k], key=lambda f: f["qid"])
        idx = rng.choice(len(v), min(alloc[k], len(v)), replace=False)
        sample += [v[i] for i in sorted(idx)]
    # 30 of them for the human labels: stratified by the same keys, seed 13 (scripts/human_labels.py)
    human = set(stratified_subset([(f["source"], f["primary"]) for f in sample], 30, 13))
    path = ROOT / "analysis" / "manual_sample.csv"
    keep_cols = ("draft_label", "draft_reason")   # human labels: analysis/human_labels_30.csv
    existing = {}
    if path.exists():   # never discard labels already written by Claude or by the team
        existing = {(r["domain"], r["qid"]): r for r in csv.DictReader(open(path, encoding="utf-8"))}
    with open(path, "w", encoding="utf-8", newline="") as fh:
        cols = ["sample_id", "in_human_subset", "qid", "domain", "source", "turn", "novelty", "ndcg10", "auto_primary",
                "auto_flags", "question", "history_tail", "gold_passages", "top3_predictions", "draft_label",
                "draft_reason"]
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        for i, f in enumerate(sample):
            row, dom = rows[f["qid"]], f["domain"]
            h = history(row)
            wr.writerow({"sample_id": i + 1, "in_human_subset": int(i in human), "qid": f["raw_qid"], "domain": dom,
                         "source": f["source"], "turn": f["turn"], "novelty": round(f["novelty"], 3),
                         "ndcg10": round(f["ndcg10"], 3), "auto_primary": f["primary"],
                         "auto_flags": ",".join(c for c in CODES if f["flags"][c]) or "none",
                         "question": row["query"], "history_tail": snip(h[-600:], 600) if h else "",
                         "gold_passages": " || ".join(f"[{g}] {snip(texts[dom][g], 300)}" for g in f["gold"]),
                         "top3_predictions": " || ".join(
                             f"[{d}]{' (GOLD)' if d in f['gold'] else ''} {snip(texts[dom][d], 300)}" for d in f["top10"][:3]),
                         **{c: existing.get((dom, f["raw_qid"]), {}).get(c, "") for c in keep_cols}})
    print(json.dumps({k: summary[k] for k in ("turns", "failure_rate", "e5_threshold_terms_train_p25", "overall")}, indent=1))
    print("win/loss vs S4:", win["overall"])


def _collect(s):
    acc = defaultdict(list)
    for r in s["per_seed"]:
        for m in r["per_turn"]:
            acc[m["qid"]].append(m["ndcg10"])
    return acc


if __name__ == "__main__":
    main()
