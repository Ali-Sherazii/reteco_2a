"""Aggregate dev results of every scored system -> results/dev/main_table.json, per_turn.csv.

    python scripts/summarize_dev.py

Learned systems: mean and sample SD (n-1) over seeds of the domain-macro metric. A zero SD
means the seeds produced identical rankings, not zero uncertainty.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.experiment import macro  # noqa: E402

KEYS = ("ndcg10", "recall10", "recall100", "mrr10", "candidate_recall")
COLS = ("system", "seed", "domain", "source", "qid", "raw_qid", "conv_id", "turn", "novelty", "n_gold",
        "ndcg10", "recall10", "recall100", "mrr10", "ap10", "first_gold_rank", "candidate_recall")


def depth(t):
    return str(t) if t < 5 else "5+"


def main():
    sysdir = ROOT / "results" / "dev" / "systems"
    table, rows = {}, []
    for p in sorted(sysdir.glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        seeds = s["per_seed"]
        ent = {"turns": s["turns"], "seeds": s["seeds"]}
        for k in KEYS:
            v = [macro(r["per_turn"], k) for r in seeds]
            ent[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "per_seed": v}
        per_dom = defaultdict(list)
        by_source, by_depth = defaultdict(list), defaultdict(list)
        for r in seeds:
            for m in r["per_turn"]:
                per_dom[m["domain"]].append(m["ndcg10"])
        ent["per_domain_ndcg10"] = {d: float(np.mean(v)) for d, v in sorted(per_dom.items())}
        for src in ("BRIGHT", "StackExchange"):
            v = [macro([m for m in r["per_turn"] if m["source"] == src]) for r in seeds]
            ent.setdefault("by_source_ndcg10", {})[src] = float(np.mean(v))
        for r in seeds:
            for m in r["per_turn"]:
                by_depth[depth(m["turn"])].append(m["ndcg10"])
        ent["by_depth_ndcg10"] = {k: {"turn_seed_pairs": len(v), "mean": float(np.mean(v))} for k, v in sorted(by_depth.items())}
        table[s["name"]] = ent
        for r in seeds:
            for m in r["per_turn"]:
                rows.append({"system": s["name"], "seed": r["seed"], **{c: m[c] for c in COLS[2:]}})
    (ROOT / "results" / "dev" / "main_table.json").write_text(json.dumps(table, indent=2), encoding="utf-8", newline="\n")
    with open(ROOT / "results" / "dev" / "per_turn.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for name, e in table.items():
        sd = e["ndcg10"]["sd"]
        print(f"{name:28s} nDCG@10 {e['ndcg10']['mean']:.4f}" + (f" +- {sd:.4f}" if sd is not None else "         ") +
              f"  R@10 {e['recall10']['mean']:.4f}  R@100 {e['recall100']['mean']:.4f}  MRR@10 {e['mrr10']['mean']:.4f}"
              f"  cand {e['candidate_recall']['mean']:.4f}")


if __name__ == "__main__":
    main()
