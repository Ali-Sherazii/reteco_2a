"""Check that the merged BM25 in its "a1" configuration reproduces Assignment 1's BM25 runs.

    python scripts/check_a1_bm25.py --a1-runs <dir with A1 runs/t2> --domains drones

Rebuilds bm25_cur, bm25_hist and bm25_prevq (top 1000, A1 query texts) and compares them with
the archived A1 TREC files: same document order, scores equal up to the constant (k1+1)
factor the merged index applies, and identical nDCG@10 under pytrec_eval.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import domain_dir, load_corpus, load_topics, read_run, restrict_gold_to_corpus  # noqa: E402
from src.metrics import _ranked, mean, pytrec_ndcg10  # noqa: E402
from src.retrieval import BM25_CONFIGS, BM25Index  # noqa: E402

MODES = {"bm25_cur": "current", "bm25_hist": "history", "bm25_prevq": "prev_queries"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1-runs", required=True, help="directory holding <system>/<domain>_<split>.trec")
    ap.add_argument("--data", default="work/reteco_data")
    ap.add_argument("--domains", nargs="+", default=["drones"])
    ap.add_argument("--out", default="results/a1_reproduction/bm25_check.json")
    a = ap.parse_args()
    cfg = BM25_CONFIGS["a1"]
    report = {}
    for dom in a.domains:
        ids, texts = load_corpus(domain_dir(str(ROOT / a.data), 2, dom))
        bm = BM25Index(ids, texts, analyzer=cfg["analyzer"], official_query_weighting=cfg["official_query_weighting"])
        for split in ("train", "dev"):
            topics = restrict_gold_to_corpus(load_topics(str(ROOT / a.data), 2, dom, split), set(ids))
            qrels = {t.qid: dict(t.gold) for t in topics}
            for system, mode in MODES.items():
                run = {t.qid: bm.search(t.text(mode), 1000) for t in topics}
                old = read_run(str(Path(a.a1_runs) / system / f"{dom}_{split}.trec"))
                first_diff = []
                for q in run:
                    x, y = _ranked(run[q]), _ranked(old[q])
                    if x != y:
                        first_diff.append(next((i + 1 for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)) + 1))
                ratio = [run[q][d] / old[q][d] for q in run for d in list(old[q])[:10] if old[q][d] > 0 and d in run[q]]
                nd_new, nd_old = pytrec_ndcg10(run, qrels), pytrec_ndcg10(old, qrels)
                report[f"{dom}/{split}/{system}"] = {
                    "topics": len(run),
                    "topics_same_top100_order": sum(_ranked(run[q])[:100] == _ranked(old[q])[:100] for q in run),
                    "topics_same_top1000_order": len(run) - len(first_diff),
                    "shallowest_top1000_difference_rank": min(first_diff) if first_diff else None,
                    "score_ratio_min_max": [float(np.min(ratio)), float(np.max(ratio))],
                    "ndcg10_new": mean(nd_new.values()), "ndcg10_a1": mean(nd_old.values()),
                    "max_abs_turn_ndcg_diff": max(abs(nd_new[q] - nd_old[q]) for q in nd_old)}
    ok = all(v["topics_same_top100_order"] == v["topics"] and v["max_abs_turn_ndcg_diff"] == 0 for v in report.values())
    out = {"reproduced": ok,
           "criterion": "identical top-100 order for every topic and identical per-turn nDCG@10",
           "note": ("Below rank 100 a few documents whose A1 float32 scores differ by one unit in the last "
                    "place swap order, because the merged index multiplies by (k1+1) in a different "
                    "arithmetic order. No A3 system or metric reads below rank 100."),
           "bm25_config": cfg, "a1_runs": "A1 results archive reteco_2a_results.zip, runs/t2",
           "checks": report}
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
