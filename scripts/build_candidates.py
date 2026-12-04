"""Phase 1: build the label-free candidate/feature cache for every domain and split.

    python scripts/build_candidates.py --config configs/main.json [--domains ...] [--data DIR]

Per domain and split it caches the union candidates (Eq. 1), the 15 raw features, and the BM25
current / history / previous-question lists, then reports candidate recall (an upper bound on
every re-ranker) and the CPU cost. Labels are read only to measure recall.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.cache import save_domain  # noqa: E402
from src.config import load_config, rooted  # noqa: E402
from src.cost import hardware, peak_rss_gb  # noqa: E402
from src.data import list_domains, load_documents, load_turns  # noqa: E402
from src.drift import DomainIndex, build_records  # noqa: E402


def recall(rows_list, gold, ids):
    return len({ids[j] for j in rows_list} & set(gold)) / len(gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--data", help="override the config's data_root (e.g. the mini release)")
    ap.add_argument("--cache-dir", help="override the config's cache_dir")
    ap.add_argument("--out", help="override the results file")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = str(rooted(a.data or cfg["data_root"]))
    cache_dir = rooted(a.cache_dir or cfg["cache_dir"])
    name = Path(cfg["_config_file"]).stem
    out_path = rooted(a.out or f"results/candidates/{name}.json")
    domains = a.domains or list_domains(data, 2)
    report = {"config": cfg, "hardware": hardware(), "domains": {}}
    for dom in domains:
        t0 = time.perf_counter()
        docs, _ = load_documents(Path(data) / "track2_recor" / dom / "documents.jsonl")
        index = DomainIndex(docs, bm25=cfg["bm25"])
        t_index = time.perf_counter() - t0
        ids = index.ids
        dom_rep = {"passages": len(ids), "index_seconds": t_index, "splits": {}}
        for split in ("train", "dev"):
            rows, qrels = load_turns(data, dom, split)
            qrels = {q: {d: 1 for d in g if d in docs} for q, g in qrels.items()}
            qrels = {q: g for q, g in qrels.items() if g}
            t1 = time.perf_counter()
            recs = build_records(rows, qrels, index, cfg["candidate_k"], history_mode=cfg["history_mode"],
                                 extended=True, history_depth=cfg["history_depth"])
            t_feat = time.perf_counter() - t1
            save_domain(cache_dir / f"{dom}_{split}", recs, ids,
                        {"domain": dom, "split": split, "bm25": cfg["bm25"], "history_mode": cfg["history_mode"],
                         "candidate_k": cfg["candidate_k"], "config": cfg["_config_file"]})
            g = [r["qrels"] for r in recs]
            dom_rep["splits"][split] = {
                "turns": len(recs), "feature_seconds": t_feat, "seconds_per_turn": t_feat / max(1, len(recs)),
                "candidates_mean": float(np.mean([len(r["cand_rows"]) for r in recs])),
                "candidates_max": int(max(len(r["cand_rows"]) for r in recs)),
                "candidate_recall": float(np.mean([recall(r["cand_rows"], gg, ids) for r, gg in zip(recs, g)])),
                "recall_history_top100": float(np.mean([recall(r["hist_rows"][:100], gg, ids) for r, gg in zip(recs, g)])),
                "recall_current_top100": float(np.mean([recall(r["cur_rows"], gg, ids) for r, gg in zip(recs, g)])),
                "recall_history_top1000": float(np.mean([recall(r["hist_rows"], gg, ids) for r, gg in zip(recs, g)])),
                "turns_without_gold_candidate": int(sum(not r["y"].any() for r in recs)),
                "turns_all_candidates_gold": int(sum(r["y"].all() for r in recs)),
                "finite_features": bool(all(np.isfinite(r["x"]).all() for r in recs)),
            }
        dom_rep["peak_rss_gb_so_far"] = peak_rss_gb()
        report["domains"][dom] = dom_rep
        s = dom_rep["splits"]
        print(f"{dom:20s} index {t_index:6.1f}s  train recall {s['train']['candidate_recall']:.3f}  "
              f"dev recall {s['dev']['candidate_recall']:.3f}  cands {s['train']['candidates_mean']:.0f}", flush=True)
    keys = ["candidate_recall", "recall_history_top100", "recall_current_top100", "recall_history_top1000"]
    report["macro"] = {split: {k: float(np.mean([report["domains"][d]["splits"][split][k] for d in domains])) for k in keys}
                       for split in ("train", "dev")}
    report["peak_rss_gb"] = peak_rss_gb()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(report["macro"], indent=1))


if __name__ == "__main__":
    main()
