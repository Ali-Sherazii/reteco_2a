"""Phase 4 cost table -> results/cost.json.

    python scripts/cost.py [--latency-domains drones politics ...]

Collects indexing and feature-extraction time (results/candidates/main.json), fit time per head
(results/fits), GPU time and memory of S8-S11 (Modal reports copied to results/gpu/), and
measures per-turn inference latency on dev turns: Drift-PR (three BM25 passes over the corpus,
15 features for the union candidates, linear scoring and sort) and BM25 + history alone.
The domain index is built offline and excluded from latency.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config, rooted  # noqa: E402
from src.cost import hardware, peak_rss_gb  # noqa: E402
from src.data import list_domains, load_documents, load_turns  # noqa: E402
from src.drift import DomainIndex, bm25_query, build_records, rank  # noqa: E402
from src.ranking import dump, predict  # noqa: E402


def q(v):
    v = np.asarray(v)
    return {"median_ms": float(np.median(v) * 1e3), "p95_ms": float(np.percentile(v, 95) * 1e3), "n": int(v.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency-domains", nargs="*")
    ap.add_argument("--skip-latency", action="store_true", help="keep the latency block of an existing results/cost.json")
    a = ap.parse_args()
    cfg = load_config("configs/main.json")
    data = str(rooted(cfg["data_root"]))
    cand = json.loads((ROOT / "results" / "candidates" / "main.json").read_text(encoding="utf-8"))
    out = {"hardware_local": hardware(), "cpu": {}, "fit_seconds_per_head": {}, "latency": {}, "gpu": {}}
    doms = cand["domains"]
    out["cpu"] = {"index_seconds_total": sum(d["index_seconds"] for d in doms.values()),
                  "feature_seconds_total": sum(s["feature_seconds"] for d in doms.values() for s in d["splits"].values()),
                  "turns": sum(s["turns"] for d in doms.values() for s in d["splits"].values()),
                  "peak_rss_gb_candidate_build": cand["peak_rss_gb"],
                  "note": "feature extraction includes the S3 list and the depth-1000 history list kept for the cache"}
    for p in sorted((ROOT / "results" / "fits").glob("*.json")):
        f = json.loads(p.read_text(encoding="utf-8"))
        out["fit_seconds_per_head"][f["name"]] = {"median": float(np.median([s["training_seconds"] for s in f["seeds"].values()])),
                                                 "lambda": f["lambda"]}
    model = json.loads((ROOT / "checkpoints" / "S7_drift_pr" / "seed42.json").read_text(encoding="utf-8"))
    feat, score, bm25_only = [], [], []
    old = ROOT / "results" / "cost.json"
    doms_lat = [] if a.skip_latency else (a.latency_domains or list_domains(data, 2))
    for dom in doms_lat:
        docs, _ = load_documents(Path(data) / "track2_recor" / dom / "documents.jsonl")
        index = DomainIndex(docs, bm25=cfg["bm25"])
        rows, qrels = load_turns(data, dom, "dev")
        t = []
        recs = build_records(rows, {}, index, cfg["candidate_k"], keep_unscored=True, timings=t)
        feat += t
        for r in recs:
            t0 = time.perf_counter()
            rank(predict(model, r["x"]), 100)
            score.append(time.perf_counter() - t0)
        for r in rows:
            t0 = time.perf_counter()
            rank(index.bm.score_all(bm25_query(r, "history", (), index.history_sep)), 100)
            bm25_only.append(time.perf_counter() - t0)
        print(dom, len(t), flush=True)
    if a.skip_latency:
        out["latency"] = json.loads(old.read_text(encoding="utf-8"))["latency"]
    else:
        out["latency"] = {"drift_pr_features": q(feat), "drift_pr_scoring": q(score),
                          "drift_pr_total": q(np.asarray(feat) + np.asarray(score)), "bm25_history": q(bm25_only),
                          "turns": len(feat), "split": "dev", "peak_rss_gb": peak_rss_gb()}
    gdir = ROOT / "results" / "gpu"
    for name in ("dense_e5_frozen.json", "dense_e5_ft.json", "finetune_select.json", "finetune_final.json", "modal_steps.json"):
        p = gdir / name
        if p.exists():
            out["gpu"][name[:-5]] = json.loads(p.read_text(encoding="utf-8"))
    dump(ROOT / "results" / "cost.json", out)
    print(json.dumps({k: out[k] for k in ("cpu", "latency")}, indent=1))


if __name__ == "__main__":
    main()
