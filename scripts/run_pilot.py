"""Re-run the Assignment 2 Drones pilot with the merged code.

    python scripts/run_pilot.py --config configs/pilot_drones.json

Writes results/pilot/summary.json (metrics, per-turn scores, checkpoints, environment),
checkpoints/pilot/<system>_seed<s>.json, runs/pilot/<system>.trec, and the cached
validation features used by scripts/verify_pilot.py.
"""
import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import load_documents, load_turns, write_ranked_run  # noqa: E402
from src.drift import DomainIndex, build_records, feature_indices, rank  # noqa: E402
from src.metrics import conversation_bootstrap, pytrec_ndcg10_lists, query_metrics  # noqa: E402
from src.ranking import digest, dump, fit_ranker, predict, split_rows  # noqa: E402

PACKAGES = ["numpy", "scipy", "scikit-learn", "nltk", "pytrec-eval-terrier"]


def prepare(cfg):
    base = ROOT / cfg["data_root"] / "track2_recor" / cfg["domain"]
    docs, dups = load_documents(base / "documents.jsonl")
    rows, rels = load_turns(str(ROOT / cfg["data_root"]), cfg["domain"], cfg["split"])
    dropped = sum(d not in docs for gg in rels.values() for d in gg)
    rels = {q: {d: 1 for d in gg if d in docs} for q, gg in rels.items()}
    assert len({r["qid"] for r in rows}) == len(rows)
    assert all(r["query"].strip() for r in rows)
    fitrows, _ = split_rows(rows, cfg)
    fitids = {r["qid"] for r in fitrows}
    index = DomainIndex(docs, bm25=cfg["bm25"])
    records = build_records(rows, rels, index, cfg["candidate_k"])
    fit = [r for r in records if r["row"]["qid"] in fitids]
    valid = [r for r in records if r["row"]["qid"] not in fitids]
    stats = {"documents": len(docs), "duplicates_retained": dups, "missing_gold_ids_removed": dropped,
             "unscored_turns": len(rows) - len(records), "fit_turns": len(fit), "validation_turns": len(valid),
             "fit_conversations": sorted({r["row"]["conv_id"] for r in fit}),
             "validation_conversations": sorted({r["row"]["conv_id"] for r in valid}),
             "fit_no_positive_candidate": sum(not r["y"].any() for r in fit),
             "candidate_count_mean": float(np.mean([len(r["ids"]) for r in records])),
             "input_hashes": {p.name: digest(p) for p in sorted(base.iterdir()) if p.is_file()}}
    assert not set(stats["fit_conversations"]) & set(stats["validation_conversations"])
    return fit, valid, stats


def evaluate(records, run):
    per = []
    for r in records:
        m = query_metrics(run.get(r["row"]["qid"], []), r["qrels"])
        m.update(qid=r["row"]["qid"], group=r["row"]["conv_id"], turn=r["row"]["turn_id"],
                 domain=r["row"]["domain"],
                 candidate_recall=len(set(r["ids"]) & set(r["qrels"])) / len(r["qrels"]))
        per.append(m)
    keys = ["ndcg10", "recall10", "recall100", "mrr10", "candidate_recall"]
    return {**{k: float(np.mean([m[k] for m in per])) for k in keys}, "per_query": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot_drones.json")
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    out_res, out_runs, out_ck = (ROOT / cfg[k] for k in ("out_results", "out_runs", "out_checkpoints"))
    for p in (out_res, out_runs, out_ck):
        p.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    train, valid, stats = prepare(cfg)
    prep = time.perf_counter() - start
    runs = {n: {r["row"]["qid"]: r[n] for r in valid} for n in ["bm25_current", "bm25_history"]}
    models = {}
    for name, spec in cfg["systems"].items():
        keep = feature_indices(spec["features"])
        for seed in cfg["seeds"]:
            model = fit_ranker(train, cfg, seed, spec["kind"], keep)
            key = f"{name}_seed{seed}"
            models[key] = model
            dump(out_ck / f"{key}.json", model)
            loaded = json.loads((out_ck / f"{key}.json").read_text(encoding="utf-8"))
            assert all(np.array_equal(predict(model, r["x"]), predict(loaded, r["x"])) for r in valid)
            runs[key] = {r["row"]["qid"]: [r["ids"][j] for j in rank(predict(loaded, r["x"]), 100)] for r in valid}

    results = {k: evaluate(valid, v) for k, v in runs.items()}
    qrels = {r["row"]["qid"]: r["qrels"] for r in valid}
    raw = {r["row"]["qid"]: r["row"]["raw_qid"] for r in valid}
    maxdiff = 0.0
    for name, run in runs.items():
        official = pytrec_ndcg10_lists(run, qrels)
        maxdiff = max(maxdiff, max(abs(m["ndcg10"] - official[m["qid"]]) for m in results[name]["per_query"]))
        write_ranked_run(out_runs / f"{name}.trec", {raw[q]: ds for q, ds in run.items()}, tag="a2", k=100)

    groups = {}
    for r in valid:
        groups.setdefault(r["row"]["domain"], {}).setdefault(r["row"]["conv_id"], []).append(r["row"]["qid"])
    first, second = results["proposed_seed42"], results["bm25_history"]
    boot = conversation_bootstrap({m["qid"]: m["ndcg10"] for m in first["per_query"]},
                                  {m["qid"]: m["ndcg10"] for m in second["per_query"]},
                                  groups, cfg["bootstrap_samples"], cfg["split_seed"])
    boot["difference"] = first["ndcg10"] - second["ndcg10"]

    summary = {
        "config": cfg, "data": stats, "systems": results, "models": models,
        "preparation_seconds": prep, "total_seconds": time.perf_counter() - start,
        "checks": {"reload_identical": True, "scorer_max_difference": maxdiff,
                   "finite_features": all(np.isfinite(r["x"]).all() for r in train + valid),
                   "group_disjoint": True},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "machine": platform.machine(),
                        "packages": {p: importlib.metadata.version(p) for p in PACKAGES}},
        "source_hashes": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
                          for p in sorted((ROOT / "src").glob("*.py")) + [Path(__file__).resolve()]},
        "bootstrap": boot,
        "seed_summary": {name: {"mean": float(np.mean(v := [results[f"{name}_seed{s}"]["ndcg10"] for s in cfg["seeds"]])),
                                "sd": float(np.std(v, ddof=1)), "values": v} for name in cfg["systems"]},
    }
    dump(out_res / "summary.json", summary)
    np.savez_compressed(out_res / "validation_features.npz", **{f"x{i}": r["x"] for i, r in enumerate(valid)})
    dump(out_res / "validation_meta.json", [{k: v for k, v in r.items() if k not in {"x", "y"}} for r in valid])
    print(json.dumps({k: summary[k] for k in ["data", "seed_summary", "checks", "bootstrap", "total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
