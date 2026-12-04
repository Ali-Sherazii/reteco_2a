"""Score frozen systems on the official dev split, once each.

    python scripts/score_dev.py --names S1_bm25_current S2_bm25_history ... S7_drift_pr

Writes results/dev/systems/<name>.json (per-seed aggregates and per-turn metrics) and the
TREC runs runs/dev/<name>/seed<s>/<domain>.trec.gz (top 100, strictly decreasing scores).
Every scoring event is appended to results/dev/scoring_log.json. A system already in the log
is refused unless --rescore-reason is given; the reason is logged with the new entry.
"""
import argparse
import datetime
import gzip
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.experiment import Data, baseline_lists, macro, per_domain, ranking, restrict, turn_metrics  # noqa: E402
from src.metrics import pytrec_ndcg10_lists  # noqa: E402
from src.ranking import digest, dump  # noqa: E402

BASELINES = ("S1_bm25_current", "S2_bm25_history", "S3_bm25_prev_questions")
KEYS = ("ndcg10", "recall10", "recall100", "mrr10", "candidate_recall")
LOG = ROOT / "results" / "dev" / "scoring_log.json"


def write_runs(name, seed, per_domain_runs, k=100):
    for dom, run in per_domain_runs.items():
        p = ROOT / "runs" / "dev" / name / f"seed{seed}" / f"{dom}.trec.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        for qid, docs in run.items():
            for r, d in enumerate(docs[:k], 1):
                buf.write(f"{qid} Q0 {d} {r} {k + 1 - r} {name}\n")
        with gzip.GzipFile(p, "wb", mtime=0) as f:   # mtime=0: identical bytes on every run
            f.write(buf.getvalue().encode("utf-8"))


def score(name, recs, rankings, seed):
    per_turn = [turn_metrics(r, rk) for r, rk in zip(recs, rankings)]
    runs = {}
    for r, rk in zip(recs, rankings):
        runs.setdefault(r["row"]["domain"], {})[r["row"]["raw_qid"]] = rk
    write_runs(name, seed, runs)
    qrels = {r["row"]["qid"]: r["qrels"] for r in recs}
    official = pytrec_ndcg10_lists({r["row"]["qid"]: rk for r, rk in zip(recs, rankings)}, qrels)
    diff = max(abs(m["ndcg10"] - official[m["qid"]]) for m in per_turn)
    agg = {k: macro(per_turn, k) for k in KEYS}
    return {"seed": seed, "macro": agg, "per_domain_ndcg10": per_domain(per_turn),
            "pytrec_max_abs_diff": diff, "per_turn": per_turn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--rescore-reason")
    a = ap.parse_args()
    cfg = load_config(a.config)
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    done = {e["name"] for e in log}
    todo = [n for n in a.names if n not in done or a.rescore_reason]
    refused = [n for n in a.names if n not in todo]
    if refused:
        print("already scored on dev, refused (give --rescore-reason to override):", refused)
    if not todo:
        return
    data = Data(cfg["data_root"], splits=("dev",))
    specs = json.loads((ROOT / "configs" / "systems.json").read_text(encoding="utf-8"))
    specs = {**specs["systems"], **specs["ablations"]}
    cache = {}
    for name in todo:
        if name in BASELINES:
            recs = cache.setdefault("main", data.records("dev", "main"))
            rk = [[data.ids[r["row"]["domain"]][j] for j in baseline_lists(r)[name]] for r in recs]
            results = [score(name, recs, rk, 0)]
            ck = {}
        else:
            spec = specs[name]
            recs = restrict(cache.setdefault(spec["cache"], data.records("dev", spec["cache"])), spec["candidates"])
            results, ck = [], {}
            for seed in cfg["seeds"]:
                path = ROOT / "checkpoints" / name / f"seed{seed}.json"
                model = json.loads(path.read_text(encoding="utf-8"))
                ck[seed] = digest(path)
                results.append(score(name, recs, [ranking(model, r) for r in recs], seed))
        nd = [res["macro"]["ndcg10"] for res in results]
        out = {"name": name, "turns": len(results[0]["per_turn"]), "seeds": [res["seed"] for res in results],
               "macro_ndcg10_mean": float(np.mean(nd)), "macro_ndcg10_sd": float(np.std(nd, ddof=1)) if len(nd) > 1 else None,
               "macro_mean": {k: float(np.mean([res["macro"][k] for res in results])) for k in KEYS},
               "per_seed": results, "checkpoint_sha256": ck}
        dump(ROOT / "results" / "dev" / "systems" / f"{name}.json", out)
        log.append({"name": name, "scored_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "seeds": out["seeds"], "checkpoint_sha256": ck,
                    **({"rescore_reason": a.rescore_reason} if name in done else {})})
        dump(LOG, log)
        print(f"{name:28s} dev macro nDCG@10 {out['macro_ndcg10_mean']:.4f}"
              + (f" +- {out['macro_ndcg10_sd']:.4f}" if out["macro_ndcg10_sd"] is not None else "")
              + f"  R@100 {out['macro_mean']['recall100']:.4f}  pytrec max diff {max(r['pytrec_max_abs_diff'] for r in results):.1e}",
              flush=True)


if __name__ == "__main__":
    main()
