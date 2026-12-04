"""Phase 2/3: lambda search on the five train-only folds, then refits on all training turns.

    python scripts/fit_heads.py --stage cv     --names S7_drift_pr ...   # results/cv/<name>.json
    python scripts/fit_heads.py --stage refit  --names S7_drift_pr ...   # checkpoints/<name>/seed<s>.json
    python scripts/fit_heads.py --stage cv-baselines                      # S1-S3 per fold, for reference

No dev turn is read here. lambda is chosen by the mean over folds of the out-of-fold
domain-macro nDCG@10 (seed cv_seed); means equal at `lambda_tie_decimals` go to the larger
lambda. The refit uses the chosen lambda with every seed in the config.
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
from src.experiment import Data, baseline_lists, fit, macro, per_domain, ranking, restrict, turn_metrics  # noqa: E402
from src.folds import fold_of  # noqa: E402
from src.ranking import dump  # noqa: E402


def specs():
    s = json.loads((ROOT / "configs" / "systems.json").read_text(encoding="utf-8"))
    return {**s["systems"], **s["ablations"]}


def with_folds(records, folds):
    fo = fold_of(folds)
    for r in records:
        r["fold"] = fo[(r["row"]["domain"], r["row"]["conv_id"])]
    return records


def cv(name, spec, data, folds, cfg):
    recs = with_folds(restrict(data.records("train", spec["cache"]), spec["candidates"]), folds)
    out = {"name": name, "spec": spec, "lambda_grid": cfg["lambda_grid"], "cv_seed": cfg["cv_seed"],
           "tie_rule": f"means equal at {cfg['lambda_tie_decimals']} decimals go to the larger lambda",
           "per_lambda": {}}
    oof = {}
    for lam in cfg["lambda_grid"]:
        fold_macro, fits, per_turn = [], [], []
        for k in range(folds_n(folds)):
            train = [r for r in recs if r["fold"] != k]
            test = [r for r in recs if r["fold"] == k]
            m = fit(train, spec, lam, cfg["cv_seed"], cfg)
            pt = [dict(turn_metrics(r, ranking(m, r)), fold=k) for r in test]
            per_turn += pt
            fold_macro.append(macro(pt))
            fits.append({k2: m[k2] for k2 in ("converged", "iterations", "training_seconds", "eligible_queries",
                                              "excluded_queries", "training_instances")})
            print(f"  {name} lambda={lam} fold {k}: {fold_macro[-1]:.4f} ({m['training_seconds']:.1f}s, converged {m['converged']})", flush=True)
        out["per_lambda"][str(lam)] = {"fold_macro_ndcg10": fold_macro, "mean": float(np.mean(fold_macro)),
                                       "sd": float(np.std(fold_macro, ddof=1)), "fits": fits,
                                       "pooled_oof_macro_ndcg10": macro(per_turn),
                                       "pooled_oof_per_domain": per_domain(per_turn)}
        oof[lam] = per_turn
    d = cfg["lambda_tie_decimals"]
    best = max(cfg["lambda_grid"], key=lambda lam: (round(out["per_lambda"][str(lam)]["mean"], d), lam))
    out["chosen_lambda"] = best
    out["oof_per_turn_at_chosen"] = [{k: m[k] for k in ("qid", "domain", "conv_id", "turn", "fold", "novelty",
                                                       "ndcg10", "recall10", "mrr10", "candidate_recall")}
                                     for m in oof[best]]
    return out


def folds_n(folds):
    return len(next(iter(folds.values())))


def refit(name, spec, data, cfg):
    cvres = json.loads((ROOT / "results" / "cv" / f"{name}.json").read_text(encoding="utf-8"))
    lam = cvres["chosen_lambda"]
    recs = restrict(data.records("train", spec["cache"]), spec["candidates"])
    info = {"name": name, "lambda": lam, "seeds": {}}
    for seed in cfg["seeds"]:
        m = fit(recs, spec, lam, seed, cfg)
        m.update(name=name, spec=spec, candidates=spec["candidates"], cache=spec["cache"])
        path = ROOT / "checkpoints" / name / f"seed{seed}.json"
        dump(path, m)
        info["seeds"][seed] = {k: m[k] for k in ("converged", "iterations", "training_seconds", "eligible_queries",
                                                "excluded_queries", "training_instances", "objective_final")}
        print(f"  {name} seed {seed}: converged {m['converged']}, {m['training_seconds']:.1f}s", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--stage", choices=["cv", "refit", "cv-baselines"], required=True)
    ap.add_argument("--names", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    folds = json.loads(rooted(cfg["folds"]).read_text(encoding="utf-8"))["folds"]
    data = Data(cfg["data_root"])
    allspecs = specs()
    if a.stage == "cv-baselines":
        recs = with_folds(data.records("train"), folds)
        out = {}
        for r in recs:
            r["_lists"] = baseline_lists(r)
        for sysname in ("S1_bm25_current", "S2_bm25_history", "S3_bm25_prev_questions"):
            pt = [dict(turn_metrics(r, [data.ids[r["row"]["domain"]][j] for j in r["_lists"][sysname]]), fold=r["fold"])
                  for r in recs]
            fm = [macro([m for m in pt if m["fold"] == k]) for k in range(folds_n(folds))]
            out[sysname] = {"fold_macro_ndcg10": fm, "mean": float(np.mean(fm)), "sd": float(np.std(fm, ddof=1)),
                            "train_macro_ndcg10": macro(pt), "train_per_domain": per_domain(pt),
                            "oof_per_turn": [{k: m[k] for k in ("qid", "domain", "conv_id", "turn", "fold", "novelty", "ndcg10")} for m in pt]}
        dump(ROOT / "results" / "cv" / "baselines.json", out)
        print(json.dumps({k: (v["mean"], v["sd"], v["train_macro_ndcg10"]) for k, v in out.items()}, indent=1))
        return
    for name in a.names:
        t0 = time.perf_counter()
        if a.stage == "cv":
            res = cv(name, allspecs[name], data, folds, cfg)
            dump(ROOT / "results" / "cv" / f"{name}.json", res)
            print(f"{name}: chosen lambda {res['chosen_lambda']}  " +
                  "  ".join(f"{l}: {v['mean']:.4f}+-{v['sd']:.4f}" for l, v in res["per_lambda"].items()) +
                  f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
        else:
            info = refit(name, allspecs[name], data, cfg)
            dump(ROOT / "results" / "fits" / f"{name}.json", info)


if __name__ == "__main__":
    main()
