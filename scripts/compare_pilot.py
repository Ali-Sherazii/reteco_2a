"""Diff the merged-code pilot against the saved Assignment 2 pilot outputs.

    python scripts/compare_pilot.py [--reference docs/a2_pilot_reference] [--new results/pilot]

"Reproduced" means: identical data statistics, identical per-turn metrics for every system
and seed, identical rankings in every TREC file, identical bootstrap interval. Checkpoint
coefficients and features are compared numerically and their largest difference reported;
they can differ in the last bits across platforms (BLAS/libm) without changing any ranking.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def trec_lists(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        q, _, d, r, s, _ = line.split()
        out.setdefault(q, []).append((int(r), d, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="docs/a2_pilot_reference")
    ap.add_argument("--new", default="results/pilot")
    ap.add_argument("--new-runs", default="runs/pilot")
    a = ap.parse_args()
    ref_dir, new_dir, runs_dir = ROOT / a.reference, ROOT / a.new, ROOT / a.new_runs
    ref = json.loads((ref_dir / "summary.json").read_text(encoding="utf-8"))
    new = json.loads((new_dir / "summary.json").read_text(encoding="utf-8"))
    rep = {"reference": a.reference, "new": a.new}

    rep["data_identical"] = ref["data"] == new["data"]
    sys_diff = {}
    for name in ref["systems"]:
        rs, ns = ref["systems"][name], new["systems"].get(name)
        if ns is None:
            sys_diff[name] = "missing"
            continue
        agg = {k: (rs[k], ns[k]) for k in rs if k != "per_query" and rs[k] != ns[k]}
        turns = [i for i, (x, y) in enumerate(zip(rs["per_query"], ns["per_query"])) if x != y]
        if agg or turns or len(rs["per_query"]) != len(ns["per_query"]):
            sys_diff[name] = {"aggregate": agg, "per_turn_rows_differing": turns}
    rep["systems_compared"] = len(ref["systems"])
    rep["systems_with_metric_differences"] = sys_diff
    rep["seed_summary_identical"] = ref["seed_summary"] == new["seed_summary"]
    rep["table6"] = {n: {"reference_mean": ref["seed_summary"][n]["mean"], "new_mean": new["seed_summary"][n]["mean"],
                         "reference_sd": ref["seed_summary"][n]["sd"], "new_sd": new["seed_summary"][n]["sd"]}
                     for n in ref["seed_summary"]}
    for b in ("bm25_current", "bm25_history"):
        rep["table6"][b] = {"reference": ref["systems"][b]["ndcg10"], "new": new["systems"][b]["ndcg10"]}
    rep["bootstrap"] = {"reference_ci95": ref["bootstrap"]["ci95"], "new_ci95": new["bootstrap"]["ci95"],
                        "reference_difference": ref["bootstrap"]["difference"], "new_difference": new["bootstrap"]["difference"],
                        "ci_identical": ref["bootstrap"]["ci95"] == new["bootstrap"]["ci95"],
                        "difference_identical": ref["bootstrap"]["difference"] == new["bootstrap"]["difference"]}

    trec = {}
    for p in sorted(ref_dir.glob("*.trec")):
        q = runs_dir / p.name
        if not q.exists():
            trec[p.name] = "missing"
            continue
        ra, nb = trec_lists(p), trec_lists(q)
        trec[p.name] = {"rankings_identical": ra == nb,
                        "bytes_identical": p.read_bytes() == q.read_bytes()}
    rep["trec_files"] = {"compared": len(trec),
                         "rankings_identical": sum(1 for v in trec.values() if isinstance(v, dict) and v["rankings_identical"]),
                         "bytes_identical": sum(1 for v in trec.values() if isinstance(v, dict) and v["bytes_identical"]),
                         "not_identical": [k for k, v in trec.items() if not (isinstance(v, dict) and v["rankings_identical"])]}

    ck = {}
    for key, m in ref["models"].items():
        n = new["models"][key]
        ck[key] = {"max_abs_weight_diff": max(abs(x - y) for x, y in zip(m["weights"], n["weights"])),
                   "max_abs_scale_diff": max(abs(x - y) for x, y in zip(m["scale"], n["scale"])),
                   "same_keep": m["keep"] == n["keep"], "same_iterations": m["iterations"] == n["iterations"],
                   "both_converged": m["converged"] and n["converged"],
                   "same_training_instances": m["training_instances"] == n["training_instances"]}
    rep["checkpoints"] = {"compared": len(ck),
                          "max_abs_weight_diff": max(v["max_abs_weight_diff"] for v in ck.values()),
                          "max_abs_scale_diff": max(v["max_abs_scale_diff"] for v in ck.values()),
                          "all_same_keep_iterations_instances": all(v["same_keep"] and v["same_iterations"] and v["same_training_instances"] for v in ck.values()),
                          "all_converged": all(v["both_converged"] for v in ck.values())}

    fr, fn = np.load(ref_dir / "validation_features.npz"), np.load(new_dir / "validation_features.npz")
    diffs = np.array([np.abs(fr[k] - fn[k]).max(axis=0) for k in fr.files])
    names = ref["models"]["proposed_seed42"]["features"]
    rep["features"] = {"turns": len(fr.files), "shapes_identical": all(fr[k].shape == fn[k].shape for k in fr.files),
                       "max_abs_diff_by_feature": {f: float(diffs[:, i].max()) for i, f in enumerate(names)},
                       "bit_identical_features": [f for i, f in enumerate(names) if diffs[:, i].max() == 0]}
    mr = json.loads((ref_dir / "validation_meta.json").read_text(encoding="utf-8"))
    mn = json.loads((new_dir / "validation_meta.json").read_text(encoding="utf-8"))
    rep["meta_identical"] = {k: all(x[k] == y[k] for x, y in zip(mr, mn)) for k in mr[0]}
    rep["scorer_max_difference"] = new["checks"]["scorer_max_difference"]
    rep["environment"] = {"reference": ref["environment"], "new": new["environment"]}

    rep["reproduced"] = (rep["data_identical"] and not sys_diff and rep["seed_summary_identical"]
                         and rep["bootstrap"]["ci_identical"] and not rep["trec_files"]["not_identical"]
                         and rep["checkpoints"]["all_same_keep_iterations_instances"] and rep["checkpoints"]["all_converged"]
                         and rep["scorer_max_difference"] == 0)
    (new_dir / "reproduction_diff.json").write_text(json.dumps(rep, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: rep[k] for k in ["reproduced", "data_identical", "systems_with_metric_differences",
                                          "seed_summary_identical", "bootstrap", "trec_files", "checkpoints",
                                          "features", "meta_identical", "scorer_max_difference"]}, indent=1))
    sys.exit(0 if rep["reproduced"] else 1)


if __name__ == "__main__":
    main()
