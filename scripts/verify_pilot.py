"""Independent checks of the pilot outputs: metric sanity, checkpoint replay, leakage guards.

    python scripts/verify_pilot.py [--results results/pilot]

Every saved checkpoint is reloaded and must regenerate its saved TREC ranking exactly from
the cached validation features, without refitting.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.drift import FEATURES, rank  # noqa: E402
from src.metrics import query_metrics  # noqa: E402
from src.ranking import fit_ranker, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/pilot")
    ap.add_argument("--runs", default="runs/pilot")
    ap.add_argument("--checkpoints", default="checkpoints/pilot")
    a = ap.parse_args()
    res, runs_dir, ck_dir = ROOT / a.results, ROOT / a.runs, ROOT / a.checkpoints
    s = json.loads((res / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((res / "validation_meta.json").read_text(encoding="utf-8"))
    xs = np.load(res / "validation_features.npz")
    checks = {}

    checks["ndcg_hand_case"] = abs(query_metrics(["bad", "gold"], {"gold": 1})["ndcg10"] - 1 / math.log2(3)) < 1e-12
    checks["recall_ignores_repeats"] = query_metrics(["gold", "gold"], {"gold": 1})["recall10"] == 1
    checks["groups_disjoint"] = not set(s["data"]["fit_conversations"]) & set(s["data"]["validation_conversations"])
    checks["all_heads_converged"] = all(v["converged"] for v in s["models"].values())
    checks["pytrec_eval_agreement"] = s["checks"]["scorer_max_difference"] < 1e-12

    replay = {}
    for key in s["models"]:
        m = json.loads((ck_dir / f"{key}.json").read_text(encoding="utf-8"))
        system = key.rsplit("_seed", 1)[0]
        saved = {}
        for line in (runs_dir / f"{key}.trec").read_text(encoding="utf-8").splitlines():
            q, _, d, _, _, _ = line.split()
            saved.setdefault(q, []).append(d)
        replay[key] = all([r["ids"][j] for j in rank(predict(m, xs[f"x{i}"]), 100)] == saved[r["row"]["raw_qid"]]
                          for i, r in enumerate(meta))
        assert system in s["config"]["systems"]
    checks["checkpoint_replay_all"] = all(replay.values())

    first = [i for i, r in enumerate(meta) if r["row"]["turn_id"] == 1]
    checks["first_turn_prior_zero_novelty_one"] = all(
        np.all(xs[f"x{i}"][:, FEATURES.index("prior")] == 0) and np.all(xs[f"x{i}"][:, FEATURES.index("gated_prior")] == 0)
        and meta[i]["novelty"] == 1.0 for i in first)

    x = np.zeros((3, len(FEATURES)))
    x[:, 0] = [2, 0, -1]
    x[:, 1] = [1, .5, .1]
    rec = [{"x": x, "y": np.array([1., 0., 0.]), "row": {"domain": "test"}}]
    m1, m2 = fit_ranker(rec, s["config"], 42), fit_ranker(rec, s["config"], 42)
    checks["fixed_seed_refit_identical"] = m1["weights"] == m2["weights"] and rank(predict(m1, x))[0] == 0

    checks = {k: bool(v) for k, v in checks.items()}
    out = {"checks": checks, "checks_passed": sum(checks.values()), "checks_total": len(checks),
           "checkpoints_replayed": len(replay), "first_turns_checked": len(first),
           "metric_agreement_max_abs_diff": s["checks"]["scorer_max_difference"]}
    (res / "verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
