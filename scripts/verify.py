"""Independent end-to-end checks of the Assignment 3 results -> results/verification.json.

    python scripts/verify.py

1. every input file matches the SHA-256 manifest;
2. folds are disjoint, cover the training conversations and contain no dev conversation;
3. every system was scored on dev exactly once (scoring log), with the logged checkpoint hashes;
4. the metric agrees with pytrec_eval on every turn of every scored run;
5. every saved linear head, reloaded, regenerates its committed dev TREC run exactly;
6. every TREC run has at most 100 unique IDs per topic and strictly decreasing scores;
7. every \\R{key} used in the paper and the slides is defined in the generated macros;
8. the Assignment 2 pilot verification passed.
"""
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, rooted  # noqa: E402
from src.experiment import Data, ranking, restrict  # noqa: E402
from src.folds import check_folds  # noqa: E402
from src.ranking import digest, dump  # noqa: E402

R = ROOT / "results"


def trec(path):
    runs = {}
    for line in gzip.open(path, "rt", encoding="utf-8"):
        q, _, d, r, s, _ = line.split()
        runs.setdefault(q, []).append((int(r), d, float(s)))
    return runs


def main():
    cfg = load_config("configs/main.json")
    checks, detail = {}, {}

    man = json.loads((R / "data_manifest.json").read_text(encoding="utf-8"))["files"]
    data = rooted(cfg["data_root"])
    bad = [k for k, v in man.items() if not (data / k).exists() or digest(data / k) != v["sha256"]]
    checks["input_hashes"], detail["input_files"] = not bad, {"checked": len(man), "mismatched": bad}

    folds = json.loads(rooted(cfg["folds"]).read_text(encoding="utf-8"))["folds"]
    from src.data import load_turns
    tr = {d: sorted({r["conv_id"] for r in load_turns(str(data), d, "train")[0]}) for d in folds}
    dv = {d: {r["conv_id"] for r in load_turns(str(data), d, "dev")[0]} for d in folds}
    try:
        check_folds(folds, tr)
        ok = not any(set(c for p in folds[d] for c in p) & dv[d] for d in folds)
    except ValueError:
        ok = False
    checks["folds_disjoint_complete_train_only"] = ok

    log = json.loads((R / "dev" / "scoring_log.json").read_text(encoding="utf-8"))
    names = [e["name"] for e in log]
    systems = sorted(p.stem for p in (R / "dev" / "systems").glob("*.json"))
    checks["dev_scored_once_per_system"] = (len(names) == len(set(names)) and sorted(names) == systems
                                            and not any("rescore_reason" in e for e in log))
    detail["dev_scoring"] = {"systems": len(systems), "log_entries": len(log)}

    worst = 0.0
    for n in systems:
        s = json.loads((R / "dev" / "systems" / f"{n}.json").read_text(encoding="utf-8"))
        worst = max([worst] + [r["pytrec_max_abs_diff"] for r in s["per_seed"]])
    checks["pytrec_eval_agreement"], detail["pytrec_max_abs_diff"] = worst < 1e-12, worst

    specs = json.loads((ROOT / "configs" / "systems.json").read_text(encoding="utf-8"))
    specs = {**specs["systems"], **specs["ablations"]}
    logged = {e["name"]: e["checkpoint_sha256"] for e in log}
    d = Data(cfg["data_root"], splits=("dev",))
    cache, replay = {}, {}
    for n, spec in specs.items():
        recs = restrict(cache.setdefault(spec["cache"], d.records("dev", spec["cache"])), spec["candidates"])
        for seed in cfg["seeds"]:
            ck = ROOT / "checkpoints" / n / f"seed{seed}.json"
            model = json.loads(ck.read_text(encoding="utf-8"))
            same_hash = logged.get(n, {}).get(str(seed)) == digest(ck)
            saved = {}
            for dom in d.domains:
                for q, rows in trec(ROOT / "runs" / "dev" / n / f"seed{seed}" / f"{dom}.trec.gz").items():
                    saved[(dom, q)] = [x for _, x, _ in sorted(rows)]
            same = all(ranking(model, r) == saved[(r["row"]["domain"], r["row"]["raw_qid"])] for r in recs)
            replay[f"{n}/seed{seed}"] = same and same_hash
    checks["checkpoint_replay_and_hash"] = all(replay.values())
    detail["checkpoints_replayed"] = len(replay)

    fmt_ok, nfiles = True, 0
    for p in (ROOT / "runs" / "dev").rglob("*.trec.gz"):
        nfiles += 1
        for q, rows in trec(p).items():
            rows.sort()
            ids = [x for _, x, _ in rows]
            sc = [s for _, _, s in rows]
            if len(ids) > 100 or len(set(ids)) != len(ids) or any(a <= b for a, b in zip(sc, sc[1:])):
                fmt_ok = False
    checks["trec_format"], detail["trec_files"] = fmt_ok, nfiles

    defined = set(re.findall(r"\\@namedef\{res@([^}]*)\}", (ROOT / "paper" / "macros.tex").read_text(encoding="utf-8")))
    used = set()
    for f in [ROOT / "paper" / "main.tex", *(ROOT / "slides").glob("*.tex")]:
        used |= set(re.findall(r"\\R\{([^}]*)\}", f.read_text(encoding="utf-8")))
    missing = sorted(used - defined)
    checks["all_used_macros_defined"], detail["macros"] = not missing, {"used": len(used), "defined": len(defined),
                                                                        "missing": missing}

    pv = json.loads((R / "pilot" / "verification.json").read_text(encoding="utf-8"))
    checks["a2_pilot_verification"] = pv["checks_passed"] == pv["checks_total"]

    checks = {k: bool(v) for k, v in checks.items()}
    out = {"checks": checks, "passed": sum(checks.values()), "total": len(checks), "detail": detail}
    dump(R / "verification.json", out)
    print(json.dumps(out, indent=1))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
