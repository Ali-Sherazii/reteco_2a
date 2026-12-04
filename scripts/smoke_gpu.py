"""End-to-end smoke test of the GPU pipeline (S8-S11) on the mini release; runs on CPU.

    python scripts/smoke_gpu.py --work /tmp/smoke

Uses the real E5 and MiniLM models on a ~200-passage corpus per domain, one training epoch
and batch 4. Numbers mean nothing; the test checks that every step runs and writes its outputs.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--sample", default=str(ROOT / "work" / "RETECO" / "docs" / "sample_data"))
    a = ap.parse_args()
    w = Path(a.work)
    w.mkdir(parents=True, exist_ok=True)
    if not Path(a.sample).exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/DataScienceUIBK/RETECO.git", str(w / "RETECO")], check=True)
        a.sample = str(w / "RETECO" / "docs" / "sample_data")
    data = w / "data"
    run("tests/make_mini_release.py", "--sample", a.sample, "--out", data, "--n-distract", "200")
    domains = sorted(p.name for p in (data / "track2_recor").iterdir() if p.is_dir())
    folds = {}
    for i, d in enumerate(domains):
        conv = json.loads((data / "track2_recor" / d / "benchmark_train.json").read_text(encoding="utf-8"))[0]["id"]
        folds[d] = [[str(conv)] if f == (0 if i == 0 else 1) else [] for f in range(5)]
    (w / "folds.json").write_text(json.dumps({"folds": folds}), encoding="utf-8")
    cfg = {"extends": "configs/finetune.json", "data_root": str(data), "cache_dir": str(w / "features"),
           "folds": str(w / "folds.json"), "dense_out": str(w / "dense"), "model_out": str(w / "model"),
           "max_epochs": 1, "batch_size": 4, "dense_batch_size": 32, "ce_batch_size": 16, "dense_depth": 100,
           "rrf_depth": 100}
    (w / "smoke.json").write_text(json.dumps(cfg), encoding="utf-8")
    c = str(w / "smoke.json")
    run("scripts/build_candidates.py", "--config", c, "--out", w / "candidates.json")
    run("scripts/dense.py", "--config", c, "--tag", "e5_frozen")
    run("scripts/finetune_e5.py", "--config", c, "--stage", "select", "--results-dir", w / "ft")
    run("scripts/finetune_e5.py", "--config", c, "--stage", "final", "--results-dir", w / "ft")
    run("scripts/dense.py", "--config", c, "--tag", "e5_ft", "--model-path", w / "model", "--no-ce")
    import numpy as np
    for tag in ("e5_frozen", "e5_ft"):
        for f in sorted((w / "dense" / tag).glob("*.npz")):
            z = np.load(f)
            print(tag, f.name, {k: z[k].shape for k in z.files})
    sel = json.loads((w / "ft" / "select.json").read_text(encoding="utf-8"))
    print("select epochs:", [(e["epoch"], round(e["mean_loss"], 4), round(e["fold0_macro_ndcg10"], 4)) for e in sel["epochs"]])
    print("SMOKE GPU PIPELINE PASSED")


if __name__ == "__main__":
    main()
