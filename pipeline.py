"""RETECO sub-track 2a pipeline, v2. One entry point used by Modal (modal_app.py) and by local runs.

Steps (run in this order; each is resumable):
  download   Track 2 data from Hugging Face (+ organisers' starter kit from GitHub)
  smoke      1-minute end-to-end test on the organisers' sample data (no GPU)
  eda        selective EDA -> outputs/eda/eda_figures.pdf, eda_stats.json, eda_macros.tex
  classical  Baseline A: BM25 query variants + LR feature re-ranker (CPU)
  dense      Baseline B: E5 dense, hybrid RRF, cross-encoder re-rank (GPU)
  rerank     optional, not in `all`: one more cross-encoder variant over the hybrid runs on disk
             (GPU; --rerank-model, --ce-name, --ce-query)
  leak       doc-id leak probe -> INVALID run leak_idprior + results/leak_stats.json
  evaluate   official nDCG@10, bootstrap, tables/macros for the report
  errors     error analysis on the best system by TRAIN score
  package    zip everything the report needs -> outputs/reteco_2a_results_v2.zip

Local use (CPU smoke test or any machine with the data):
  python pipeline.py --step smoke --work ./work
  python pipeline.py --step all   --work ./work            # needs a GPU for `dense`
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["download", "eda", "classical", "dense", "leak", "evaluate", "errors", "package"]
GPU_STEPS = {"dense", "rerank"}


def sh(args, cwd=HERE):
    """Run `python <args>` with live output; raise on failure."""
    cmd = [sys.executable] + [str(x) for x in args]
    print("\n$ python " + " ".join(str(x) for x in args), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode:
        raise RuntimeError(f"failed (exit {r.returncode}): python {' '.join(map(str, args))}")
    print(f"  ({time.time() - t0:.0f}s)", flush=True)


def domains(data):
    t2 = os.path.join(data, "track2_recor")
    return sorted(d for d in os.listdir(t2) if os.path.isdir(os.path.join(t2, d)))


def run_step(step, work, dense_model="intfloat/e5-small-v2", rerank=True,
             rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2", after_each=None,
             ce_name="ce_rerank", ce_query="hist_tail"):
    data, out, kit = (os.path.join(work, x) for x in ("reteco_data", "outputs", "RETECO"))
    os.makedirs(out, exist_ok=True)
    done = after_each or (lambda: None)
    D = ["--data", data, "--out", out]
    CE = ["--rerank-model", rerank_model, "--ce-name", ce_name, "--ce-query", ce_query]

    if step == "download":
        from huggingface_hub import snapshot_download
        snapshot_download("DataScience-UIBK/RETECO-SemEval2027", repo_type="dataset", local_dir=data,
                          allow_patterns=["track2_recor/*", "*.json", "*.md"])
        if not os.path.exists(kit):
            subprocess.run(["git", "clone", "-q", "https://github.com/DataScienceUIBK/RETECO.git", kit], check=True)
        print("domains:", domains(data))
    elif step == "smoke":
        if not os.path.exists(kit):
            subprocess.run(["git", "clone", "-q", "https://github.com/DataScienceUIBK/RETECO.git", kit], check=True)
        smoke(os.path.join(kit, "docs", "sample_data"))
    elif step == "eda":
        sh(["-m", "src.eda", "--tracks", "2", "--data", data, "--out", os.path.join(out, "eda")])
    elif step == "classical":
        for dom in domains(data):
            sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--systems", "bm25", "ltr",
                "--domains", dom, "--skip-done", "--no-ltr-train"]); done()
        sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--ltr-train-only"]); done()
    elif step == "dense":
        systems = ["bm25", "dense", "hybrid"] + (["rerank"] if rerank else [])
        for dom in domains(data):
            # bm25 is recomputed in-process (index is cached) because hybrid fuses it in memory
            sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--systems", *systems,
                "--dense-model", dense_model, *CE, "--domains", dom, "--skip-done"]); done()
    elif step == "rerank":
        for dom in domains(data):
            sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--systems", "rerank", *CE,
                "--domains", dom, "--skip-done"]); done()
    elif step == "leak":
        sh(["-m", "src.leak_probe", *D])
    elif step == "evaluate":
        sh(["-m", "src.evaluate", *D])
    elif step == "errors":
        sh(["-m", "src.error_analysis", *D, "--t2-system", "auto"])
    elif step == "package":
        z = os.path.join(out, "reteco_2a_results_v2.zip")
        skip_dirs = {"cache", "ltr_feats"}          # large and rebuildable
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(out):
                dirs[:] = [d for d in dirs if d not in skip_dirs]
                for f in files:
                    if f.endswith(".zip"):
                        continue
                    p = os.path.join(root, f)
                    zf.write(p, os.path.relpath(p, out))
        print(z, round(os.path.getsize(z) / 1e6, 1), "MB")
    else:
        raise ValueError(step)
    done()


def smoke(sample_dir):
    """End-to-end test on a tiny stand-in built from the organisers' sample (CPU, ~1 min)."""
    w = tempfile.mkdtemp()
    data, out = os.path.join(w, "data"), os.path.join(w, "out")
    sh(["tests/make_mini_release.py", "--sample", sample_dir, "--out", data])
    shutil.rmtree(os.path.join(data, "track1_tempo"), ignore_errors=True)
    D = ["--data", data, "--out", out]
    sh(["-m", "src.eda", "--tracks", "2", "--data", data, "--out", os.path.join(out, "eda"), "--n-neg", "300"])
    for dom in domains(data):
        sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--systems", "bm25", "ltr", "--domains", dom,
            "--skip-done", "--no-ltr-train", "--ltr-k", "50"])
    sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--ltr-train-only", "--ltr-k", "50"])
    for dom in domains(data):
        sh(["-m", "src.run_baselines", "--tracks", "2", *D, "--systems", "bm25", "dense", "hybrid",
            "--dense-model", "debug-tfidf-svd", "--domains", dom, "--skip-done"])
    sh(["-m", "src.leak_probe", *D])
    sh(["-m", "src.evaluate", *D])
    sh(["-m", "src.error_analysis", *D, "--t2-system", "auto"])
    print("SMOKE TEST PASSED  (scratch dir:", w, ")")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", help="one of " + ", ".join(["all", "smoke"] + STEPS + ["rerank"]))
    ap.add_argument("--work", default=os.path.join(HERE, "work"))
    ap.add_argument("--dense-model", default="intfloat/e5-small-v2")
    ap.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--ce-name", default="ce_rerank")
    ap.add_argument("--ce-query", default="hist_tail", choices=["hist_tail", "user_turns"])
    a = ap.parse_args()
    for s in (STEPS if a.step == "all" else [a.step]):
        run_step(s, a.work, a.dense_model, not a.no_rerank, a.rerank_model,
                 ce_name=a.ce_name, ce_query=a.ce_query)
