"""Run the RETECO 2a pipeline on Modal (GPU in the cloud), driven from VS Code.

One-time setup (in the VS Code terminal, inside this folder):
    pip install modal
    modal setup                      # opens a browser to log in

Run everything (each step resumes if re-run):
    modal run modal_app.py                          # all steps, cross-encoder on, L4 GPU
    modal run modal_app.py --step dense             # a single step
    modal run modal_app.py --step dense --gpu A10G  # other GPU
    modal run modal_app.py --no-rerank              # skip the cross-encoder
    modal run modal_app.py --step rerank --rerank-model BAAI/bge-reranker-base         --ce-name ce_bge --ce-query user_turns      # one more cross-encoder over the hybrid runs

Get the results back to your computer:
    modal volume get reteco-2a outputs/reteco_2a_results_v2.zip .

Everything (data, BM25 index cache, embeddings, runs, results) lives on the Modal Volume
`reteco-2a`, so a crash or a closed laptop loses nothing: run the same command again.
Steps: download, eda, classical (CPU) -> dense (GPU) -> leak, evaluate, errors, package (CPU).
"""
from __future__ import annotations

import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/root/proj"
WORK = "/vol"                      # pipeline work dir: /vol/reteco_data, /vol/outputs, /vol/RETECO

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install_from_requirements(os.path.join(HERE, "requirements.txt"))
    .env({"HF_HOME": f"{WORK}/hf_cache", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "USE_TF": "0", "TRANSFORMERS_NO_TF": "1", "PYTHONIOENCODING": "utf-8"})
    .add_local_dir(os.path.join(HERE, "src"), f"{PROJ}/src")
    .add_local_dir(os.path.join(HERE, "scripts"), f"{PROJ}/scripts")
    .add_local_dir(os.path.join(HERE, "configs"), f"{PROJ}/configs")
    .add_local_dir(os.path.join(HERE, "tests"), f"{PROJ}/tests")
    .add_local_dir(os.path.join(HERE, "splits"), f"{PROJ}/splits")
    .add_local_file(os.path.join(HERE, "results", "data_manifest.json"), f"{PROJ}/results/data_manifest.json")
    .add_local_file(os.path.join(HERE, "pipeline.py"), f"{PROJ}/pipeline.py")
)
vol = modal.Volume.from_name("reteco-2a", create_if_missing=True)
app = modal.App("reteco-2a", image=image)

# ------------------------------------------------------------- Assignment 3 steps ---
# Everything A3 writes on the volume lives under /vol/a3. The label-free feature cache is built
# locally (CPU) and uploaded once:  modal volume put reteco-2a work/features/main a3/features/main
A3 = f"{WORK}/a3"
_D = ["--data", f"{A3}/reteco_data"]
A3_STEPS = {
    "download3": [["scripts/download_data.py", *_D, "--manifest", f"{A3}/data_manifest.json"],
                  ["scripts/download_data.py", *_D, "--manifest", "results/data_manifest.json", "--check-only"]],
    "smoke_gpu": [["scripts/smoke_gpu.py", "--work", "/tmp/smoke"]],
    "dense3": [["scripts/dense.py", "--config", "configs/dense.json", "--tag", "e5_frozen", *_D,
                "--features-dir", f"{A3}/features/main", "--out", f"{A3}/dense"]],
    "dense_ft_select": [["scripts/finetune_e5.py", "--stage", "select", *_D, "--features-dir", f"{A3}/features/main",
                         "--dense-dir", f"{A3}/dense", "--results-dir", f"{A3}/results/finetune"]],
    "dense_ft_final": [["scripts/finetune_e5.py", "--stage", "final", *_D, "--features-dir", f"{A3}/features/main",
                        "--dense-dir", f"{A3}/dense", "--results-dir", f"{A3}/results/finetune",
                        "--model-out", f"{A3}/models/e5_ft"]],
    "dense_ft_retrieve": [["scripts/dense.py", "--config", "configs/dense.json", "--tag", "e5_ft", *_D,
                           "--model-path", f"{A3}/models/e5_ft", "--no-ce",
                           "--features-dir", f"{A3}/features/main", "--out", f"{A3}/dense"]],
}
A3_STEPS["dense_ft_finish"] = A3_STEPS["dense_ft_final"] + A3_STEPS["dense_ft_retrieve"]
A3_GPU = {"dense3", "dense_ft_select", "dense_ft_final", "dense_ft_retrieve", "dense_ft_finish"}


def _a3(step: str):
    import subprocess
    import sys
    import time
    os.chdir(PROJ)
    for cmd in A3_STEPS[step]:
        t0 = time.time()
        print("$ python " + " ".join(cmd), flush=True)
        subprocess.run([sys.executable, *cmd], check=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)
        vol.commit()


@app.function(volumes={WORK: vol}, cpu=4, memory=16384, timeout=2 * 3600)
def a3_cpu(step: str):
    _a3(step)


@app.function(volumes={WORK: vol}, gpu="L4", cpu=8, memory=32768, timeout=6 * 3600)
def a3_gpu(step: str):
    import subprocess
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    _a3(step)


def _run(step: str, dense_model: str, rerank: bool, rerank_model: str, ce_name: str, ce_query: str):
    import sys
    os.chdir(PROJ)
    sys.path.insert(0, PROJ)
    import pipeline
    pipeline.run_step(step, WORK, dense_model, rerank, rerank_model, after_each=vol.commit,
                      ce_name=ce_name, ce_query=ce_query)
    vol.commit()


@app.function(volumes={WORK: vol}, cpu=8, memory=32768, timeout=6 * 3600)
def cpu_step(step: str, dense_model: str, rerank: bool, rerank_model: str, ce_name: str, ce_query: str):
    _run(step, dense_model, rerank, rerank_model, ce_name, ce_query)


@app.function(volumes={WORK: vol}, gpu="L4", cpu=8, memory=32768, timeout=6 * 3600)
def gpu_step(step: str, dense_model: str, rerank: bool, rerank_model: str, ce_name: str, ce_query: str):
    import subprocess
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    _run(step, dense_model, rerank, rerank_model, ce_name, ce_query)


@app.local_entrypoint()
def main(step: str = "all", gpu: str = "L4", no_rerank: bool = False,
         dense_model: str = "intfloat/e5-small-v2",
         rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
         ce_name: str = "ce_rerank", ce_query: str = "hist_tail", a3: str = "", spawn: bool = False):
    if a3:   # Assignment 3: modal run modal_app.py --a3 <step>   (use -d for GPU steps)
        for s in a3.split(","):
            print(f"\n===== a3/{s} =====", flush=True)
            fn = a3_gpu if s in A3_GPU else a3_cpu
            if spawn:   # with -d the step runs to completion even if this local process exits
                print("spawned", fn.spawn(s).object_id, flush=True)
            else:
                fn.remote(s)
        return
    import pipeline  # local import only for the step list
    steps = ["smoke"] + pipeline.STEPS if step == "all" else [step]
    for s in steps:
        print(f"\n===== {s} =====", flush=True)
        if s in pipeline.GPU_STEPS:
            fn = gpu_step.with_options(gpu=gpu) if gpu != "L4" else gpu_step
        else:
            fn = cpu_step
        fn.remote(s, dense_model, not no_rerank, rerank_model, ce_name, ce_query)
    print("\nDone. Download with:\n  modal volume get reteco-2a outputs/reteco_2a_results_v2.zip .")
