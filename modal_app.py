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
    .pip_install(
        "numpy>=1.26", "scipy>=1.11", "pandas>=2.1", "scikit-learn>=1.4", "matplotlib>=3.8",
        "nltk>=3.8", "pytrec-eval-terrier>=0.5.6", "huggingface_hub>=0.24",
        "sentence-transformers>=3.0", "torch>=2.1",
    )
    .env({"HF_HOME": f"{WORK}/hf_cache", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "USE_TF": "0", "TRANSFORMERS_NO_TF": "1", "PYTHONIOENCODING": "utf-8"})
    .add_local_dir(os.path.join(HERE, "src"), f"{PROJ}/src")
    .add_local_dir(os.path.join(HERE, "tests"), f"{PROJ}/tests")
    .add_local_file(os.path.join(HERE, "pipeline.py"), f"{PROJ}/pipeline.py")
)
vol = modal.Volume.from_name("reteco-2a", create_if_missing=True)
app = modal.App("reteco-2a", image=image)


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
         ce_name: str = "ce_rerank", ce_query: str = "hist_tail"):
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
