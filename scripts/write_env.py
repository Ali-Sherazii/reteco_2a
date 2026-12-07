"""Record the software and hardware environment -> results/env.json.

    python scripts/write_env.py
"""
import importlib.metadata as md
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cost import hardware  # noqa: E402

PKGS = ["numpy", "scipy", "scikit-learn", "nltk", "pytrec-eval-terrier", "pandas", "matplotlib", "huggingface_hub",
        "psutil", "pytest", "gradio", "pymupdf"]


def main():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    local = {}
    for p in PKGS:
        try:
            local[p] = md.version(p)
        except md.PackageNotFoundError:
            local[p] = None
    gpu = json.loads((ROOT / "results" / "gpu" / "dense_e5_frozen.json").read_text(encoding="utf-8"))
    req = [l.strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if "==" in l]
    out = {"git_commit_at_writing": commit, "working_tree_dirty": dirty,
           "local_cpu_runs": {"hardware": hardware(), "packages": local,
                              "used_for": "data audit, BM25, candidates, features, all linear heads, statistics, tables, figures"},
           "modal_gpu_runs": {"hardware": gpu["hardware"], "gpu": gpu.get("gpu"), "container": "8 CPU cores, 32 GiB",
                              "models": gpu["models"], "pinned_requirements": req,
                              "used_for": "S8-S10 encoding and re-ranking, S11 fine-tuning and retrieval"},
           "latex": "TeX Live (Debian bookworm) in a Modal CPU container via modal_latex.py"}
    (ROOT / "results" / "env.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("git_commit_at_writing", "working_tree_dirty")}))


if __name__ == "__main__":
    main()
