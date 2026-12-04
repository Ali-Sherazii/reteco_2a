# RETECO sub-track 2a: conversational passage retrieval (Assignments 1 to 3)

SemEval-2027 Task 1 (RETECO), sub-track 2a. This repository started as the Assignment 1
baseline pipeline. On the `a3` branch it also holds the Assignment 2 method (Drift-PR) and
the Assignment 3 experiments.

**Status: Phase 0 complete (code merged, A2 pilot reproduced, tests pass). Phase 1 and later
have not run yet.** The final README with the full execution order comes in Phase 9.

## Layout

```
src/          shared code: data loading, one BM25 (two named configurations), one nDCG,
              Drift-PR candidates/features (drift.py), ranking heads (ranking.py), folds,
              plus the Assignment 1 modules (eda, run_baselines, evaluate, error_analysis, ...)
scripts/      entry points (Phase 0: run_pilot, compare_pilot, verify_pilot,
              check_a1_bm25, compare_bm25_configs)
configs/      one JSON per experiment; nothing hard-coded in scripts
tests/        pytest suite on the mini release built from the organisers' sample data
results/      small JSON outputs (committed)
runs/         TREC runs (committed while small)
checkpoints/  linear heads (a few KB each)
docs/         a2_pilot_reference/: the saved Assignment 2 pilot outputs used as the reference
splits/ paper/ slides/ demo/ tables/   filled in later phases
DEVIATIONS.md protocol deviations and open questions
```

## Set-up (Python 3.11)

```bash
uv venv --python 3.11 .venv                  # or: python3.11 -m venv .venv
uv pip install --python .venv -r requirements.txt
git clone https://github.com/DataScienceUIBK/RETECO.git work/RETECO   # sample data for tests
```

The data is not redistributed. Download RETECO v1.1 at the pinned revision
`c21e10ba8aa60eaa201f60fc4604364469c5ec17` from the Hugging Face dataset
`DataScience-UIBK/RETECO-SemEval2027` into `work/reteco_data/` (same layout as the release).
Phase 0 needs only `track2_recor/drones`.

## Phase 0 checks

Windows paths are shown (`.venv\Scripts\python`); on Linux or macOS use `.venv/bin/python`.

```bash
.venv\Scripts\python -m pytest tests -q                                   # unit tests
.venv\Scripts\python scripts\run_pilot.py --config configs\pilot_drones.json
.venv\Scripts\python scripts\compare_pilot.py      # diff against docs/a2_pilot_reference
.venv\Scripts\python scripts\verify_pilot.py       # replay all 18 checkpoints, leakage checks
.venv\Scripts\python scripts\check_a1_bm25.py --a1-runs <A1 archive>/runs/t2 --domains drones
.venv\Scripts\python scripts\compare_bm25_configs.py --domains drones --out results\bm25_config_train_drones.json
```

| Output | What it shows |
|---|---|
| `results/pilot/reproduction_diff.json` | A2 Table 6 reproduced: identical rankings, per-turn metrics, seeds, bootstrap |
| `results/pilot/verification.json` | 8/8 checks: every checkpoint replays its saved ranking, pytrec_eval agreement, first-turn prior |
| `results/a1_reproduction/bm25_check.json` | the `a1` BM25 configuration matches A1's archived Drones runs |
| `results/bm25_config_train_drones.json` | `a1` vs `a2` BM25 on Drones training turns (input to open question Q1) |

## Assignment 1 pipeline (unchanged entry points)

```bash
modal setup                               # once
modal run modal_app.py                    # A1 steps: download, eda, classical, dense, leak, evaluate, errors, package
python pipeline.py --step smoke --work ./work   # 1-minute CPU end-to-end test on the mini release
```

`analysis/manual_t2_ltr_lr_labelled.csv` holds the manual labels of A1's 40 sampled development
failures. The Modal image now installs `requirements.txt`, and also mounts `scripts/` and
`configs/` for the A3 steps added in later phases.
