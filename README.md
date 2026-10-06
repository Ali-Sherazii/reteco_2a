# RETECO sub-track 2a: Assignment 1 baselines (v2, Modal)

Conversational retrieval for SemEval-2027 Task 1 (RETECO), sub-track 2a only.
Runs on a Modal GPU, driven from VS Code.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt
modal setup                                         # log in once
modal run modal_app.py                              # all steps; resumable
modal volume get --force reteco-2a outputs/reteco_2a_results_v2.zip results_v2/
```

Or open `RETECO_2a_modal.ipynb` in VS Code and run the cells in order (same commands, plus a results summary).

Steps: `smoke` → `download` → `eda` → `classical` (CPU) → `dense` (GPU) → `leak` → `evaluate` → `errors` → `package`.
Run one with `modal run modal_app.py --step <name>`. Use `modal run -d ...` for long steps so they survive a disconnect.
The optional GPU step `rerank` adds another cross-encoder over the hybrid runs already on the volume
(`--rerank-model`, `--ce-name`, `--ce-query`; notebook section 4b runs the four variants).

## Analysis files

`analysis/manual_t2_ltr_lr_labelled.csv` holds the manual labels of the 40 sampled development failures.
After unpacking the results zip (notebook section 6):

```bash
python -m src.error_analysis --tally analysis/manual_t2_ltr_lr_labelled.csv --out results_v2   # label counts
python -m src.report_tables --out results_v2       # extra LaTeX macros and the per-domain dataset table
```

## What changed since run 1

Correct bootstrap (conversation-level, macro, no dropped topics), fp32 dense scores, a 512-token dense window
that keeps the newest history, a cross-encoder that sees the newest history and keeps the full list, a doc-id
leak probe, and error analysis on the best system chosen by train score.
