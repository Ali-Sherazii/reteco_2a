# RETECO sub-track 2a: novelty-gated history priors for conversational passage ranking

SemEval-2027 Task 1 (RETECO), sub-track 2a: rank passages from a domain corpus for every turn
of a conversation. This repository holds three assignments of one project (NUST SEECS, LLMs
course): the Assignment 1 baselines, the Assignment 2 method (Drift-PR) and the Assignment 3
study that runs the full Assignment 2 protocol on all eleven domains.

**Paper:** `paper/main.pdf` (Overleaf-ready source: `dist/paper_overleaf.zip`).
**Slides:** `slides/slides.pdf`, with speaker notes in `slides/slides_notes.pdf`.
**Demo:** `demo/` (Gradio app plus PNG fallback).
**One-page results summary:** `results/checkpoint2_summary.md`.

The result is a clean negative finding for the gating idea. History helps through the vocabulary
of the earlier answers, and fine-tuning helps dense retrieval, while the novelty-gated prior adds
nothing over the same pairwise ranker. Every number in the paper, the slides and the summary is
read from a file under `results/` through generated LaTeX macros; this README states none.

## Layout

```
configs/      one JSON per experiment (main, ablation A7, dense, fine-tuning, systems, pilot)
src/          shared code: data loading, BM25 (one index, configurations a1/a2), metrics and
              statistics, Drift-PR candidates and features, ranking heads, folds, cache
scripts/      one entry point per step (see the execution order below)
splits/       folds.json: five train-only folds per domain
results/      all measured outputs (JSON/CSV): data audit and manifest, candidates, fold search,
              fits, dev results per system, statistics, robustness, errors, cost, GPU reports, logs
runs/dev/     every dev TREC run: <system>/seed<s>/<domain>.trec.gz (top 100)
checkpoints/  every linear head (a few KB each); the fine-tuned E5 stays on the Modal volume
tables/       generated LaTeX tables          figures/  generated vector figures (+ previews)
paper/        ACL-style paper (main.tex, refs.bib, generated macros.tex)
slides/       Beamer slides (content.tex, slides.tex, slides_notes.tex)
demo/         Gradio demo (core.py, app.py), fallback renderer and screenshots
analysis/     error rubric (fixed before reading failures), the manual sample, the human
              labelling sheet and its instructions
docs/         A2 pilot reference outputs (course PDFs and the plan are kept out of git)
DEVIATIONS.md protocol deviations and decisions; SUBMISSION_CHECKLIST.md: evidence per item
```

## Set-up

Python 3.11 for all CPU steps:

```bash
uv venv --python 3.11 .venv                    # or: python3.11 -m venv .venv
uv pip install --python .venv -r requirements.txt
.venv/bin/python -m pip install gradio pymupdf openpyxl  # demo, PDF previews, label sheets
git clone https://github.com/DataScienceUIBK/RETECO.git work/RETECO   # sample data for tests
```

On Windows use `.venv\Scripts\python`. GPU steps and LaTeX builds run on Modal: install the
`modal` client, run `modal setup` once, and the volume `reteco-2a` is created on first use. No
token is stored in this repository.

The data is not redistributed. `scripts/download_data.py` fetches RETECO v1.1 Track 2 at the
pinned revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` into `work/reteco_data/` and checks it
against the SHA-256 hashes in `results/data_manifest.json`.

## Execution order

`scripts/reproduce_all.sh` runs every step below in order. Dev scoring refuses to score a system
twice (`results/dev/scoring_log.json`), so delete `results/dev/` before a full re-run.

| Phase | Command | Main outputs |
|---|---|---|
| 0 Tests and A2 pilot | `pytest tests`; `scripts/run_pilot.py`; `scripts/compare_pilot.py`; `scripts/verify_pilot.py` | `results/pilot/` |
| 1 Data and BM25 choice | `scripts/download_data.py`; `scripts/compare_bm25_configs.py` | `results/data_manifest.json`, `results/bm25_config_train.json` |
| 1 Audit and folds | `scripts/audit_data.py`; `scripts/make_folds.py` | `results/data_audit.json`, `splits/folds.json` |
| 1 Candidate cache | `scripts/build_candidates.py --config configs/main.json` (and `abl_a7_no_answers.json`) | `work/features/`, `results/candidates/` |
| 2-3 Linear heads | `scripts/fit_heads.py --stage cv-baselines / cv / refit` | `results/cv/`, `results/fits/`, `checkpoints/` |
| 2-3 Dev scoring | `scripts/score_dev.py --names ...` | `results/dev/systems/`, `runs/dev/` |
| 2 GPU (Modal) | `modal run -d modal_app.py --a3 dense3,dense_ft_select --spawn`, then `--a3 dense_ft_finish --spawn`; `scripts/fetch_gpu_outputs.sh` | `results/gpu/`, `work/dense/` |
| 4 Statistics | `scripts/summarize_dev.py`; `scripts/stats.py`; `scripts/cost.py` | `results/dev/main_table.json`, `results/stats/`, `results/robustness.json`, `results/cost.json` |
| 5 Errors | `scripts/error_analysis3.py`; `scripts/select_examples.py` | `results/errors/`, `analysis/manual_sample.csv` |
| 5 Human labels | `scripts/human_labels.py sheets`, then `import --labeller 1/2 <sheet>`, then `score` (DEVIATIONS.md D7) | `analysis/human_labels_30.*`, `analysis/adjudication.*`, `results/errors/human_agreement.json` |
| 7-8 Paper, slides | `scripts/make_tables.py`; `scripts/make_figures.py`; `modal run modal_latex.py`; `scripts/make_overleaf.py` | `tables/`, `figures/`, `paper/main.pdf`, `slides/*.pdf`, `dist/` |
| 8 Demo fallback | `demo/run_offline.py`, then `demo/screenshot_fallback.py` (Playwright, Edge or Chrome) | `demo/fallback/` |
| 9 Checks | `scripts/write_env.py`; `scripts/verify.py`; `scripts/check_numbers.py` | `results/env.json`, `results/verification.json`, `results/number_audit.json` |

Approximate runtimes are measured in `results/cost.json` (CPU) and `results/gpu/modal_steps.json`
(GPU): the CPU phases take minutes per step on a laptop, the GPU phases about two L4 hours.

## Where each table and figure comes from

| Paper element | Generator | Source files |
|---|---|---|
| Table 1 (data audit) | `make_tables.data_tables` | `results/data_audit.json`, `results/candidates/main.json` |
| Table 2 (main results), Table 8 (per domain) | `make_tables.main_tables` | `results/dev/main_table.json` |
| Table 3 (primary comparisons), Table 10 (folds) | `make_tables.stats_tables` | `results/stats/primary.json`, `results/stats/fold_variation.json` |
| Table 4 (ablations) | `make_tables.ablation_table` | `results/stats/ablations.json`, `results/ablations.json` |
| Table 5 (errors), Table 6 (examples) | `make_tables.error_tables`, `examples_table` | `results/errors/*.json`, `analysis/manual_sample.csv` |
| Table 7 (related work) | `make_tables.comparison_table` | `results/external_reference.json`, `results/dev/main_table.json` |
| Table 9 (coefficients), 11 (train-dev gap), 12 (cost) | `coef_table`, `gap_table`, `cost_table` | `checkpoints/`, `results/stats/split_gap.json`, `results/cost.json`, `results/gpu/` |
| Figures 2-5 | `scripts/make_figures.py` | `results/dev/systems/`, `results/stats/ablations.json`, `results/robustness.json` |
| Every number in the text | `paper/macros.tex` (generated by `make_tables.py`) | the files above |

## Demo

`python demo/app.py` starts a local Gradio app (http://127.0.0.1:7860) on the Drones and Politics
dev turns. It uses the saved Drift-PR checkpoint and a cached BM25 index, needs no GPU, no
credentials and no network, and states that it is not live training. See `demo/README.md`.

## Checkpoints

The linear heads are in `checkpoints/<system>/seed<s>.json` (feature order, scaler, weights,
lambda, seed, convergence, fit time, eligible and excluded queries). The fine-tuned E5 encoder
(S11) is kept on the Modal volume at `a3/models/e5_ft` and is not redistributed; it is
regenerated by the `dense_ft_select` and `dense_ft_finish` steps. It can be uploaded to the
Hugging Face Hub on request.

## Verification

`scripts/verify.py` checks the input hashes, the folds, one dev scoring per system, agreement
with pytrec_eval on every turn, that every saved head regenerates its committed run exactly, the
TREC format and that every macro used in the paper and the slides is defined.

## Data and licences

See `DATA_NOTICE.md`. Passage text is CC BY-SA 4.0 (Stack Exchange and BRIGHT sources); RETECO
annotations are CC BY 4.0. Short passage excerpts appear in tables, the manual sample and the demo
fallback with this attribution.

## Team

Ayesha Tariq (456571), Roshan Jalil (459766), Syed Ali Hassan Jaffri (463673), Muaz Waseem
(475468). Instructor: Dr. Mehwish Fatima, NUST SEECS.
