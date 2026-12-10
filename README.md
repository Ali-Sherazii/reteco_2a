# RETECO sub-track 2a: novelty-gated history priors for conversational passage ranking

SemEval-2027 Task 1 (RETECO), sub-track 2a: rank passages from a domain corpus for every turn
of a conversation. This repository holds three assignments of one project (NUST SEECS, LLMs
course): the Assignment 1 baselines, the Assignment 2 method (Drift-PR) and the Assignment 3
study that runs the full Assignment 2 protocol on all eleven domains.

**Paper:** `paper/main.pdf` (Overleaf-ready source: `dist/paper_overleaf.zip`).
**Slides:** `slides/slides.pdf` (presenting, with builds), `slides/slides_handout.pdf` (one page
per slide), `slides/slides_notes.pdf` (with speaker notes); `slides/PRESENTER_SCRIPT.md`, `slides/QA_PREP.md`.
**Demo:** `demo/` (Gradio app, offline check, Playwright screenshots, recording script).
**Changes in the final pass:** `CHANGES.md`. **One-page results summary:** `results/checkpoint2_summary.md`.

The result is a clean negative finding for the gating idea. History helps through the vocabulary
of the earlier answers, and fine-tuning helps dense retrieval, while the novelty-gated prior adds
nothing over the same pairwise ranker. Every number in the paper, the slides and the summary is
read from a file under `results/` through generated LaTeX macros; this README states no result,
only approximate runtimes taken from `results/cost.json` and `results/gpu/modal_steps.json`.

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
slides/       Beamer deck (slides.tex; slides_handout.tex and slides_notes.tex wrap it), chart
              script figs/make_figs.py, bundled Fira Sans (fonts/, OFL), generated macros.tex
demo/         Gradio demo (core.py, app.py), run_offline.py, screenshot_fallback.py, fallback/
analysis/     error rubric (fixed before reading failures), the manual sample, the human
              labelling sheet and its instructions, check_table6.py
docs/         A2 pilot reference outputs (course PDFs and the plan are kept out of git)
DEVIATIONS.md protocol deviations and decisions; SUBMISSION_CHECKLIST.md: evidence per item
```

## Set-up

Python 3.11 for all CPU steps:

```bash
uv venv --python 3.11 .venv                    # or: python3.11 -m venv .venv
uv pip install --python .venv -r requirements.txt
.venv/bin/python -m pip install -r demo/requirements.txt pymupdf openpyxl  # demo, PDF checks, label sheets
.venv/bin/python -m pip install playwright      # only for the demo screenshots (uses installed Edge/Chrome)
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

| Phase | Command | Main outputs | Time (approx.) |
|---|---|---|---|
| 0 Tests and A2 pilot | `pytest tests`; `scripts/run_pilot.py`; `scripts/compare_pilot.py`; `scripts/verify_pilot.py` | `results/pilot/` | minutes |
| 1 Data and BM25 choice | `scripts/download_data.py`; `scripts/compare_bm25_configs.py` | `results/data_manifest.json`, `results/bm25_config_train.json` | download, then minutes |
| 1 Audit and folds | `scripts/audit_data.py`; `scripts/make_folds.py` | `results/data_audit.json`, `splits/folds.json` | minutes |
| 1 Candidate cache | `scripts/build_candidates.py --config configs/main.json` (and `abl_a7_no_answers.json`) | `work/features/`, `results/candidates/` | about 4 min of indexing and 1-2 min of features per config |
| 1 A1 reproduction | `scripts/check_a1_bm25.py`; `scripts/check_a1_ltr.py`; `scripts/check_s2_ties.py` | `results/a1_reproduction/` | minutes |
| 2-3 Linear heads | `scripts/fit_heads.py --stage cv-baselines / cv / refit` | `results/cv/`, `results/fits/`, `checkpoints/` | 6-9 s per fit; the fold search is the longest CPU step |
| 2-3 Dev scoring | `scripts/score_dev.py --names ...` | `results/dev/systems/`, `runs/dev/` | minutes |
| 2 GPU (Modal) | `modal run -d modal_app.py --a3 dense3,dense_ft_select --spawn`, then `--a3 dense_ft_finish --spawn`; `scripts/fetch_gpu_outputs.sh` | `results/gpu/`, `work/dense/` | about 26, 57 and 32 min on one L4 |
| 4 Statistics | `scripts/summarize_dev.py`; `scripts/stats.py`; `scripts/cost.py` | `results/dev/main_table.json`, `results/stats/`, `results/robustness.json`, `results/cost.json` | minutes |
| 5 Errors | `scripts/error_analysis3.py`; `scripts/select_examples.py` (checks rows with `analysis/check_table6.py`) | `results/errors/`, `analysis/manual_sample.csv` | minutes |
| 5 Human labels | `scripts/human_labels.py sheets`, then `import --labeller 1/2 <sheet>`, then `score` (DEVIATIONS.md D7) | `analysis/human_labels_30.*`, `analysis/adjudication.*`, `results/errors/human_agreement.json` | about 60 min per labeller |
| 7-8 Paper, slides | `scripts/history_overlap.py`; `scripts/make_tables.py`; `scripts/make_figures.py`; `slides/figs/make_figs.py`; `modal run modal_latex.py`; `scripts/make_overleaf.py` | `tables/`, `figures/`, `paper/main.pdf`, `slides/*.pdf`, `slides/numbers.json`, `dist/` | about 2 min per LaTeX build |
| 8 Demo fallback | `demo/run_offline.py`, then `demo/screenshot_fallback.py` (Playwright, Edge or Chrome) | `demo/fallback/` | about 1 min |
| 9 Checks | `scripts/write_env.py`; `scripts/verify.py`; `scripts/check_paper.py`; `scripts/check_numbers.py` | `results/env.json`, `results/verification.json`, `results/paper_check.json`, `results/number_audit.json` | `verify.py` about 2 min on a laptop |

The times come from `results/cost.json` (CPU, measured on the laptop named there) and
`results/gpu/modal_steps.json` (GPU, 2.05 L4 container hours in total, including one cancelled run).

## Where each table and figure comes from

| Paper element | Generator | Source files |
|---|---|---|
| Table 1 (data audit) | `make_tables.data_tables` | `results/data_audit.json`, `results/candidates/main.json` |
| Table 2 (main results), Table 11 (per domain) | `make_tables.main_tables` | `results/dev/main_table.json` |
| Table 3 (primary comparisons), Table 12 (folds) | `make_tables.stats_tables` | `results/stats/primary.json`, `results/stats/fold_variation.json` |
| Table 4 (ablations) | `make_tables.ablation_table` | `results/stats/ablations.json`, `results/ablations.json` |
| Table 5 (errors), Table 6 (examples) | `make_tables.error_tables`, `examples_table` | `results/errors/*.json` (examples checked by `analysis/check_table6.py`) |
| Table 7 (related work) | `make_tables.comparison_table` | `results/external_reference.json`, `results/dev/main_table.json` |
| Table 13 (coefficients), 14 (train-dev gap), 15 (cost) | `coef_table`, `gap_table`, `cost_table` | `checkpoints/`, `results/stats/split_gap.json`, `results/cost.json`, `results/gpu/` |
| Table 8 (deviations) | written in `paper/main.tex`; count and D7 effect are macros | `DEVIATIONS.md`, `results/errors/human_agreement.json` |
| Table 9 (settings), Table 10 (error rules) | `make_tables.appendix_tables` | `configs/`, `results/env.json`, `analysis/error_rubric.md` |
| Table 16 (human-label agreement) | `make_tables.human_label_macros` | `analysis/human_labels_30.csv`, `analysis/adjudication.csv` |
| Figures 2-5 | `scripts/make_figures.py` | `results/dev/systems/`, `results/stats/ablations.json`, `results/robustness.json` |
| Slide charts | `slides/figs/make_figs.py` (every plotted number listed in `slides/numbers.json`) | `results/dev/main_table.json`, `results/stats/`, `results/robustness.json`, `results/errors/summary.json` |
| Every number in the text and on the slides | `paper/macros.tex`, `slides/macros.tex` (generated by `make_tables.py`) | the files above |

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
`scripts/check_paper.py` checks the paper and slides (page limit, references, typed numbers,
terms, the examples table, the slide charts against `results/`).

Tested on 2026-12-10 from a fresh clone of branch `a3-final` with a new environment installed
from `requirements.txt` (no GPU; the RETECO data and the label-free candidate cache, which are not
in the repository, were linked from an existing `work/`): `verify.py` passed 8 of 8, and
`make_tables.py`, `make_figures.py` and `slides/figs/make_figs.py` regenerated `paper/macros.tex`,
`slides/macros.tex`, `slides/numbers.json` and all `tables/*.tex` byte-identical to the
committed files. On Windows, `.gitattributes` keeps the JSON checkpoints LF so their hashes match.

## Data and licences

See `DATA_NOTICE.md`. Passage text is CC BY-SA 4.0 (Stack Exchange and BRIGHT sources); RETECO
annotations are CC BY 4.0. Short passage excerpts appear in tables, the manual sample and the demo
fallback with this attribution.

## Team

Ayesha Tariq (456571), Roshan Jalil (459766), Syed Ali Hassan Jaffri (463673), Muaz Waseem
(475468). Instructor: Dr. Mehwish Fatima, NUST SEECS.
