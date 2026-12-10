#!/usr/bin/env bash
# Reproduce every Assignment 3 result end to end, in the order it was produced.
#   bash scripts/reproduce_all.sh            (from the repository root, Python 3.11 venv active)
# CPU phases run on any machine (about 1 hour on a 4-core laptop); GPU phases run on Modal
# (about 2 L4 hours). Dev scoring refuses to score a system twice: delete results/dev/ first
# when reproducing from scratch. Expected outputs are listed in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

echo "== Phase 0: tests and the Assignment 2 pilot"
$PY -m pytest tests -q
$PY scripts/run_pilot.py --config configs/pilot_drones.json
$PY scripts/compare_pilot.py
$PY scripts/verify_pilot.py

echo "== Phase 1: data, BM25 choice on training turns, audit, folds, candidate cache"
$PY scripts/download_data.py
$PY scripts/compare_bm25_configs.py --domains biology drones earth_science economics hardware law medicalsciences politics psychology robotics sustainable_living --out results/bm25_config_train.json
$PY scripts/audit_data.py
$PY scripts/make_folds.py
$PY scripts/build_candidates.py --config configs/main.json --out results/candidates/main.json
$PY scripts/build_candidates.py --config configs/abl_a7_no_answers.json --out results/candidates/abl_a7_no_answers.json

echo "== Phase 2-3 (CPU): lambda search on folds, refits, one dev scoring"
HEADS="S4_classical_lr S4b_classical_lr_hist100 S5_pairwise_base S6_pointwise_all S7_drift_pr"
ABL="A1_no_prior A2_no_drift A3_prior_no_gating A6_no_length A7_no_answers A8_history_candidates A9_unweighted_pairs"
$PY scripts/fit_heads.py --stage cv-baselines
$PY scripts/fit_heads.py --stage cv --names $HEADS $ABL
$PY scripts/fit_heads.py --stage refit --names $HEADS $ABL
$PY scripts/score_dev.py --names S1_bm25_current S2_bm25_history S3_bm25_prev_questions $HEADS $ABL

echo "== Phase 2 (GPU, Modal): S8-S11"
modal run modal_app.py --a3 download3
modal volume put --force reteco-2a work/features/main a3/features/main
modal run -d modal_app.py --a3 dense3,dense_ft_select --spawn      # wait for the spawned calls to finish
modal run -d modal_app.py --a3 dense_ft_finish --spawn
bash scripts/fetch_gpu_outputs.sh
$PY scripts/score_dev.py --names S8_e5_current S8_e5_history S9_rrf_bm25_e5 S10_ce_minilm S11_e5ft_current S11_e5ft_history
for n in S1_bm25_current S2_bm25_history S3_bm25_prev_questions S8_e5_current S8_e5_history S9_rrf_bm25_e5 S10_ce_minilm; do
  $PY scripts/score_dev.py --split train --names $n
done

echo "== Phase 4-5: statistics, cost, error analysis, examples"
$PY scripts/summarize_dev.py
$PY scripts/stats.py
$PY scripts/cost.py
$PY scripts/error_analysis3.py
$PY scripts/select_examples.py
$PY scripts/human_labels.py score   # labels come from the team (analysis/human_labels_30.csv)

echo "== Phase 7-9: tables, figures, paper, slides, demo fallback, verification"
$PY scripts/make_tables.py
$PY scripts/make_figures.py
modal run modal_latex.py
# demo fallback screenshots need the running app and a browser:
#   python demo/run_offline.py &  python demo/screenshot_fallback.py
$PY scripts/make_overleaf.py
$PY scripts/write_env.py
$PY scripts/verify.py
