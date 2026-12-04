# Checkpoint 2 summary (generated from results files)

## Main dev results (domain-macro)

| System | nDCG@10 | SD (seeds) | R@10 | R@100 | MRR@10 | Cand. recall |
|---|---|---|---|---|---|---|
| S1_bm25_current | 0.186 | n/a | 0.288 | 0.576 | 0.178 | 0.860 |
| S2_bm25_history | 0.455 | n/a | 0.583 | 0.844 | 0.470 | 0.860 |
| S3_bm25_prev_questions | 0.304 | n/a | 0.435 | 0.762 | 0.301 | 0.860 |
| S4_classical_lr | 0.458 | 0.0000 | 0.590 | 0.848 | 0.472 | 0.860 |
| S4b_classical_lr_hist100 | 0.458 | 0.0001 | 0.588 | 0.844 | 0.472 | 0.844 |
| S5_pairwise_base | 0.461 | 0.0001 | 0.597 | 0.845 | 0.476 | 0.860 |
| S6_pointwise_all | 0.455 | 0.0000 | 0.589 | 0.848 | 0.468 | 0.860 |
| S7_drift_pr | 0.461 | 0.0001 | 0.596 | 0.844 | 0.476 | 0.860 |
| S8_e5_current | 0.132 | n/a | 0.189 | 0.405 | 0.144 | 0.405 |
| S8_e5_history | 0.293 | n/a | 0.412 | 0.715 | 0.306 | 0.715 |
| S9_rrf_bm25_e5 | 0.435 | n/a | 0.589 | 0.885 | 0.440 | 0.885 |
| S10_ce_minilm | 0.359 | n/a | 0.505 | 0.885 | 0.362 | 0.885 |
| S11_e5ft_current | 0.262 | n/a | 0.362 | 0.632 | 0.275 | 0.632 |
| S11_e5ft_history | 0.444 | n/a | 0.588 | 0.867 | 0.456 | 0.867 |

## Primary comparisons (bootstrap, 10000 draws, seed 13; negligible if |delta| < 0.01)

| | Comparison | Delta | 95% CI | Share <= 0 | Negligible | Turns better/tied/worse |
|---|---|---|---|---|---|---|
| P1 | S7_drift_pr - S2_bm25_history | +0.0060 | [+0.0015, +0.0105] | 0.005 | True | 140/595/123 |
| P2 | S7_drift_pr - S4_classical_lr | +0.0033 | [-0.0011, +0.0076] | 0.072 | True | 129/609/120 |
| P3 | S7_drift_pr - S5_pairwise_base | +0.0001 | [-0.0015, +0.0016] | 0.419 | True | 45/769/44 |

Fold check (train, out-of-fold, seed 42), S7 minus: S2_bm25_history +0.0088 (positive in 5/5 folds); S4_classical_lr +0.0070 (positive in 5/5 folds); S5_pairwise_base -0.0001 (positive in 2/5 folds); S6_pointwise_all +0.0060 (positive in 5/5 folds)

## Ablations (sign-flip test, Holm-corrected)

| Ablation | Delta (ref - ablation) | 95% CI | p (Holm) | Cand. recall ref / abl | Outcome |
|---|---|---|---|---|---|
| A1_no_prior | +0.0001 | [-0.0015, +0.0016] | 1.0000 | 0.860 / 0.860 | not supported |
| A2_no_drift | -0.0002 | [-0.0012, +0.0006] | 1.0000 | 0.860 / 0.860 | not supported |
| A3_prior_no_gating | -0.0001 | [-0.0009, +0.0006] | 1.0000 | 0.860 / 0.860 | not supported |
| A4_pairwise_base | +0.0001 | [-0.0015, +0.0016] | 1.0000 | 0.860 / 0.860 | not supported |
| A5_pointwise_all | +0.0059 | [+0.0010, +0.0108] | 0.2240 | 0.860 / 0.860 | not supported |
| A6_no_length | +0.0020 | [-0.0006, +0.0044] | 1.0000 | 0.860 / 0.860 | not supported |
| A7_no_answers | +0.1423 | [+0.1174, +0.1678] | 0.0010 | 0.860 / 0.772 | supported |
| A8_history_candidates | +0.0039 | [+0.0002, +0.0074] | 0.3150 | 0.860 / 0.844 | not supported |
| A9_unweighted_pairs | +0.0012 | [-0.0025, +0.0046] | 1.0000 | 0.860 / 0.860 | not supported |
| A10_frozen_vs_finetuned_e5 | +0.1508 | [+0.1141, +0.1871] | 0.0010 | 0.867 / 0.715 | supported |

## Error analysis (Drift-PR seed 42; failure = nDCG@10 < 0.5)

Failures: 412 of 858 turns (48.0%); retrieval misses 68, ranking misses 344.
Automatic flags (can overlap): E1 68 (17%), E2 6 (1%), E3 76 (18%), E4 197 (48%), E5 175 (42%).
Primary category: E1 68, E2 6, E3 62, E4 136, E5 104, E7 36.
Drift-PR vs classical LR per turn: better 129, tied 609, worse 120.

## Train-vs-dev gap of frozen systems (permutation test)

- S10_ce_minilm: gap +0.0373, p = 0.079, positive in 9/11 domains
- S1_bm25_current: gap +0.0025, p = 0.882, positive in 5/11 domains
- S2_bm25_history: gap +0.0084, p = 0.659, positive in 7/11 domains
- S3_bm25_prev_questions: gap +0.0080, p = 0.736, positive in 5/11 domains
- S8_e5_current: gap +0.0285, p = 0.045, positive in 7/11 domains
- S8_e5_history: gap +0.0610, p = 0.009, positive in 10/11 domains
- S9_rrf_bm25_e5: gap +0.0288, p = 0.209, positive in 8/11 domains
