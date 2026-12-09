# Error rubric (fixed on 2026-12-04, before any failing example was read)

**Scope.** Drift-PR (S7), seed 42, official dev split. A turn is a **failure** when its nDCG@10 is
below 0.5 (as in A1). A failure is a **retrieval miss** when no gold passage is among its
candidates C_t; otherwise it is a **ranking miss**.

**Labels.** Gold labels are used here only post hoc. E1 to E5 are detected automatically and
can co-occur. For the "primary category" counts, the first matching code in the order
E1, E2, E3, E4, E5 is taken; a failure that matches none is E7 until a reader assigns it.

| Code | Category | Automatic rule (exact) |
|---|---|---|
| E1 | Retrieval miss | No gold passage is in C_t (candidate recall 0). |
| E2 | Duplicate-text miss | A passage in the top 10 is not gold but has exactly the same normalised text (lower-cased, whitespace-normalised) as a gold passage of the turn. |
| E3 | History drift | The turn is not the first. Its gold set is disjoint from the previous turn's gold set, and at least one of the top 3 passages is non-gold for this turn but gold for an earlier turn of the same conversation. |
| E4 | Prior over-persistence | Some gold passage is in C_t. Let g be the best-ranked gold candidate. At least one non-gold passage in the top 10 ranked above g has a larger prior contribution than g. The prior contribution is w_prior·z_prior + w_gated·z_gated, with the seed-42 weights and standardised features. |
| E5 | Vocabulary or reasoning gap | Let o be the maximum, over the turn's gold passages, of the number of distinct analysed terms (A1 analyser) that a gold passage shares with the question plus the supplied history. E5 holds when o is below the 25th percentile of the same quantity over all training turns. |
| E6 | Plausible unjudged | Manual only: a top-ranked non-gold passage that a reader judges to answer the turn (annotation sparsity). |
| E7 | Other | Manual: none of the above. |

**Breakdowns.** Counts and percentages overall, by source (BRIGHT, StackExchange), by turn depth
(1, 2, 3, 4, 5+) and by novelty bin ([0, .25), [.25, .5), [.5, .75), [.75, 1]).

**Manual sample.** 60 failing dev turns, stratified by source and primary automatic category,
drawn with seed 13 (`analysis/manual_sample.csv`). Claude Code fills `draft_label` and
`draft_reason`. At least two team members re-label 30 of them independently in the empty
`human1_label` and `human2_label` columns. The paper reports Cohen's kappa between them, and the
precision of each automatic tag against the agreed human label.

**Update (2026-12-10, before any human label).** The 30 turns for the human labels are drawn
stratified by source and primary category (seed 13), and the labels are collected in
`analysis/human_labels_30.csv` rather than in this sample's columns; see DEVIATIONS.md D7. The
categories above are unchanged.
