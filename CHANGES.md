# Changes in the final pass (branch `a3-final`)

Each entry gives the reviewer's point, what was found, and the text before and after. Numbers in
"after" text are shown as the macros print them; in the source every number is a `\R{...}` macro.

## 1. Human check of the error labels

**Found.** The E6 ("plausible but unjudged") frequency claim rested only on the coding
assistant's draft labels, and Section 5 said one human had reviewed the drafts while Sections 7
and 9 said no one had.

**Done.** A blind sheet for two labellers (`analysis/human_labels_30.xlsx`, instructions in
`analysis/LABELLING_INSTRUCTIONS.md`, scoring in `scripts/human_labels.py`). Until both labellers
finish, the paper uses the fallback wording; the sentences on the labels are generated from the
labelling state (`man.*` macros), so Sections 5, 7 and 9 cannot disagree again.

| Where | Before | After |
|---|---|---|
| Abstract | "Error analysis shows that ranking errors outnumber missing evidence, and a draft reading of sampled failures points to relevant but unjudged passages as a frequent cause." | "Error analysis shows that ranking errors outnumber missing evidence." |
| Section 1 | "The error analysis points to ranking errors and sparse relevance judgements more than to drift." | "Strict history drift explains only a minority of failures." |
| Section 5 | "In the error analysis, one human labeller reviews the coding assistant's draft labels rather than labelling from scratch." | "No team member has checked the coding assistant's draft error labels (Section 7)." |
| Section 7, error categories | "...where it was the primary tag in the manual sample, the draft reading agreed with it in 4 of 19 cases." | "...but its rule is permissive: any non-gold passage above the best gold one with a larger prior contribution triggers it." |
| Section 7, manual reading | "In these drafts, plausible but unjudged passages (E6) are the most frequent label (20 of 60), ahead of history drift (12)." | "No team member has checked these drafts, so we report only that plausible but unjudged passages (E6) are their most frequent label (20 of 60) and draw no conclusion from it." |
| Section 7, artifacts | "...counts as non-relevant, and the drafts suggest this is common." | "...counts as non-relevant." |
| Section 9 | "...while sparse judgements and missing vocabulary seem to account for many of the rest." | "...the strict drift proxy flags 76 of the 412 failures, while the vocabulary-gap proxy flags 175." |

## 2. Paper fixes

**2.1 S2 and the A1 reproduction.** Cause: tie-breaking. `scripts/check_s2_ties.py` scores each dev
turn's cached BM25 + history top 100 twice from the same raw scores: our run order gives 0.4552 (S2),
document-ID order (trec_eval, A1) gives 0.4543 (A1) exactly. Ten turns in two conversations
(biology, earth science) change, all with tied duplicate passages; all 3,231 tied pairs in our runs
are in corpus row order (`results/a1_reproduction/s2_tiebreak.json`).

- Before (App. C): "our first assignment's BM25 development scores reproduce on every turn (0.1858, 0.4543 and 0.3040 ...)".
- After: "... reproduce on every turn (0.1858, 0.4543 and 0.3040 ...) when exact score ties are ordered by document identifier, the trec_eval convention that assignment used. Our runs keep corpus order for exact ties, as the Assignment 2 protocol specifies. This changes 10 turns in 2 conversations of biology and earth science, whose tied passages repeat each other's text, and is why S2 scores 0.4552 rather than 0.4543."
- Section 5 now says the scores reproduce "when exact score ties are ordered as that assignment ordered them".

**2.2 LR reproduction.** Before: "its logistic-regression re-ranker reproduces at 0.457". After:
"Re-running the first assignment's logistic-regression re-ranker with its own settings
(scikit-learn, C = 0.01, history top 100) reproduces its development score of 0.457 and its
coefficients to three decimals. S4b is our version of that model within this study's protocol:
the same features and candidates, with λ = 0.001 chosen on our training folds and our own solver;
it scores 0.458."

**2.3 Table 6.** `analysis/check_table6.py` checks each row against its rule and that the two
passages shown exhibit it. The duplicate-text row (earth science, conversation 7, turn 6) is a
genuine E2 turn, but the table showed rank 1 ("part1 Seasonal lag ...") and the first gold
passage ("part2 On Earth ..."). It now shows the passage the rule refers to: rank 3,
`colder_march/Seasonal_lag2.txt`, whose text equals the gold `colder_winter_after_solstice/Seasonal_lag2.txt`.
Table 6 now prints each passage's rank and labels the E6 row a draft reading. The demo's
history-drift case (Drones `ex_2662_turn_4`) was tagged E4, not E3; it is replaced by the first E3
turn in sorted id order among the demo domains, Politics `ex_89563_turn_3`.

**2.4 Sign wording.** Prose now states the direction in words with unsigned values (generated
`KEY.abs`/`KEY.plain` macros); signed deltas remain in tables and figures.

| Before | After |
|---|---|
| "removing the earlier answers from the history costs +0.142, and fine-tuning the dense retriever gains +0.151" | "removing the earlier answers from the history lowers nDCG@10 by 0.142, and fine-tuning the dense retriever raises it by 0.151" |
| "and nDCG@10 falls by +0.142. Fine-tuning E5 (A10) gains +0.151" | "and nDCG@10 falls by 0.142. Fine-tuning E5 (A10) raises nDCG@10 by 0.151" |
| "improves on BM25 with the full history by +0.0060 nDCG@10 (95% CI [+0.0015, +0.0105])" | "improves on BM25 + history by 0.0060 nDCG@10 (95% CI [0.0015, 0.0105])" |
| "Against the classical LR the difference is +0.0033 ... Against the pairwise base it is +0.0001." | "Against the classical LR, Drift-PR is higher by 0.0033 ... Against the pairwise base it is higher by only 0.0001." |
| "its advantage comes from the StackExchange domains (+0.010) and reverses slightly on BRIGHT (-0.002)" | "... where Drift-PR is higher by 0.010, and reverses slightly on BRIGHT, where it is lower by 0.002" |

Also: frozen E5's train-dev gap, A8's third novelty bin, A9's single-gold turns and the prior
weights. The README and slides were checked for the same pattern.

**2.5 Bold ties.** Tables 2 and 8 now bold every value equal to the best at the displayed
precision (helper `bold_best`). Table 2: S5 and S7 are both bold for nDCG@10 (0.461) and MRR@10
(0.476), and S9 and S10 for Recall@100 (0.885).

**2.6 P1 cells.** The raw P1 Recall@100 difference is +0.000297, strictly positive, so "18 of 18"
holds. Before: "P1 is positive in all 18 cells." After: "P1 is positive in 18 of the 18 cells; the
smallest difference, for Recall@100, is 0.0003." Figure 4 now prints two decimals (×100), so that
cell reads +0.03 instead of +0.0.

**2.7 Percentages.** "First turns fail most often (73.5%)" is recomputed for Drift-PR seed 42:
155 of 211 first turns fail. It now reads "(155 of 211, or 73.5%)". `check_paper.py` recomputes
every percentage macro from the per-turn results and the audit (failure rates, E1-E5 shares,
duplicate share); all match.

**2.8 Length paragraph.** Before: "The opposite holds. Removing it costs most where gold passages
are shortest (+0.005 in the lowest quartile of gold length) and helps slightly where they are
longest (-0.007)." After: "It is not supported: removing the feature changes nDCG@10 by 0.002, with
an interval of [-0.001, 0.004] that includes zero. By quartile of gold length, removing it lowers
nDCG@10 by 0.005 where gold passages are shortest and raises it by 0.007 where they are longest;
this breakdown was not registered in advance and is descriptive only." Section 9 and the artifacts
paragraph were softened the same way.

**2.9 Fine-tuned E5 by source.** Added to Results: "Its result splits by source (Table 8): it beats
BM25 + history in 5 of the 5 StackExchange domains (macro 0.462 against 0.310) and in none of the 6
BRIGHT domains (0.428 against 0.576). This breakdown was not registered in advance, so we report it
as an observation." Discussion gives a hypothesis labelled as untested. The suggested hypothesis
("StackExchange gold passages are shorter") contradicts the data audit: median passage length is
74-142 words per StackExchange domain and 8-40 per BRIGHT domain. The paper therefore says BRIGHT
corpora are cut into short chunks where the exact words of earlier answers pick the right chunk,
while StackExchange passages are longer, self-contained answers that suit a semantic match. Future
work: "a source-aware mix of dense and lexical retrieval, selected on cross-fitted training folds
rather than on development data". No dev-selected hybrid was run.

**2.10 Deviations.** Section 5 takes the count from `DEVIATIONS.md` (seven, D1-D7) and points to a
new Appendix D table with each departure and its effect. Before: "Two implementation changes ...
leave every reported number unchanged." After: "Two are implementation changes ...; with both in
place, the Assignment 2 pilot reproduces with byte-identical run files (Appendix C)", backed by
`results/pilot/reproduction_diff.json` (20 of 20 runs byte-identical, no metric difference).

**2.11 Figures.** All drawn at the ACL column width (printed 1:1, no text below 7 pt), with no
titles inside (notes moved to captions). Figure 3: the right panel is shaded and headed "Wider
scale", and the threshold is a shaded band. Figure 4: larger text, two decimals. The seed rows
are kept because they are not identical (P3 changes sign across seeds: +0.011, +0.033, -0.004 ×100).

**2.12 Appendix layout.** `\clearpage` before the appendix; Appendix B has a lead-in paragraph
for Tables 8-12 and Figure 5, and a `\FloatBarrier` keeps them in B. With `flafter`, and every
main-text float moved after its first reference, no float precedes its reference. The stray line
is gone. To keep the main text within 8 pages, repeated wording was cut: the introduction's
closing summary, the BRIGHT aside in Section 8, the length point among the artifacts, one
duplicated threat, and one future step that the human labelling now covers.

**2.13 Checks.** `scripts/check_paper.py` (results in `results/paper_check.json`) passes: no
undefined references, no overfull box over 1 pt, 8 pages of main text, abstract 177 words,
complete bibliography, consistent terms, no banned words. It found two more issues, both fixed:
S2 had five names ("BM25 with the full history", "full-history BM25" and others), now "BM25 +
history" everywhere; and "history top 100" and "only one passage" were typed, now macros.

**2.14 Writing pass.** The conclusion now names the test behind each claim (P1, P3, A7, A10).
Every claim in the abstract maps to a table or test: the P1 gain and the P3 null (Table 3), no
effect of the prior or gating ablations and the A7 and A10 effects (Table 4, Figure 3), and more
ranking than retrieval misses (Table 5).

## 3-6

The slides, demo, reproducibility package and submission folder are described in their own
commits; see `git log a3..a3-final`.

## Removed at the team's request

The unnumbered "Use of AI Assistance" section (after the conclusion) and the matching line on the
last slide were removed on 2026-12-10. The error-analysis text still says that the draft labels
were written by Claude Code, because that describes how those labels were made.

## 7. Independent grading pass

A fresh reviewer graded the paper and the handout slides against the brief alone and listed ten
weak points. Fixed (no new experiments, no new choices on dev):

- **Claims scoped to the evidence.** The abstract and conclusion now say history helps through
  the earlier answers, "partly an artifact of how the conversations were built", and "not through
  lexical-novelty gating" (before: "not through a learned decision about when to forget it").
  Slides 9, 18 and 19 now call the P1 gain "consistent but negligible" (before: "reliably",
  "real but small"). Section 8 hedges the cause of the gap to the organisers' BM25 ("most likely")
  and says fine-tuning lifts E5 above RECOR's figure (before: "closes most of the difference").
  Table 7 adds the fine-tuned E5 row.
- **Error analysis.** Exact rules for E1-E7 in a new appendix table (from
  `analysis/error_rubric.md`); captions say where the 0.5 failure threshold comes from and that
  E1-E7 are error codes, not the E5 encoder. Table 6 gains a "Why" line per row derived from the
  rule, and its history-drift row is now the demo's drift case, so paper, slides and demo show
  one drift example. Slide 14 shows that drift case instead of the unverified draft case.
- **A7 confound and reliability.** The text says A7 mixes lost candidates with a changed order;
  the threats paragraph says the fine-tuned encoder was trained once and that low seed variation
  of convex linear heads is expected. "Seeds change any score by at most" is now "seed standard
  deviation" (it is an SD).
- **Statistics.** Table 4's caption explains why an unadjusted bootstrap interval can exclude zero
  while the Holm-corrected test does not reject (A5, A8), that A4 is the comparison P3, and that A1
  differs from A4 only beyond four decimals (0.000129 against 0.000133; not a copy error).
  Appendix B gives win/loss counts per novelty bin and notes that Figures 2 and 5 average over
  turns.
- **Reproducibility.** New Appendix E (settings of every system: analyser, models and revisions,
  cross-encoder query, fine-tuning settings, hardware, library versions, code URL and tag);
  Table 13 gains a Reason column; Appendix B notes that the smallest lambda was chosen for 11 of
  12 heads; Appendix A maps feature code names to their descriptions.
- **Labels.** S8c/S8h and S11c/S11h everywhere; "A1 analysis" and "A1's test" now say "our first
  assignment"; Figure 3 and the slide chart use Table 4's ablation names; Table 1 says sub-track 2a.
- **Slides.** P1-P3 defined on slide 7; slide 12 retitled to match its table; slide 13 uses the
  paper's drift count (flagged, 76); new slide 17 with demo screenshots; slide 4's statistic is
  now also in the paper (Appendix B).
- **Layout.** To keep the examples and comparison tables in the main text within 8 pages,
  Figure 4 (robustness grid) moved to Appendix B; the Robustness paragraph still states its
  findings. `scripts/check_paper.py` now also fails if a main-text float lands after the main text.

Left as known limitations (need new experiments or human work): the human error labels (B1,
waiting for the team); more fine-tuning seeds for S11 (B5, new GPU runs); separating A7's
candidate and ordering effects (B4, a new ablation variant chosen after seeing dev results, which
the rules exclude); Holm-adjusted p-values for P1-P3 (registered with intervals and a practical
threshold, so not added after the fact); renaming E1-E7 to avoid the clash with the E5 encoder
(B10; captions now disambiguate instead, since the labelling sheet already uses E1-E7).

## 8. Human labels imported (2026-12-10)

Two team members labelled the 30 turns by hand, independently and without AI help, and the team
settled the 9 disagreements (`analysis/adjudication.csv`). The file they returned is kept as
`analysis/labels_received/human_labels_30_completed.csv`. `scripts/human_labels.py score` gives
kappa 0.41 (95% bootstrap interval 0.13 to 0.66; 21 of 30 the same); after adjudication E5 23,
E1 5, E3 1, E6 1. The drafts match the agreed label on 9 of 30.

| Where | Before | After |
|---|---|---|
| Abstract | "Error analysis shows that ranking errors outnumber missing evidence." | "Ranking errors outnumber missing evidence, and two team members' labels of 30 failures (κ = 0.41) make vocabulary gaps, not drift, the main cause." |
| Section 5, deviations | "No team member has checked the coding assistant's draft error labels." | "The error labels come from two team members labelling 30 turns independently." |
| Section 7, manual reading | "No team member has checked these drafts, so we report only that plausible but unjudged passages (E6) are their most frequent label (20 of 60) and draw no conclusion from it." | "Two team members labelled 30 of them independently ... Cohen's κ is 0.41 (95% bootstrap interval 0.13 to 0.66) (Table 13). In this stratified sample, vocabulary or reasoning gaps (E5) are the main cause, 23 of 30 turns (E1 5, E3 1, E6 1). Against the agreed labels, the E1 and E5 tags are right on 5 of 5 and 6 of 7 turns, while the drift and prior tags (E3, E4) are never confirmed. Our coding assistant's draft labels match on only 9 of 30, so we do not use them." |
| Section 7, artifacts | "...counts as non-relevant." | "...counts as non-relevant. The team labelled 1 of the 30 sampled failures this way (E6)." |
| Section 9, why gating fails | "...while the vocabulary-gap proxy flags 175." | "...while the vocabulary-gap proxy flags 175. The team's labels agree (Section 7)." |
| Section 9, threats | "The manual error labels are drafts written by the coding assistant that no team member has checked." | "The human error labels cover 30 turns, so the category shares are coarse." |
| Conclusion | "Turns with a genuine change of focus need a semantic signal, such as a question rewritten by a language model, and the strict drift proxy shows where to test it." | "Most labelled failures are vocabulary or reasoning gaps, which a semantic signal, such as a question rewritten by a language model, could close." |
| Table 6, E6 row | Drones, turn 5, "Draft reading: the top passage seems to answer the turn but is not judged." | Medical sciences, turn 1 (the team's only E6 turn), rank 3 as named in the labeller's reason: "Team label: rank 3 answers part of the question but is not judged." |
| Table 6, E2 row | "Rank 3 has the gold text under another identifier." | "...; the team labelled the turn E3." |
| Appendix B | no agreement table | Table 13: kappa for labeller pairs and drafts, and the precision of each automatic tag |

To stay within 8 pages, two conclusion sentences were shortened ("selected on training folds, not
development data"; "Pooled judgements over several systems would measure annotation sparsity
directly").

**Slides.** Slide 13's last bullet and note now give the team's result ("Team labels: vocabulary
gaps (E5) in 23 of 30; drift tag never confirmed"; "Two members labelled 30 turns independently:
κ = 0.41"); slide 16 and the demo's third case are the Drones turn under its team label, "Vocabulary
or reasoning gap (E5, team label)", instead of "Plausible unjudged (E6, draft reading)". The
screenshots, `demo/RECORDING.md`, `slides/PRESENTER_SCRIPT.md`, `slides/QA_PREP.md` (questions 6
and 14) and `DEVIATIONS.md` (D6, D7) follow.

## Removed at the team's request: "Unexpected results" (2026-12-10)

The "Unexpected results" paragraph of Section 9 was removed. Its points remain in Section 6: the
length feature (A6, hypothesis not supported), the frozen-E5 gap between training and development,
and the fine-tuned encoder's split by source; the pairwise-vs-pointwise result is A5 in Table 4.
The one sentence not stated elsewhere, the untested passage-form hypothesis for the source split
(short BRIGHT chunks vs longer StackExchange answers), went with it.

## Appendix layout from the team (2026-12-10)

The team supplied a reformatted appendix for `paper/main.tex`; the main text is unchanged. All
appendix floats are now placed first, in reading order, with float-placement settings that let
them stack at the tops of columns and pages, and the `\FloatBarrier`s are gone. The sections are
now A Features, B Reproducibility, C Deviations, D Settings, E Error Categories, F Additional
Results. The paper went from 16 to 13 pages. Appendix tables are renumbered: 8 deviations,
9 settings, 10 error rules, 11 per domain, 12 folds, 13 coefficients, 14 train-dev gap, 15 cost,
16 agreement. The checklist, README, and Q&A notes follow the new numbers.

## Cover page (2026-12-10)

An unnumbered cover page now comes before the paper, following the team's design: the NUST logo
(`figures/nust_logo.png`), the university and school, "SemEval-2027 Task 1: RETECO, Sub-track 2a
(Conversational Retrieval)", the four authors with registration numbers, and the instructor. The
paper starts on page 1 after it; `check_paper.py` counts the main text without the cover (still
8 pages), and the checklist cites printed page numbers. The Overleaf zip includes the logo.

## Author block moved to the cover only (2026-12-10)

At the team's request, the names, registration numbers and school were removed from the paper's
first page; they appear only on the cover. The paper's first page starts with the title, and the
ACL title box was shortened (`\titlebox` 6 lines) so no blank gap is left under it.
