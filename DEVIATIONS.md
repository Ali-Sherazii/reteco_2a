# Deviations from the Assignment 2 protocol

Each entry states what the Assignment 2 (A2) protocol said, what was done, why, and the likely
effect on results. Section 5 and Appendix D of the paper summarise this file. Entries are added once the
team has agreed to them; open questions are listed separately at the end.

## Agreed entries

### D1. One BM25 index for both assignments' configurations (Phase 0)

- **A2 said:** BM25 with k1 = 0.9, b = 0.4, Lucene stop list, Porter stemming and raw query term
  frequency (A2 §1.2), implemented in A2's `common.py`. A1 used a separate implementation with a
  larger stop list and gensim/Lucene query weighting (`src/retrieval.py`).
- **Done:** a single `BM25Index` (`src/retrieval.py`) with two named configurations, `a1` and `a2`
  (`BM25_CONFIGS`). Both use the term weight tf·(k1+1)/(tf + k1·(1 − b + b·dl/avgdl))·idf,
  evaluated in A2's arithmetic order. A1's code omitted the constant (k1+1) factor.
- **Why:** the A3 plan requires one BM25 and one nDCG implementation.
- **Effect:** none on any reported number. In `a2` mode the scores are bit-identical to A2's code
  for all 426 Drones query texts tried, and the pilot reproduces exactly
  (`results/pilot/reproduction_diff.json`). In `a1` mode, per-turn nDCG@10 and the top-100 order
  equal A1's archived Drones runs for every train and dev turn
  (`results/a1_reproduction/bm25_check.json`). Below rank 100, a few documents whose A1 float32
  scores differ by one unit in the last place swap order. No A3 system or metric reads below
  rank 100.

### D2. Order-independent sum in `idf_cov` (Phase 0)

- **A2 said:** `idf_cov` is the share of the query-plus-history IDF mass present in a passage (A2
  Table 1). A2's code summed over a Python set, whose order depends on the per-process string hash
  seed.
- **Done:** the same quantity, summed with `math.fsum` (exactly rounded, so order cannot matter).
- **Why:** bit-level determinism across processes and platforms.
- **Effect:** none observed. On the pilot, all 15 features are bit-identical to A2's code on the
  same machine.

## Agreed entries (Phase 1)

### D3. BM25 configuration chosen on training turns: `a1` instead of the A2 protocol's `a2`

- **A2 said:** raw query term frequency and A2's analyser (A2 §1.2), that is, configuration `a2`.
- **Done:** a rule agreed with the team before any Phase 1 run: score both configurations on the
  training turns of all 11 domains and keep the one with the higher training domain-macro nDCG@10
  for BM25 + history. `a1` won: 0.4635 against 0.4152, higher in all 11 domains and for all three
  query types (`results/bm25_config_train.json`). `a1` is now used for S1 to S3, the candidate
  union, the 15 features, the novelty and the prior (`configs/main.json`). No dev turn was scored
  for the choice; `a2` was never run on dev.
- **Why:** a first stage that is weaker than Assignment 1's BM25 would make the main baseline (S2)
  and Drift-PR's candidates both worse than necessary, and P1 would then compare against a weak
  baseline.
- **Effect:** S1 to S3 now match A1's systems (A1's dev numbers reproduce exactly through this
  code, `results/a1_reproduction/bm25_check.json`). The Drones pilot numbers (configuration `a2`)
  are not comparable with the A3 numbers. Feature term sets now use A1's analyser. That analyser
  keeps possessives attached ("drone's" becomes "drone'"), so a few query-passage term matches are
  lost; this is the same behaviour as A1's BM25.

### D4. Fine-tuned E5 (S11): epoch count chosen on one inner fold

- **A2 said:** fine-tune with InfoNCE on training conversations only, AdamW, learning rate 2e-5,
  batch 16, at most 3 epochs, weight decay 0.01, 10% warmup; "best fold nDCG checkpoint" (A2
  Table 8, step 4), which implies selection over the five folds.
- **Done (prescribed by the A3 plan):** train on folds 1 to 4 and pick the epoch count (1 to 3) by
  fold 0's domain-macro nDCG@10 of full-corpus retrieval. Then retrain from the pretrained weights
  on all training conversations for that many epochs, seed 42 (`configs/finetune.json`,
  `scripts/finetune_e5.py`).
- **Why:** five-fold fine-tuning would need 15 full-corpus re-encodings for the selection alone.
- **Effect:** the epoch choice rests on about a fifth of the training conversations, so it is
  noisier than a five-fold choice. Dev is not involved.

### D5. Not run: S11 as a candidate source for Drift-PR (optional extra row)

- **A3 plan said:** if the budget allows, union S11's top 100 with Eq. 1 and re-rank with Drift-PR,
  as an extra row.
- **Done:** not run.
- **Why:** S11 was fine-tuned on all training conversations, so its candidates for training
  turns are in-sample: it has seen their gold passages. Fitting Drift-PR, and choosing λ on the
  training folds, over such candidates would leak labels into the candidate sets. A clean version
  needs five cross-fitted fine-tunes (one per fold), which is outside the agreed GPU budget.
- **Effect:** no claim is made about Drift-PR over dense candidates. S11 is reported as a
  retriever only.

### D6. Not run: LLM query rewriting and LLM re-ranking (A2 Table 8, step 5)

- **A2 said:** evaluate self-contained query rewriting and an LLM re-ranker as separate
  extensions.
- **Done:** not run. The A3 plan keeps them off unless the team asks and provides an API budget.
- **Effect:** they remain future work. No retrieval result in the paper uses a language model.
  The draft error labels written by Claude Code were replaced by the team's labels (D7).

### D7. Human error labels: two team members label 30 turns blind (Phase 5)

- **Rubric said** (`analysis/error_rubric.md`): Claude Code writes draft labels for the 60 sampled
  failures; at least two team members re-label 30 of them independently; the paper reports
  Cohen's kappa between them and the precision of each automatic tag against the agreed label.
- **Done:** the 30 turns are drawn from the 60, stratified by source and primary automatic
  category (`src/sampling.py`, seed 13, used by both `scripts/error_analysis3.py` and
  `scripts/human_labels.py`). This replaces an earlier unstratified draw of 30 that nobody had
  labelled. `analysis/human_labels_30.csv` and `.xlsx` show each turn (question, end of the
  history, gold passages, top three with gold marked) without the drafts and without the
  automatic tags, plus two facts that E1 needs: whether any gold passage was a candidate and the
  rank of the first gold passage. Each labeller fills their own copy
  (`analysis/LABELLING_INSTRUCTIONS.md`). `scripts/human_labels.py score` reports kappa between the
  labellers with a 95% bootstrap interval over turns (10,000 draws, seed 13), each labeller's
  agreement with the drafts, and the precision of each automatic tag; it lists the disagreements
  in `analysis/adjudication.md`, and the team writes the agreed labels into
  `analysis/adjudication.csv`. No script or assistant chooses an agreed label.
- **Withdrawn before use:** a plan of 2026-12-08 had one member correct pre-filled drafts. It was
  dropped before anyone labelled, because a reviewer who sees the drafts is anchored by them.
- **Labelled:** two team members labelled the 30 turns by hand, independently and without AI
  help, and returned `human_labels_30_completed.csv` (kept in `analysis/labels_received/`). They
  agreed on 21 of 30 (kappa 0.41, 95% interval 0.13 to 0.66). The team settled the 9
  disagreements together on 2026-12-10 and wrote the agreed labels into
  `analysis/adjudication.csv`.
- **Effect:** the paper's error analysis now rests on the agreed labels: E5 is the main cause (23
  of 30), E6 occurs once, and the automatic drift and prior tags are never confirmed. The drafts
  match the agreed label on 9 of 30 turns, so the paper does not use them. Table 6's E6 row is the
  team's E6 turn, and the demo's third case carries the team's label (E5). The sentences on the human labels in Sections 5, 7 and 9 and on the slides are generated
  from the labelling state (`make_tables.human_label_macros`), so they cannot claim labels that do
  not exist.

## Decisions on details the A2 protocol left open

- **Tie-breaking.** As A2 specifies, exact score ties keep corpus row order, and runs are written
  with strictly decreasing scores. A1's evaluation broke ties by document ID instead, the
  trec_eval convention. The two differ only where scores tie exactly; that is common in the BRIGHT
  domains, which repeat passage texts. On training turns, S2 per domain equals A1's archived values
  to four decimals in all five StackExchange domains and in economics, psychology and sustainable
  living. It differs in the third or fourth decimal in biology, earth science and robotics
  (`results/bm25_config_train.json` against the A1 archive). On dev, scoring the same BM25 scores
  both ways changes 10 turns in two conversations (biology and earth science), whose tied passages
  repeat each other's text: S2 is 0.4552 in our order and 0.4543, A1's value, in document-ID
  order (`scripts/check_s2_ties.py`, `results/a1_reproduction/s2_tiebreak.json`). All 3,231
  tied adjacent pairs in our dev runs are in corpus row order.
- **Lambda search seed and ties.** The fold fits for the lambda search use seed 42. Fold means
  that are equal at 4 decimals count as a tie and go to the larger lambda (`configs/main.json`).
- **Folds.** Each domain uses a fresh `numpy.random.default_rng(42)`, so a domain's folds do not
  depend on which other domains are loaded (`splits/folds.json`, `src/folds.py`).
- **S3 query.** The current question followed by every earlier user question of the conversation
  (A1's `bm25_prevq`). This differs from the `bm25_prevq_norm` feature, which uses only the two
  most recent earlier questions and no current question (A2 Table 1).
- **S11 training details.** One example is one (turn, gold passage) pair; the query is built as for
  S8 (current question, then the newest history within 512 tokens). InfoNCE uses scale 20
  (temperature 0.05, the sentence-transformers default). Each example has one hard negative,
  sampled from the top 10 non-gold passages of S2 and the top 10 of S8 for that turn, plus in-batch
  negatives. Passages that are gold for the query's turn, or repeat a gold passage's normalised
  text, are masked out as negatives. The learning-rate schedule always spans 3 epochs, so the final
  run follows the selected checkpoint's schedule. Equal fold-0 scores at 4 decimals go to fewer
  epochs.
- **S9/S10 as in A1's final run.** RRF fuses the BM25 + history and E5 + history top 1000 (k = 60).
  The MiniLM cross-encoder re-ranks the RRF top 50 with the current question plus the newest
  history within 160 tokens; RRF ranks 51 to 100 follow.
- **Missing gold identifiers.** The official qrels contain no missing IDs. The benchmark JSON names
  3 distinct passages absent from the corpus, in 7 (turn, ID) occurrences: A1's "seven". Gold is
  read from the qrels, so nothing changes (`results/data_audit.json`).

## Notes that are not deviations

- **A cancelled GPU step was redone.** The first `dense_ft_final` was cancelled after one epoch,
  when the local process that orchestrated the Modal chain died: the laptop's disk was full and
  Windows hit its memory commit limit. That run saved nothing. The same step was re-run in a
  spawned call (`dense_ft_finish`) with the same seed and the same epoch count read from
  `select.json`. The GPU time includes the cancelled run (`results/gpu/modal_steps.json`).
- **Manual error labels.** Claude Code filled `draft_label` and `draft_reason` in
  `analysis/manual_sample.csv`; the paper does not use them. Agreement (Cohen's kappa), the
  category shares and the precision of the automatic tags come only from the team's labels in
  `analysis/human_labels_30.csv` and `analysis/adjudication.csv` (D7).

- **Cross-platform reproduction.** The A2 pilot ran on macOS ARM64; Phase 0 ran on Windows
  x86-64 with the same package versions. Every ranking, per-turn metric, seed summary and
  bootstrap interval is identical. Checkpoint coefficients differ by at most 3.8e-7, and float32
  features by one unit in the last place. Both come from the platforms' maths libraries; the
  original A2 code shows the same differences.
- **MRR.** A2 defines MRR@10. A1 reported uncut reciprocal rank. `src/metrics.rr` supports both,
  and tables label which one they show.
