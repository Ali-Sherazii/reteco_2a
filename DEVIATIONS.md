# Deviations from the Assignment 2 protocol

Each entry states what the Assignment 2 (A2) protocol said, what was done, why, and the likely
effect on results. Section 6 of the paper summarises this file. Entries are added only once the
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

## Open questions (awaiting team decision)

### Q1. Which BM25 configuration do the A3 systems use?

The A2 protocol specifies the `a2` configuration (raw query term frequency). On Drones training
turns, it is clearly weaker than A1's configuration for history queries
(`results/bm25_config_train_drones.json`; train split only, no dev data read). Proposal: before
any other Phase 1 run, score both configurations on the training turns of all 11 domains. Use
the one with the higher training domain-macro nDCG@10 for BM25 + history (S2) everywhere: S1 to
S3, the candidate union, the 15 features and the prior. If agreed, this becomes deviation D3.

## Notes that are not deviations

- **Cross-platform reproduction.** The A2 pilot ran on macOS ARM64; Phase 0 ran on Windows
  x86-64 with the same package versions. Every ranking, per-turn metric, seed summary and
  bootstrap interval is identical. Checkpoint coefficients differ by at most 3.8e-7, and float32
  features by one unit in the last place. Both come from the platforms' maths libraries; the
  original A2 code shows the same differences.
- **MRR.** A2 defines MRR@10. A1 reported uncut reciprocal rank. `src/metrics.rr` supports both,
  and tables label which one they show.
