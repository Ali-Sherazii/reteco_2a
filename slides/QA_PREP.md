# Q&A preparation: 15 likely questions

Short answers drawn from the paper. Numbers are the paper's (nDCG@10 on the development split
unless stated); section and table numbers refer to `paper/main.pdf`.

**1. Why do you reuse the development split, and does that bias the results?**
The organisers released only training and development data, and our first assignment already
looked at development results. We treat it as a reused benchmark, not an unseen test: every
choice (BM25 settings, λ, the epoch count) was made on five training folds, and each system was
scored on development once (Sections 1 and 5; threats in Section 9).

**2. P1 is significant. Why do you not call it a win?**
Drift-PR beats BM25 + history by 0.0060, with a 95% interval of [0.0015, 0.0105] that excludes
zero, and on all 5 training folds. We fixed before any run that a difference below 0.01 is
negligible, so the gain is real but small. The pairwise base without history features gains the
same (P3 is 0.0001), so the gain comes from the learned combination, not from the history idea
(Table 3).

**3. Why did the novelty gating fail?**
Our hypotheses, not tested: lexical novelty is a weak proxy for a change of topic (a paraphrase
looks new, a real topic change can reuse old words); the prior is redundant because the history
query already contains the earlier turns; and strict drift is a minority of failures (76 of 412).
The prior and gated-prior weights are near zero (0.004 and 0.018) and no ablation of them has an
effect (Section 9, Table 4).

**4. Why does fine-tuned E5 win on StackExchange but lose on BRIGHT?**
An observation we did not register in advance: it wins in 5 of 5 StackExchange domains (macro
0.462 against 0.310) and in none of 6 BRIGHT domains (0.428 against 0.576). Our untested
hypothesis is passage form: BRIGHT corpora are short chunks where exact answer words pick the
chunk, StackExchange passages are longer answers that suit a semantic match (Sections 6 and 9).

**5. How did you prevent label leakage?**
Gold labels enter only the training loss and the evaluation: never the candidates, the prior, the
feature standardisation or the stopping rule. Folds are by conversation. We did not use the
fine-tuned encoder's candidates for Drift-PR, because it had seen the training turns' gold
passages (D5).

**6. What does κ tell us about your error analysis?**
Cohen's κ measures agreement between two labellers beyond chance. Two team members labelled 30
failures independently, without the assistant's drafts or the automatic tags: they agreed on 21
of 30, κ = 0.41 with a wide 95% interval (0.13 to 0.66), and settled the other 9 together (D7).
After adjudication, 23 of the 30 are vocabulary or reasoning gaps (E5), 5 are retrieval misses,
one is history drift and one is a plausible unjudged passage. So the main failure cause is
vocabulary, not drift. The assistant's drafts matched the agreed label on only 9 of 30, so the
paper does not use them. The counts in Table 5 still come from the automatic rules.

**7. What would you do with two more weeks?**
Cross-fitted fine-tuned encoders (one per fold), so dense candidates can feed Drift-PR without
leakage; a source-aware mix of BM25 and fine-tuned E5, chosen on training folds; a semantic focus
signal such as LLM query rewriting on drift turns; and pooled judgements to measure how much
error is missing relevance labels (Section 10).

**8. Why a linear model and not a neural re-ranker or an LLM?**
The question was whether history weighting helps, and a linear model shows each feature's weight,
so the result is interpretable. It is also cheap: 16 ms per turn on a laptop CPU against 6 ms for
BM25. The MiniLM cross-encoder we tried (S10) lowered nDCG@10.

**9. Why measure novelty lexically?**
It is cheap, needs no extra model, and was the hypothesis registered in Assignment 2. That it is
lexical is our first explanation for the negative result, and a semantic signal is the first next
step.

**10. Why does BM25 + history score 0.4552 here but 0.4543 in Assignment 1?**
Tie-breaking only. Our runs keep corpus order for exactly tied scores, as the Assignment 2
protocol says; Assignment 1 ordered ties by document id. Scored the same way, the same BM25 scores
give A1's number exactly. The difference sits in 10 turns of 2 conversations whose tied passages
are duplicates (Appendix C).

**11. Do the seeds matter?**
Hardly. Any learned system's score moves by at most 0.0001 across the three seeds, and each
robustness difference by at most 0.0004 (Table 2, Figure 4).

**12. Why does removing the answers hurt so much (A7)?**
The assistant's answers restate facts from the gold passages, so they give BM25 the right words:
candidate recall falls from 0.860 to 0.772 and nDCG@10 by 0.142 without them. Part of this is
how the conversations were built, which we list as a dataset artifact.

**13. Why is the cross-encoder worse than the fusion it re-ranks?**
It was trained on MS MARCO web questions, not on reasoning-heavy, multi-turn questions. BRIGHT
reported the same drop on its questions; S10 confirms it here (0.359 against 0.435).

**14. Are the error categories reliable?**
E1 to E5 are automatic rules fixed before we read any failure (`analysis/error_rubric.md`), so the
counts are reproducible. Against the team's agreed labels, the retrieval-miss rule (E1) is right on
5 of 5 tagged turns and the vocabulary-gap rule (E5) on 6 of 7, but the drift (E3) and prior (E4)
rules are never confirmed (0 of 4 and 0 of 10). So trust E1 and E5, and read E3 and E4 as loose
proxies (Appendix Table 13).

**15. Can someone reproduce this?**
Yes. The repository has the configurations, fold definitions, input hashes, every run, the
per-turn metrics, the linear checkpoints and one script per step (`README.md`);
`scripts/verify.py` checks hashes, checkpoint replay and agreement with pytrec_eval. The GPU
steps take about two L4 hours on Modal; everything else runs on a laptop CPU.
