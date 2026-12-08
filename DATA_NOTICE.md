# Data and attribution

**Dataset.** RETECO v1.1 training and development data (SemEval-2027 Task 1), Hugging Face
dataset `DataScience-UIBK/RETECO-SemEval2027`, revision
`c21e10ba8aa60eaa201f60fc4604364469c5ec17`. Track 2 is built on RECOR (Ali et al., Findings of
ACL 2026), whose corpora come from Stack Exchange directly or through BRIGHT (Su et al., ICLR 2025).

**Licences (from the organisers' data card).** Corpus and question-answer text: CC BY-SA 4.0,
with attribution to the original Stack Exchange authors. RETECO annotations (splits, qrels,
split manifest): CC BY 4.0.

**What this repository contains.** It does not redistribute the corpus or the conversations.
`scripts/download_data.py` downloads them at the pinned revision and checks their hashes.
Short excerpts of passages and questions do appear in `tables/tab_examples.tex`,
`analysis/manual_sample.csv`, the label sheets in `analysis/review/`, `results/errors/examples.json`
and `demo/fallback/*.png`, for error
analysis and illustration. They remain under CC BY-SA 4.0 and are attributed here to their
original authors through the RETECO and RECOR releases.

**Not used.** No hidden test data, no inferred gold labels for unreleased data, and no external
annotation or language-model output enter any experiment. The draft error labels in
`analysis/manual_sample.csv` (`draft_*` columns) were written by Claude Code and are marked as
drafts; the human labels are in the `human1_*` and `human2_*` columns (DEVIATIONS.md D7).

**Pretrained models.** `intfloat/e5-small-v2` (revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`)
and `cross-encoder/ms-marco-MiniLM-L-6-v2` (revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`),
used under their model licences. The fine-tuned E5 weights are not redistributed.
