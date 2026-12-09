# Labelling instructions: 30 failing turns

**Time:** about 60 minutes per person. **People:** two team members, working separately.

**What you label.** Each row of `analysis/human_labels_30.xlsx` (tab `Labels`) is one development
turn where Drift-PR scored nDCG@10 below 0.5. You see the question, the end of the conversation,
the gold passages, the system's top three (gold ones marked `(GOLD)`), whether any gold passage
was among the candidates, and the rank of the first gold passage. Choose the **one code** below
that best explains why the turn failed, and write a one-sentence reason that names the passage
rank you mean. If two codes apply, choose the one that explains more and name the other in the
reason.

**Rules.**

1. Label independently. Each person works on their own copy of the file (for example
   `human_labels_30_<name>.xlsx`); labeller 1 fills `labeller_1` and `reason_1`, labeller 2 fills
   `labeller_2` and `reason_2`.
2. Do not discuss the turns, or look at the other person's copy, until both of you are done.
   Then send both files back; disagreements are settled together afterwards
   (`analysis/adjudication.md`).
3. Do not look at `analysis/manual_sample.csv` or the paper's error section first: they contain
   the coding assistant's draft labels, and the labels must be your own.

**Codes, with one example each.** The examples are turns that are *not* in your sheet.

| Code | Category | Use it when | Example |
|---|---|---|---|
| E1 | Retrieval miss | No gold passage reached the candidates (`gold_in_candidates` = no), and nothing else explains the failure better. | Biology, turn 1: "why do things seem scarier at night?" The gold passage, a study of startle in the dark, is not among the candidates; parenting pages about children's fear of the dark fill the top. |
| E2 | Duplicate-text miss | A top passage has exactly the same text as a gold passage but a different identifier, so it counts as wrong. | Biology, turn 1: "why do we see shapes when we press on our closed eyes?" Rank 9 repeats the gold Phosphene passage word for word under another identifier. |
| E3 | History drift | The question moves to a new sub-topic, and the top passages still answer an earlier turn. | Biology, turn 3: the question turns to serotonin, but ranks 1 to 3 are the previous turn's passages on directed-attention fatigue. |
| E4 | Prior over-persistence | The question stays on the earlier topic, but passages carried over from the previous turn's ranking sit above the gold. | Medical sciences, turn 3: "when shouldn't you do regular CPR after open-heart surgery?" A passage on CPR after a bypass, carried over from the earlier turn, stays at rank 1; the first gold passage ranks 8th. |
| E5 | Vocabulary or reasoning gap | The gold passage answers in different words, or only through a step the question does not state, so word matching cannot find it. | Robotics, turn 1: the question asks whether an apt install needs extra steps; the gold passage describes the plugin interface and shares almost none of those words. |
| E6 | Plausible unjudged | A top-3 passage that is not marked gold answers the question about as well as the gold. | Sustainable living, turn 1: "does soy ink's slower drying make it hard to use?" Rank 1 states that soy inks dry more slowly, the same fact as the gold passage, but it is not judged relevant. |
| E7 | Other | None of the above; say what happened. | (Constructed example) A passage from an unrelated topic ranks first and nothing in the question or history explains why. |

**When you finish.** Save your copy and send it back. The import is
`python scripts/human_labels.py import --labeller 1 <your file>` (or `--labeller 2`), then
`python scripts/human_labels.py score`.
