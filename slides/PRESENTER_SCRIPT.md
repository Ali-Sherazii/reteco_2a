# Presenter script: 12-minute talk plus live demo

Deck: `slides/slides.pdf` (presenting version, 19 slides, 51 build steps). Practise with
`slides/slides_notes.pdf`, which prints the speaker notes after each slide. The split below is a
proposal, even across the four of us; swap slides if the team prefers. "Click" means advance one
build step; the last click on a slide moves to the next slide.

| Slide | Presenter | Target | Clicks inside the slide |
|---|---|---|---|
| 1 Title | Ayesha Tariq | 0:20 | none |
| 2 History helps, and can hold it back | Ayesha Tariq | 0:45 | 1: the history-drift example; 2: the question "Can a ranker learn ...?" |
| 3 Task | Ayesha Tariq | 0:40 | 1: the four data cards |
| 4 Three properties of the data | Ayesha Tariq | 0:45 | 1: "evidence repeats"; 2: "duplicate passages" |
| 5 Hypothesis and research questions | Ayesha Tariq | 0:40 | 1: RQ1; 2: RQ2; 3: RQ3 |
| 6 Drift-PR | Roshan Jalil | 0:50 | 1: the two turn-level signals; 2: the three history features |
| 7 Experimental design | Roshan Jalil | 0:45 | 1: protocol bullets (folds, seeds, bootstrap, threshold) |
| 8 Main results | Roshan Jalil | 0:45 | 1: pretrained systems; 2: learned re-rankers and the Drift-PR bullets |
| 9 A consistent but negligible gain (primary comparisons) | Roshan Jalil | 0:45 | 1: P2 row and card; 2: P3 row and card |
| 10 Ablations | Syed Ali Hassan Jaffri | 0:45 | 1: the two large effects (A7, A10) |
| 11 Robustness | Syed Ali Hassan Jaffri | 0:40 | 1: seeds bullet; 2: P2 by source; 3: novelty bullet |
| 12 Fine-tuned E5 by source | Syed Ali Hassan Jaffri | 0:40 | 1: E5 points, the table and the text |
| 13 Error analysis | Syed Ali Hassan Jaffri | 0:45 | 1: first turns; 2: the strict drift count; 3: manual-label bullet and the orange note |
| 14 Successes and failures | Muaz Waseem | 0:45 | 1: vocabulary gap; 2: history drift |
| 15 Comparison and cost | Muaz Waseem | 0:40 | none |
| 16 Demo | Muaz Waseem | 0:20 | 1-3: the pipeline boxes; 4: the two cards. Then switch to the demo |
| Live demo | Muaz Waseem (one teammate drives the mouse) | 3:00 | see below; not counted in the 12 minutes |
| 17 Demo screens | Muaz Waseem | 0:15 | none; skip it if the live demo worked, show it if it failed |
| 18 Findings, limitations, next steps | Muaz Waseem | 0:35 | 1: limitations; 2: next steps |
| 19 Conclusion | Muaz Waseem | 0:20 | 1: the three cards |

Time per presenter: Ayesha 3:10, Roshan 3:05, Syed Ali 2:50, Muaz 2:55, plus the demo. Total
12:00 for the slides.

## Live demo (3 minutes)

Before the talk: `python demo/app.py` and open http://127.0.0.1:7860 (it needs no network). Keep
`demo/fallback/` open in a second window in case the app fails.

1. Pick the preloaded **success** case. Point at the question, the history and the novelty value.
   Show the Drift-PR top 10 with the gold marks next to BM25 + history, and the two nDCG@10 values.
2. Pick the **history-drift failure**. Show that the top passages answer the earlier turn, and that
   the gold passage sits lower.
3. Pick the **vocabulary-gap** case (team label E5). Point at the top three, which review specific
   drones, and at the first gold mark lower down. Open the feature contributions for the top passage and show which features push
   it up.
4. Say that the app uses the saved checkpoint and does no training.

If the app fails, show `demo/fallback/case1.png` to `case3.png` in the same order.

## Handover lines

- Ayesha to Roshan: "Roshan will show how Drift-PR turns this hypothesis into a ranker."
- Roshan to Syed Ali: "Syed Ali will show which parts of the model matter."
- Syed Ali to Muaz: "Muaz will show examples, the comparison and the demo."
