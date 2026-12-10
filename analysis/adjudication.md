# Adjudication of the human error labels

The two labellers disagree on 9 of 30 turns. For each, the team decides the agreed
label after discussing it and writes it in `analysis/adjudication.csv` (column `agreed_label`).
No script or assistant chooses these labels. Then run `python scripts/human_labels.py score`.

## Turn 6 (sustainable_living, turn 3)

**Question.** Are there any plants around here that actually kill mosquitoes, not just keep them away?

- Labeller 1: **E6** (Plausible unjudged). No gold passage entered the candidates (E1), and ranks 1–3 discuss repellent and companion plants around the question's mosquito-killing/repelling topic without a judged gold match.
- Labeller 2: **E1** (Retrieval miss). No gold passage entered the candidates (E1), and ranks 1–3 return general plant repellent and companion-planting passages rather than plants that kill mosquitoes.
- Agreed label: E1

## Turn 7 (earth_science, turn 6)

**Question.** Is that why places like Western Europe get their coldest days way after the solstice compared to somewhere inland?

- Labeller 1: **E3** (History drift). The question asks about Western Europe's post-solstice cold lag versus inland areas, while ranks 1–3 repeat seasonal-lag/insolation passages from earlier context ahead of the first gold passage at rank 4.
- Labeller 2: **E5** (Vocabulary or reasoning gap). The question asks why Western Europe gets its coldest days well after the solstice versus inland areas, which does not lexically match the gold passage at rank 4 despite seasonal-lag passages at ranks 1–3.
- Agreed label: E3

## Turn 9 (psychology, turn 3)

**Question.** Do people who pick their nose like that usually have other habits, like skin picking or hair pulling?

- Labeller 1: **E6** (Plausible unjudged). Ranks 1–3 discuss DSM-5/ICD-10 classification, diagnostic debate, and trichotillomania links around compulsive picking/body-focused habits while the first gold passage sits at rank 4.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Asking if nose-picking co-occurs with skin-picking or hair-pulling has weak lexical overlap with the rank-4 gold passage, while ranks 1–3 cover DSM-5/ICD-10 classification and trichotillomania.
- Agreed label: E5

## Turn 17 (psychology, turn 2)

**Question.** Are there certain mental habits that make us more likely to change our minds for no real reason?

- Labeller 1: **E6** (Plausible unjudged). Although the gold passages sit at rank 5 on confirmation bias, ranks 1–3 bring up inner dialogue/rumination, acute stress reactions, and mind-reading thoughts around mental habits and belief/perception shifts.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Asking about mental habits that cause unexplained mind changes has weak lexical overlap with the rank-5 confirmation-bias gold passages, while ranks 1–3 cover rumination, stress response, and mind-reading.
- Agreed label: E5

## Turn 22 (sustainable_living, turn 3)

**Question.** What if I just turn it up to 70°C for a bit each day—would that actually keep things safe?

- Labeller 1: **E3** (History drift). The turn asks whether turning water up to 70°C each day keeps things safe, while rank 1 is an unrelated deodorant comment and ranks 2–3 reflect prior hot-water/Legionella context ahead of the first gold passage at rank 5.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Asking whether heating water to 70°C daily keeps it safe has low lexical overlap with the rank-5 gold passage, while rank 1 is off-topic (deodorant) and ranks 2–3 cover Legionella/hot-water cylinders.
- Agreed label: E5

## Turn 41 (law, turn 3)

**Question.** Did moving away from the old 'train of inquiry' test actually make things more consistent between different law firms?

- Labeller 1: **E6** (Plausible unjudged). Rank 1 introduces the Peruvian Guano 'train of enquiry' discovery test and ranks 2–3 cover document-review/discovery burden around the gold passages starting at rank 4.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Asking whether replacing the 'train of inquiry' test improved cross-firm consistency has weak lexical overlap with the rank-4 gold passages, while ranks 1–3 cover Peruvian Guano and discovery review.
- Agreed label: E5

## Turn 55 (medicalsciences, turn 1)

**Question.** In condom sizing, what exactly does 'nominal width' mean and how do manufacturers figure it out?

- Labeller 1: **E6** (Plausible unjudged). Rank 3 explicitly defines nominal width as the flat-laid width/diameter near the open end of a condom alongside ranks 1–2 on condom sizing/fit, while the first gold passage sits at rank 4.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Asking what 'nominal width' means and how manufacturers measure it has weak lexical overlap with the rank-4 gold passages, while ranks 1–2 cover condom sizing/fit and rank 3 defines nominal width.
- Agreed label: E6

## Turn 58 (law, turn 2)

**Question.** What actually makes the 22nd Amendment work on its own, but not that part of the 14th?

- Labeller 1: **E6** (Plausible unjudged). Rank 1 is gold on the 22nd Amendment, while ranks 2–3 also address 22nd Amendment ballot eligibility and enforcement arguments alongside the gold passage.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Explaining why the 22nd Amendment is self-executing unlike part of the 14th Amendment requires reasoning beyond lexical match with the rank-1 gold passage, while ranks 2–3 also touch on 22nd Amendment ballot challenges.
- Agreed label: E5

## Turn 59 (law, turn 3)

**Question.** But what happens if some people think an arrangement isn’t reasonable, but others still see it as reasonable?

- Labeller 1: **E6** (Plausible unjudged). Although rank 1 is gold, ranks 2–3 discuss the double-reasonableness test and tribunal safeguard in ways closely tied to the question while the first gold passage sits at rank 1.
- Labeller 2: **E5** (Vocabulary or reasoning gap). Although rank 1 is gold, the question asks about split views on reasonableness ('some people think... others still see it as reasonable'), while ranks 2–3 address double-reasonableness wording and tribunal review.
- Agreed label: E5

