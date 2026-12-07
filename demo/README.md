# Drift-PR demo

**What it is.** A local Gradio app that ranks passages for a chosen development turn of the
Drones or Politics domain with the **saved** Drift-PR checkpoint
(`checkpoints/S7_drift_pr/seed42.json`). Nothing is trained at demo time. It runs on a laptop CPU,
needs no credentials and calls no external service.

## Run

```bash
python scripts/download_data.py          # once: RETECO v1.1 into work/reteco_data
python demo/app.py                       # open http://127.0.0.1:7860
```

The first start builds the BM25 index for the two domains and caches it in `demo/cache/`
(seconds); later starts reuse the cache.

## What it shows

Pick a preloaded case, or a domain, conversation and turn, then press **Rank**. The page shows:

- the question and the supplied history, and the lexical novelty of the question;
- the Drift-PR top 10 next to the BM25 + history top 10, with judged gold passages marked;
- nDCG@10 of both rankings for that turn, and how many gold passages entered the candidates;
- for any Drift-PR passage, the per-feature contribution w·z to its score.

The three preloaded cases are a success (Politics), a history-drift failure (Drones) and a
plausible-but-unjudged failure (Drones), the cases discussed in the paper. Their scores match the
evaluated runs exactly, because the app uses the same code path and checkpoint.

## Fallback

`python demo/render_fallback.py` renders the same three cases to `demo/fallback/case1.png`,
`case2.png` and `case3.png` (also committed), with the same content as the live page.

**Short screen recording** (two minutes is enough): start the app and open the page. Start a
recorder: Windows Game Bar (Win+Alt+R), macOS Screenshot toolbar (Shift+Cmd+5) or OBS Studio.
Click each preloaded case in turn, point at the gold marks and the nDCG line, then open the
contribution table for the top passage. Stop the recording and save it next to the screenshots.
