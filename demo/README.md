# Drift-PR demo

**What it is.** A local Gradio app that ranks passages for a chosen development turn of the
Drones or Politics domain with the **saved** Drift-PR checkpoint
(`checkpoints/S7_drift_pr/seed42.json`) and a cached BM25 index. Nothing is trained at demo time.
It runs on a laptop CPU, needs no GPU (torch is not even installed for it), no credentials and no
network.

## Run

```bash
python -m pip install -r demo/requirements.txt   # once, in any Python 3.11 environment
python scripts/download_data.py                  # once: RETECO v1.1 into work/reteco_data
python demo/app.py                               # then open http://127.0.0.1:7860
```

The first start builds the BM25 index for the two domains and caches it in `demo/cache/`
(seconds); later starts reuse the cache.

**Offline check.** `python demo/run_offline.py` starts the same app with every connection or
DNS lookup that leaves this machine refused and logged, and writes
`demo/fallback/offline_check.json`. On 2026-12-10, run from a fresh virtual environment with only
`demo/requirements.txt` installed, it blocked nothing and never imported torch.

## What it shows

Pick a preloaded case, or a domain, conversation and turn, then press **Rank**. The page shows:

- the question and the supplied history, and the lexical novelty of the question;
- the Drift-PR top 10 next to the BM25 + history top 10, with judged gold passages marked ✓;
- nDCG@10 of both rankings for that turn, and how many gold passages entered the candidates;
- for any Drift-PR passage, the per-feature contribution w·z to its score.

The three preloaded cases are read from `results/errors/examples.json`, the file behind the
paper's examples table and slide 14, so they cannot drift apart:

| Case | Turn | Rule |
|---|---|---|
| Success | Politics, `ex_90388_turn_4` | largest gain over BM25 + history among Drones/Politics turns with nDCG@10 >= 0.8 |
| History-drift failure (E3) | Politics, `ex_89563_turn_3` | first E3 turn in sorted id order among the two demo domains |
| Vocabulary or reasoning gap (E5) | Drones, `ex_2324_turn_5` | in the 30-turn human sample; both team labellers chose E5 |

Their scores match the evaluated runs exactly, because the app uses the same code path and
checkpoint (`demo/fallback/cases.json`).

## Fallback

`demo/fallback/case1.png` to `case3.png` are full-page screenshots of the three cases, taken from
the running app with Playwright: start `python demo/run_offline.py`, then run
`python demo/screenshot_fallback.py` (it drives the installed Edge, or Chrome with
`--channel chrome`, and blocks every request that leaves 127.0.0.1). The script also checks that
each page shows the turn and nDCG@10 of `results/errors/examples.json`.

A screen recording is not included: a team member records it by following `demo/RECORDING.md`.
