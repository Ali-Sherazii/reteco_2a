# Recording the fallback video (about 90 seconds)

A team member records this on their own screen; it is the fallback if the live demo fails during
the talk. Do not assemble a video from the screenshots and call it a recording.

**Before you start**

1. Start the demo: `python demo/run_offline.py` (or `python demo/app.py`), wait for
   "Running on local URL", and open http://127.0.0.1:7860 in a browser. Zoom the page to 90% so
   both rankings fit side by side.
2. Close notifications and other windows. Start the recorder: Windows Game Bar (Win+Alt+R), the
   macOS Screenshot toolbar (Shift+Cmd+5, "Record selected portion") or OBS Studio, set to record
   only the browser window. Record the narration with it.

**Script** (times are targets; read the narration in plain words)

| Time | Click | Say |
|---|---|---|
| 0:00-0:10 | Nothing; show the page top. | "This demo runs the saved Drift-PR checkpoint on a laptop CPU. Nothing is trained, and it needs no network." |
| 0:10-0:35 | Click the first preloaded case, **Success: Politics, turn 4**. Wait for the tables. Hover over the question, then the novelty and the nDCG@10 line. | "The question never names the bill; the history does. Drift-PR puts a gold passage first, marked with a tick, and scores 0.839, a little above BM25 plus history." |
| 0:35-0:45 | Scroll to **Contributions** and point at the top three rows. | "Each feature's contribution to the top passage: the history BM25 scores do most of the work." |
| 0:45-1:05 | Scroll up; click **History-drift failure (E3): Politics, turn 3**. Point at rank 1, then at the question. | "Here the question moves to a new topic, but the top passages still answer an earlier turn. Both systems score zero." |
| 1:05-1:25 | Click **Vocabulary or reasoning gap (E5, team label): Drones, turn 5**. Point at ranks 1 to 3, then at the first gold mark. | "The top three are buying guides and reviews of other drones. The gold passage shares few words with the question, so it sits at rank 4. Both of our labellers called this a vocabulary gap." |
| 1:25-1:30 | Scroll to the top. | "The same three screens are in demo/fallback if the live demo fails." |

**After recording.** Trim the start and end, keep it under two minutes, and save it as
`demo/fallback/demo_recording.mp4`. Then add it to the hand-in zip (see `submission/README.txt`).
