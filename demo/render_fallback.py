"""Fallback for the live demo: render the three preloaded cases to PNG (demo/fallback/).

    python demo/render_fallback.py

Same computation as the app (demo/core.py, saved checkpoint, no training).
"""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from core import CASES, ROOT, explain  # noqa: E402

OUT = ROOT / "demo" / "fallback"
INK, INK2, GOLD, OTHER = "#191919", "#666666", "#00b894", "#257de0"


def wrap(t, w, n):
    t = " ".join(t.split())
    lines = textwrap.wrap(t, w)
    return "\n".join(lines[:n]) + (" ..." if len(lines) > n else "")


def render(name, e, path):
    fig = plt.figure(figsize=(13, 8.2))
    fig.text(0.02, 0.97, f"{name}  |  {e['raw_qid']} ({e['domain']}, turn {e['turn']})  |  saved checkpoint, not live training",
             fontsize=12, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.93, "Q: " + wrap(e["question"], 150, 2), fontsize=10, color=INK, va="top")
    fig.text(0.02, 0.88, "History (end): " + wrap(e["history"][-400:] if e["history"] else "(first turn)", 170, 3),
             fontsize=8.5, color=INK2, va="top")
    fig.text(0.02, 0.81, f"novelty = {e['novelty']:.2f}    nDCG@10: Drift-PR {e['ndcg10']['drift_pr']:.3f}   "
             f"BM25 + history {e['ndcg10']['bm25_history']:.3f}    gold in candidates: {e['gold_in_candidates']} of {len(e['gold'])}",
             fontsize=10, color=INK, va="top")
    for col, (title, items) in enumerate((("Drift-PR top 10", e["drift_pr"]), ("BM25 + history top 10", e["bm25_history"]))):
        x = 0.02 + 0.33 * col
        fig.text(x, 0.76, title, fontsize=10.5, weight="bold", color=INK, va="top")
        for i, it in enumerate(items):
            fig.text(x, 0.725 - 0.066 * i, f"{it['rank']:>2}. {'[gold] ' if it['gold'] else ''}{it['id']}\n    " +
                     wrap(it["text"], 50, 1), fontsize=7.6, color=GOLD if it["gold"] else INK, va="top", family="monospace")
    ax = fig.add_axes([0.72, 0.08, 0.26, 0.64])
    it = e["drift_pr"][0]
    kv = sorted(it["contrib"].items(), key=lambda t: abs(t[1]))
    ax.barh([k for k, _ in kv], [v for _, v in kv], color=[GOLD if v >= 0 else "#ec4647" for _, v in kv], height=0.7)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(f"w*z for rank 1 ({'gold' if it['gold'] else 'not gold'})", fontsize=9.5, loc="left")
    ax.tick_params(labelsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for i, (name, (dom, qid)) in enumerate(CASES.items(), 1):
        e = explain(dom, qid)
        p = OUT / f"case{i}.png"
        render(name, e, p)
        summary[name] = {"qid": qid, "png": p.name, "ndcg10": e["ndcg10"], "novelty": e["novelty"]}
        print(name, e["ndcg10"])
    (OUT / "cases.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
