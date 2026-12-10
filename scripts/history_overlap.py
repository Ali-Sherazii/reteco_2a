"""How many words the history shares with the gold passages -> results/history_overlap.json.

    python scripts/history_overlap.py

For every training turn after the first: the number of distinct analysed terms (A1 analyser)
that the best gold passage shares with the current question alone, and with the question plus
the supplied history (the E5 rule's overlap, analysis/error_rubric.md). Training turns only, so
no development data is read. Used on the slides as a descriptive fact about the data.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data import list_domains, load_documents, load_turns  # noqa: E402
from src.text_utils import analyze  # noqa: E402


def history(row):
    h = row["history"] if row["turn_id"] > 1 else ""
    return "" if h.strip().lower() in {"none", "no previous conversation."} else h


def main():
    root = ROOT / load_config("configs/main.json")["data_root"]
    q_only, q_hist, per = [], [], {}
    for dom in list_domains(str(root), 2):
        docs = load_documents(root / "track2_recor" / dom / "documents.jsonl")[0]
        rows, qrels = load_turns(str(root), dom, "train")
        a, b = [], []
        for r in rows:
            gold = [g for g in qrels.get(r["qid"], {}) if g in docs]
            if r["turn_id"] < 2 or not gold:
                continue
            tq, tqh = set(analyze(r["query"])), set(analyze(r["query"] + " " + history(r)))
            gt = [set(analyze(docs[g])) for g in gold]
            a.append(max(len(tq & t) for t in gt))
            b.append(max(len(tqh & t) for t in gt))
        per[dom] = {"turns": len(a), "question_only": float(np.mean(a)), "question_plus_history": float(np.mean(b))}
        q_only += a
        q_hist += b
        print(f"{dom:20s} {len(a):5d} turns  {np.mean(a):6.2f} -> {np.mean(b):6.2f}")
    out = {"definition": "mean over training turns 2+ of the largest number of distinct analysed terms (A1 "
                         "analyser) a gold passage shares with the question, or with the question plus history",
           "turns": len(q_only), "question_only": float(np.mean(q_only)),
           "question_plus_history": float(np.mean(q_hist)), "per_domain": per}
    (ROOT / "results" / "history_overlap.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8",
                                                           newline="\n")
    print(json.dumps({k: out[k] for k in ("turns", "question_only", "question_plus_history")}))


if __name__ == "__main__":
    main()
