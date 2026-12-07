"""Representative examples for the paper and the demo -> results/errors/examples.json.

    python scripts/select_examples.py

Success: among Drones or Politics dev turns (turn > 1) where seed-42 Drift-PR reaches
nDCG@10 >= 0.8, the one with the largest gain over BM25 + history (ties by turn id). Failures: hand-picked from the drafted manual
sample (analysis/manual_sample.csv) for clarity, one per category; the pick is recorded, and the
labels are Claude's drafts, not the team's.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data import load_documents, load_turns  # noqa: E402
from src.ranking import dump  # noqa: E402

PICKS = {"history_drift": 11, "history_drift_demo": 44, "duplicate_text_miss": 7, "vocabulary_gap": 54,
         "plausible_unjudged": 42}
DEMO_DOMAINS = ("drones", "politics")


def per_turn(name, seed):
    s = json.loads((ROOT / "results" / "dev" / "systems" / f"{name}.json").read_text(encoding="utf-8"))
    run = next(r for r in s["per_seed"] if r["seed"] == seed)
    return {m["qid"]: m for m in run["per_turn"]}


def ranked(name, seed, domain, raw_qid, k=10):
    import gzip
    p = ROOT / "runs" / "dev" / name / f"seed{seed}" / f"{domain}.trec.gz"
    out = []
    for line in gzip.open(p, "rt", encoding="utf-8"):
        q, _, d, r, _, _ = line.split()
        if q == raw_qid and int(r) <= k:
            out.append(d)
    return out


def snip(t, n=320):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


def main():
    cfg = load_config("configs/main.json")
    root = ROOT / cfg["data_root"]
    s7, s2 = per_turn("S7_drift_pr", 42), per_turn("S2_bm25_history", 0)
    cand = [q for q, m in s7.items() if m["domain"] in DEMO_DOMAINS and m["turn"] > 1 and m["ndcg10"] >= 0.8]
    best = max(cand, key=lambda q: (s7[q]["ndcg10"] - s2[q]["ndcg10"], q))
    sample = {int(r["sample_id"]): r for r in csv.DictReader(open(ROOT / "analysis" / "manual_sample.csv", encoding="utf-8"))}
    picks = {"success": {"qid": best, "how": "Drones/Politics, turn > 1, Drift-PR nDCG@10 >= 0.8, largest gain over BM25+history"}}
    for k, sid in PICKS.items():
        r = sample[sid]
        picks[k] = {"qid": f"{r['domain']}|{r['qid']}", "how": f"manual sample #{sid}, draft label {r['draft_label']}",
                    "draft_label": r["draft_label"], "draft_reason": r["draft_reason"]}
    docs_cache, rows_cache = {}, {}
    out = {"note": "Failure examples are hand-picked from Claude's draft labels; labels are not human-verified.", "examples": {}}
    for k, p in picks.items():
        dom, raw = p["qid"].split("|", 1)
        if dom not in docs_cache:
            docs_cache[dom] = load_documents(root / "track2_recor" / dom / "documents.jsonl")[0]
            rows, qrels = load_turns(str(root), dom, "dev")
            rows_cache[dom] = ({r["qid"]: r for r in rows}, qrels)
        docs = docs_cache[dom]
        rows, qrels = rows_cache[dom]
        row, gold = rows[p["qid"]], qrels[p["qid"]]
        top7, top2 = ranked("S7_drift_pr", 42, dom, raw), ranked("S2_bm25_history", 0, dom, raw)
        h = row["history"] if row["turn_id"] > 1 else ""
        out["examples"][k] = {
            **p, "domain": dom, "raw_qid": raw, "turn": row["turn_id"], "question": row["query"],
            "history_tail": snip(h[-500:], 500) if h and not h.startswith("No previous") else "",
            "novelty": s7[p["qid"]]["novelty"],
            "ndcg10": {"S7_drift_pr_seed42": s7[p["qid"]]["ndcg10"], "S2_bm25_history": s2[p["qid"]]["ndcg10"]},
            "gold": [{"id": g, "text": snip(docs[g])} for g in sorted(gold)],
            "drift_pr_top3": [{"id": d, "gold": d in gold, "text": snip(docs[d])} for d in top7[:3]],
            "bm25_history_top3": [{"id": d, "gold": d in gold, "text": snip(docs[d])} for d in top2[:3]],
            "drift_pr_first_gold_rank": next((i + 1 for i, d in enumerate(top7) if d in gold), None),
        }
    dump(ROOT / "results" / "errors" / "examples.json", out)
    for k, e in out["examples"].items():
        print(f"{k:22s} {e['domain']:18s} {e['raw_qid']:22s} S7 {e['ndcg10']['S7_drift_pr_seed42']:.3f} S2 {e['ndcg10']['S2_bm25_history']:.3f}  Q: {e['question'][:70]}")


if __name__ == "__main__":
    main()
