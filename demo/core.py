"""Demo core: explain one development turn with the SAVED Drift-PR checkpoint (no training).

Used by demo/app.py (Gradio); the preloaded cases come from results/errors/examples.json.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config, rooted  # noqa: E402
from src.data import load_documents, load_turns  # noqa: E402
from src.drift import FEATURES, DomainIndex, build_records, rank  # noqa: E402
from src.metrics import query_metrics  # noqa: E402
from src.ranking import predict  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "S7_drift_pr" / "seed42.json"
DOMAINS = ("drones", "politics")
def _cases():
    """The three preloaded cases, read from results/errors/examples.json (scripts/select_examples.py),
    so the demo always shows the same turns as the paper's Table 6."""
    ex = json.loads((ROOT / "results" / "errors" / "examples.json").read_text(encoding="utf-8"))["examples"]
    names = {"success": "Success", "history_drift_demo": "History-drift failure (E3)",
             "demo_vocab_gap": "Vocabulary or reasoning gap (E5, team label)"}
    return {f"{label}: {ex[k]['domain'].capitalize()}, turn {ex[k]['turn']}": (ex[k]["domain"], ex[k]["qid"])
            for k, label in names.items()}


CASES = _cases()


@lru_cache(maxsize=None)
def model():
    return json.loads(CHECKPOINT.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def domain(dom: str):
    """Corpus, BM25 index (cached on disk under demo/cache), dev turns and qrels for one domain."""
    cfg = load_config("configs/main.json")
    data = rooted(cfg["data_root"])
    docs, _ = load_documents(data / "track2_recor" / dom / "documents.jsonl")
    index = DomainIndex(docs, bm25=cfg["bm25"], cache_dir=str(ROOT / "demo" / "cache"), name=f"demo_{dom}")
    rows, qrels = load_turns(str(data), dom, "dev")
    qrels = {q: {d: 1 for d in g if d in docs} for q, g in qrels.items()}
    return docs, index, rows, qrels, cfg


def conversations(dom: str):
    _, _, rows, _, _ = domain(dom)
    out = {}
    for r in sorted(rows, key=lambda r: (r["conv_id"], r["turn_id"])):
        out.setdefault(r["conv_id"], []).append(r["turn_id"])
    return out


def explain(dom: str, qid: str, k: int = 10) -> dict:
    docs, index, rows, qrels, cfg = domain(dom)
    target = next(r for r in rows if r["qid"] == qid)
    conv = [r for r in rows if r["conv_id"] == target["conv_id"] and r["turn_id"] <= target["turn_id"]]
    rec = build_records(conv, qrels, index, cfg["candidate_k"], keep_unscored=True)[-1]
    m = model()
    scores = predict(m, rec["x"])
    order = rank(scores, 100)
    ranked = [rec["ids"][j] for j in order]
    gold = rec["qrels"]
    z = ((rec["x"] - np.array(m["mean"])) / np.array(m["scale"]))[:, m["keep"]]
    contrib = z * np.array(m["weights"])
    names = [FEATURES[i] for i in m["keep"]]
    top = []
    for pos, j in enumerate(order[:k], 1):
        top.append({"rank": pos, "id": rec["ids"][j], "gold": rec["ids"][j] in gold, "score": float(scores[j]),
                    "text": docs[rec["ids"][j]], "contrib": dict(zip(names, map(float, contrib[j])))})
    bm25 = [{"rank": i + 1, "id": d, "gold": d in gold, "text": docs[d]} for i, d in enumerate(rec["bm25_history"][:k])]
    return {"qid": qid, "raw_qid": target["raw_qid"], "domain": dom, "turn": target["turn_id"],
            "question": target["query"], "history": rec["row"]["history"], "novelty": rec["novelty"],
            "gold": {g: docs[g] for g in gold}, "drift_pr": top, "bm25_history": bm25,
            "ndcg10": {"drift_pr": query_metrics(ranked, gold)["ndcg10"],
                       "bm25_history": query_metrics(rec["bm25_history"], gold)["ndcg10"]},
            "candidates": len(rec["ids"]), "gold_in_candidates": int(rec["y"].sum()),
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/")}
