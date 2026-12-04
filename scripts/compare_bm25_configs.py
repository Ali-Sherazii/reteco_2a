"""Train-only comparison of the two BM25 configurations (no dev data is read).

    python scripts/compare_bm25_configs.py --domains drones [--data work/reteco_data]

For each domain and each configuration ("a1", "a2"), scores S1 (current question),
S2 (question + full history) and S3 (question + earlier questions) on the TRAINING turns:
top 100 per turn, ties in corpus row order, nDCG@10 via the shared metric, domain-macro.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import load_documents, load_turns  # noqa: E402
from src.drift import bm25_query, rank  # noqa: E402
from src.metrics import query_metrics  # noqa: E402
from src.retrieval import BM25_CONFIGS, BM25Index  # noqa: E402

MODES = {"S1_current": "current", "S2_history": "history", "S3_prev_questions": "prev_questions"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work/reteco_data")
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--out", default="results/bm25_config_train.json")
    a = ap.parse_args()
    per_domain = {}
    for dom in a.domains:
        docs, _ = load_documents(ROOT / a.data / "track2_recor" / dom / "documents.jsonl")
        rows, qrels = load_turns(str(ROOT / a.data), dom, "train")
        rels = {q: {d: 1 for d in g if d in docs} for q, g in qrels.items()}
        ids = list(docs)
        per_domain[dom] = {}
        for name, cfg in BM25_CONFIGS.items():
            bm = BM25Index(ids, list(docs.values()), analyzer=cfg["analyzer"],
                           official_query_weighting=cfg["official_query_weighting"])
            scores = {m: [] for m in MODES}
            prev = {}
            for r in sorted(rows, key=lambda r: (r["conv_id"], r["turn_id"])):
                if rels.get(r["qid"]):
                    for m, mode in MODES.items():
                        top = rank(bm.score_all(bm25_query(r, mode, prev.get(r["conv_id"], []), cfg["history_sep"])), 100)
                        scores[m].append(query_metrics([ids[j] for j in top], rels[r["qid"]])["ndcg10"])
                prev.setdefault(r["conv_id"], []).append(r["query"])
            per_domain[dom][name] = {m: float(np.mean(v)) for m, v in scores.items()}
            per_domain[dom][name]["turns"] = len(scores["S1_current"])
    macro = {name: {m: float(np.mean([per_domain[d][name][m] for d in per_domain])) for m in MODES} for name in BM25_CONFIGS}
    out = {"split": "train", "domains": a.domains, "configs": BM25_CONFIGS, "macro_ndcg10": macro, "per_domain": per_domain}
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
