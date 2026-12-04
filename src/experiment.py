"""Shared plumbing for Phase 2-4: load cached records, restrict candidates, score, aggregate."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cache import load_domain
from .config import rooted
from .data import list_domains, load_turns
from .drift import feature_indices, rank
from .metrics import query_metrics
from .ranking import fit_ranker, predict

BRIGHT = {"biology", "earth_science", "economics", "psychology", "robotics", "sustainable_living"}
CACHES = {"main": "work/features/main", "a7_no_answers": "work/features/a7_no_answers"}


def doc_ids(data_root, domain) -> list:
    ids = []
    with open(Path(data_root) / "track2_recor" / domain / "documents.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                ids.append(str(r.get("id", r.get("doc_id"))))
    return ids


class Data:
    """Corpus IDs and qrels per domain, loaded once."""

    def __init__(self, data_root, domains=None, splits=("train",)):
        self.root = str(rooted(data_root))
        self.domains = domains or list_domains(self.root, 2)
        self.splits = tuple(splits)
        self.ids = {d: doc_ids(self.root, d) for d in self.domains}
        self.qrels = {}
        for d in self.domains:
            idset = set(self.ids[d])
            for sp in self.splits:
                _, q = load_turns(self.root, d, sp)
                for k, g in q.items():
                    g = {x: 1 for x in g if x in idset}
                    if g:
                        self.qrels[k] = g

    def records(self, split, cache="main"):
        if split not in self.splits:
            raise ValueError(f"split {split!r} was not loaded (loaded: {self.splits})")
        out = []
        for d in self.domains:
            recs, _ = load_domain(rooted(CACHES.get(cache, cache)) / f"{d}_{split}", self.ids[d], self.qrels)
            out += recs
        return out


def restrict(records, mode):
    """Candidate set for a system: the full union (Eq. 1) or BM25-history top 100 only."""
    if mode == "union":
        return records
    if mode != "history_top100":
        raise ValueError(mode)
    out = []
    for r in records:
        keep = np.isin(r["cand_rows"], r["hist_rows"][:100])
        out.append({**r, "x": r["x"][keep], "y": r["y"][keep], "cand_rows": r["cand_rows"][keep],
                    "ids": [d for d, k in zip(r["ids"], keep) if k]})
    return out


def fit(records, spec, l2, seed, cfg):
    hp = {"hard_negatives": cfg["hard_negatives"], "random_negatives": cfg["random_negatives"],
          "max_iterations": cfg["max_iterations"], "l2": l2}
    return fit_ranker(records, hp, seed, spec["kind"], feature_indices(spec["features"]), spec.get("weighting", "balanced"))


def ranking(model, r, k=100):
    return [r["ids"][j] for j in rank(predict(model, r["x"]), k)]


def turn_metrics(r, ranked) -> dict:
    m = query_metrics(ranked, r["qrels"])
    row = r["row"]
    m.update(qid=row["qid"], raw_qid=row["raw_qid"], domain=row["domain"], conv_id=row["conv_id"],
             turn=row["turn_id"], split=row["split"], novelty=r["novelty"],
             source="BRIGHT" if row["domain"] in BRIGHT else "StackExchange",
             candidate_recall=len(set(r["ids"]) & set(r["qrels"])) / len(r["qrels"]))
    return m


def macro(per_turn, key="ndcg10") -> float:
    by = defaultdict(list)
    for m in per_turn:
        by[m["domain"]].append(m[key])
    return float(np.mean([np.mean(v) for v in by.values()]))


def per_domain(per_turn, key="ndcg10") -> dict:
    by = defaultdict(list)
    for m in per_turn:
        by[m["domain"]].append(m[key])
    return {d: float(np.mean(v)) for d, v in sorted(by.items())}


def baseline_lists(r) -> dict:
    """S1-S3 top-100 rankings from the cached BM25 lists."""
    return {"S1_bm25_current": r["cur_rows"], "S2_bm25_history": r["hist_rows"][:100],
            "S3_bm25_prev_questions": r["prevq_rows"]}
