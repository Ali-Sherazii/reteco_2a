"""Drift-PR candidates and features (Assignment 2, Eqs. 1-3 and Table 1).

For turn t with question q, supplied history H and domain corpus C:
  candidates  C_t = Top100(BM25(q)) U Top100(BM25(q + H))                      (Eq. 1)
  novelty     nu_t = |T(q) minus T(H)| / max(1, |T(q)|), 1 on a first turn     (Eq. 2)
  prior       u_t(p) = 1 / rank of p in the previous turn's full-history BM25
              top 100, else 0; reset at every conversation boundary             (Eq. 3)
Gold labels are attached to a record only after its candidates and features exist,
so labels can never shape either.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .retrieval import BM25Index, BM25_CONFIGS
from .text_utils import PRONOUNS, raw_tokens_a2

FEATURES = ["bm25", "bm25_norm", "recip_rank", "idf_cov", "bm25_cur_norm", "term_cov",
            "bm25_prevq_norm", "hist_match_log", "doc_len_log", "ana_x_cur", "ana_x_hist",
            "depth_x_cur", "prior", "gated_prior", "drift_match"]
BASE_FEATURES = FEATURES[:12]          # the classical-LR reconstruction
NO_HISTORY = {"none", "no previous conversation."}


def feature_indices(spec) -> list:
    """Column indices for a feature spec: "base" (first 12), "all" (15), a list mixing
    "base" and feature names (kept in the given order), or {"drop": [names]} from all 15."""
    if spec == "base":
        return list(range(len(BASE_FEATURES)))
    if spec == "all":
        return list(range(len(FEATURES)))
    if isinstance(spec, dict):
        drop = set(spec["drop"])
        unknown = drop - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown features {sorted(unknown)}")
        return [i for i, f in enumerate(FEATURES) if f not in drop]
    out = []
    for item in spec:
        out += feature_indices("base") if item == "base" else [FEATURES.index(item)]
    if len(out) != len(set(out)):
        raise ValueError(f"repeated feature in {spec}")
    return out


def rank(scores, k=None):
    """Best-first row indices. Exact ties keep corpus row order; IDs never enter scores."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return order if k is None else order[:k]


class DomainIndex:
    """Label-free, corpus-level state for one domain: BM25, analysed term sets, lengths."""

    def __init__(self, docs: dict, bm25: str = "a2", k1: float = 0.9, b: float = 0.4,
                 cache_dir=None, name: str = ""):
        cfg = BM25_CONFIGS[bm25]
        self.ids = list(docs)
        texts = list(docs.values())
        self.bm = BM25Index(self.ids, texts, k1, b, cache_dir=cache_dir, name=name,
                            official_query_weighting=cfg["official_query_weighting"],
                            analyzer=cfg["analyzer"])
        self.history_sep = cfg["history_sep"]
        self.analyze = self.bm.analyze
        self.terms = [set(self.analyze(t)) for t in texts]
        self.len_log = np.log1p([len(t.split()) for t in texts])


def bm25_query(row, mode: str, previous_questions, history_sep: str) -> str:
    """Query text of the lexical baselines. mode: "current" (S1), "history" (S2: question,
    then the full supplied history) or "prev_questions" (S3: question, then every earlier user
    question, no answers)."""
    q = row["query"]
    h = row["history"] if row["turn_id"] > 1 else ""
    if h.strip().lower() in NO_HISTORY:
        h = ""
    if mode == "current":
        return q
    if mode == "history":
        return q + history_sep + h if h else q
    if mode == "prev_questions":
        sep = "\n\n" if "\n" in history_sep else " "
        return q + sep + ("\n" if sep == "\n\n" else " ").join(previous_questions) if previous_questions else q
    raise ValueError(mode)


def _norm(a):
    return a / max(float(a.max()), 1e-12)


def build_records(rows, qrels, index: DomainIndex, candidate_k: int = 100, keep_unscored: bool = False,
                  history_mode: str = "full", extended: bool = False, history_depth: int = 1000,
                  timings: list = None):
    """Records for the turns of one domain, processed per conversation in turn order.

    rows: load_turns() rows of ONE domain (any split mix; conversations never interleave).
    Each record holds the candidate IDs, the raw 15-feature matrix x (one row per candidate),
    labels y, the turn's qrels, and the BM25 current/history top 100.

    history_mode "full" uses the supplied history (questions and answers). "questions_only"
    (ablation A7) replaces it by the conversation's earlier user questions, so the history
    BM25 list, the candidates, the history features, the novelty and the prior all lose the
    answers. extended=True adds corpus row indices for the cache: candidates, the history
    list to rank `history_depth`, and the current and previous-question (S3) top 100.
    """
    bm, terms, lens = index.bm, index.terms, index.len_log
    n_docs = len(index.ids)
    records, prev, prevquestions = [], {}, {}
    for r in sorted(rows, key=lambda r: (r["conv_id"], r["turn_id"])):
        t_start = time.perf_counter()
        cid, q = r["conv_id"], r["query"]
        if history_mode == "questions_only":
            h = "\n".join(prevquestions.get(cid, []))
        elif history_mode == "full":
            h = r["history"] if r["turn_id"] > 1 else ""
        else:
            raise ValueError(history_mode)
        if h.strip().lower() in NO_HISTORY:
            h = ""
        r = {k: v for k, v in r.items() if k != "gold_ids"}
        r["history"] = h
        tq, th = set(index.analyze(q)), set(index.analyze(h))
        tall = tq | th
        bc = bm.score_all(q)
        bh = bm.score_all(bm25_query(r, "history", (), index.history_sep))
        bp = bm.score_all(" ".join(prevquestions.get(cid, [])[-2:]))
        nc, nh, npq = _norm(bc), _norm(bh), _norm(bp)
        rh, rc = rank(bh), rank(bc)
        candidates = sorted(set(rh[:candidate_k]) | set(rc[:candidate_k]))
        prior = prev.get(cid, {})
        novelty = len(tq - th) / max(1, len(tq)) if h else 1.0
        cue = float(bool(set(raw_tokens_a2(q)) & PRONOUNS))
        hist_rank = np.empty(n_docs, dtype=np.int64)
        hist_rank[rh] = np.arange(1, n_docs + 1)
        idf = {t: float(bm.idf[bm.vocab[t]]) for t in tall if t in bm.vocab}
        den = max(math.fsum(idf.values()), 1e-12)   # fsum: exact, so set order cannot matter
        depth = np.log1p(r["turn_id"])
        x = []
        for j in candidates:
            hist = np.log1p(len((th - tq) & terms[j]))
            pr = prior.get(j, 0.0)
            x.append([bh[j], nh[j], 1 / hist_rank[j], math.fsum(idf.get(t, 0) for t in tall & terms[j]) / den,
                      nc[j], len(tq & terms[j]) / max(1, len(tq)), npq[j], hist, lens[j], cue * nc[j],
                      cue * hist, depth * nc[j], pr, (1 - novelty) * pr, novelty * hist])
        ids = [index.ids[j] for j in candidates]
        gold = qrels.get(r["qid"], {})
        rec = {"row": r, "ids": ids, "x": np.asarray(x, dtype=float),
               "y": np.array([float(d in gold) for d in ids]), "qrels": gold,
               "bm25_current": [index.ids[j] for j in rc[:100]],
               "bm25_history": [index.ids[j] for j in rh[:100]], "novelty": novelty}
        if extended:
            s3 = bm.score_all(bm25_query(r | {"history": h}, "prev_questions", prevquestions.get(cid, []), index.history_sep))
            rec.update(cand_rows=np.asarray(candidates, dtype=np.int32),
                       hist_rows=rh[:history_depth].astype(np.int32), cur_rows=rc[:100].astype(np.int32),
                       prevq_rows=rank(s3, 100).astype(np.int32))
        prev[cid] = {j: 1 / i for i, j in enumerate(rh[:100], 1)}
        prevquestions.setdefault(cid, []).append(q)
        if timings is not None:
            timings.append(time.perf_counter() - t_start)
        if gold or keep_unscored:
            records.append(rec)
    return records
