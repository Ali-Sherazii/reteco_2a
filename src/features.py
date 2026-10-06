"""Interpretable query-document features for the classical re-ranker (Baseline A).

Each feature is tied to an EDA finding (see report, Section 5):

  shared
    bm25            BM25 score of the system's query representation
    bm25_norm       bm25 / max bm25 in the candidate list (query-length invariant)
    recip_rank      1 / first-stage rank
    idf_cov         share of the query's IDF mass matched by the document
    term_cov        share of distinct query terms present in the document
    doc_len_log     log(1 + document length)            (EDA F1: gold passages are longer)
  Track 2
    bm25_cur_norm   normalised BM25 of the current turn alone
    bm25_prevq_norm normalised BM25 of the previous user turn(s)  (EDA F2/F4)
    hist_match_log  log(1 + distinct history terms shared with doc)
    ana_x_hist      has_anaphora * bm25_norm      (EDA F3: dependent turns need context)
    ana_x_cur       has_anaphora * bm25_cur_norm
    depth_x_cur     log(turn) * bm25_cur_norm
  Track 1
    doc_has_year    passage mentions any year     (EDA F6/F7)
    year_match      passage shares an exact query year
    year_match2     passage year within 2 of a query year
    year_gap_log    log(1 + min |query year - passage year|), capped at 200
    doc_n_years_log log(1 + number of years in passage)
    doc_tsignal     temporal signal words per 100 tokens in passage
    qyear_x_match   query-has-year * year_match

Query-level constants (turn depth, has_anaphora, query has year) cannot change
the order of documents within a query under a pointwise linear model, so they
only appear as interactions with document-level scores.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from .text_utils import (analyze, content_set, discourse_profile, raw_tokens,
                         strip_html, temporal_profile, year_match, year_set,
                         min_year_gap, TEMPORAL_SIGNALS)

T2_FEATURES = ["bm25", "bm25_norm", "recip_rank", "idf_cov", "term_cov", "doc_len_log",
               "bm25_cur_norm", "bm25_prevq_norm", "hist_match_log",
               "ana_x_hist", "ana_x_cur", "depth_x_cur"]
T1_FEATURES = ["bm25", "bm25_norm", "recip_rank", "idf_cov", "term_cov", "doc_len_log",
               "doc_has_year", "year_match", "year_match2", "year_gap_log",
               "doc_n_years_log", "doc_tsignal", "qyear_x_match"]


def _norm(x: np.ndarray) -> np.ndarray:
    m = float(x.max()) if len(x) else 0.0
    return x / m if m > 0 else np.zeros_like(x)


def idf_coverage(q_terms: List[str], doc_terms: set, idf: Dict[str, float]) -> float:
    tot = sum(idf.get(t, 0.0) for t in set(q_terms))
    if tot <= 0:
        return 0.0
    return sum(idf.get(t, 0.0) for t in set(q_terms) if t in doc_terms) / tot


def build_t2(topic, cand_ids, cand_idx, bm25_scores, texts, bm25_index, hist_text):
    """Feature matrix for one Track 2 topic's candidate list."""
    idf = {w: float(bm25_index.idf[j]) for w in set(analyze(hist_text))
           if (j := bm25_index.vocab.get(w)) is not None}
    q_terms = analyze(topic.query)
    q_set = set(q_terms)
    h_set = content_set(hist_text) - q_set
    s = np.asarray(bm25_scores, dtype=np.float32)
    s_cur = bm25_index.score_docs(topic.query, cand_idx)
    prevq = "\n".join(topic.prev_queries[-2:])
    s_prev = bm25_index.score_docs(prevq, cand_idx) if prevq else np.zeros(len(cand_idx), np.float32)
    ana = discourse_profile(topic.query)["has_anaphora"]
    depth = math.log(max(1, topic.turn_id))
    s_n, c_n, p_n = _norm(s), _norm(s_cur), _norm(s_prev)
    rows = []
    for r, i in enumerate(cand_idx):
        dt = content_set(texts[i])
        dl = len(raw_tokens(texts[i]))
        rows.append([
            s[r], s_n[r], 1.0 / (r + 1), idf_coverage(q_terms + list(h_set), dt, idf),
            (len(q_set & dt) / len(q_set)) if q_set else 0.0, math.log1p(dl),
            c_n[r], p_n[r], math.log1p(len(h_set & dt)),
            ana * s_n[r], ana * c_n[r], depth * c_n[r],
        ])
    return np.asarray(rows, dtype=np.float32)


def build_t1(topic, cand_ids, cand_idx, bm25_scores, texts, bm25_index, query_text):
    clean = strip_html(query_text)
    q_terms = analyze(clean)
    q_set = set(q_terms)
    idf = {w: float(bm25_index.idf[j]) for w in q_set
           if (j := bm25_index.vocab.get(w)) is not None}
    qy = year_set(clean)
    qhas = int(bool(qy))
    s = np.asarray(bm25_scores, dtype=np.float32)
    s_n = _norm(s)
    rows = []
    for r, i in enumerate(cand_idx):
        t = texts[i]
        dt = content_set(t)
        toks = raw_tokens(t)
        dy = year_set(t)
        ym = year_match(qy, dy)
        rows.append([
            s[r], s_n[r], 1.0 / (r + 1), idf_coverage(q_terms, dt, idf),
            (len(q_set & dt) / len(q_set)) if q_set else 0.0, math.log1p(len(toks)),
            float(bool(dy)), float(ym), float(year_match(qy, dy, 2)),
            math.log1p(min_year_gap(qy, dy)), math.log1p(len(dy)),
            100.0 * sum(1 for w in toks if w in TEMPORAL_SIGNALS) / max(1, len(toks)),
            float(qhas * ym),
        ])
    return np.asarray(rows, dtype=np.float32)