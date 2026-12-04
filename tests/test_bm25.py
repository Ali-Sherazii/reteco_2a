import math

import numpy as np
import pytest

from src.retrieval import BM25Index
from src.text_utils import analyze, analyze_a2

DOCS = ["drone motor bearing", "drone drone battery", "camera gimbal battery motor motor"]


def manual_bm25(query_terms, k1=0.9, b=0.4, gensim=False):
    toks = [d.split() for d in DOCS]
    n, avgdl = len(toks), sum(map(len, toks)) / len(toks)
    df = {t: sum(t in d for d in toks) for t in set(sum(toks, []))}
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in df}
    qtf = {t: query_terms.count(t) for t in dict.fromkeys(query_terms) if t in df}
    if gensim:
        ql = sum(qtf.values())
        qtf = {t: idf[t] * c / (c + k1 * (1 - b + b * ql / avgdl)) for t, c in qtf.items()}
    out = []
    for d in toks:
        s = 0.0
        for t, w in qtf.items():
            tf = d.count(t)
            s += w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl)) * idf[t]
        out.append(s)
    return np.array(out)


@pytest.mark.parametrize("gensim", [False, True])
def test_bm25_matches_hand_formula(gensim):
    bm = BM25Index([f"d{i}" for i in range(3)], DOCS, analyzer="a2", official_query_weighting=gensim)
    q = "motor battery battery drone"
    got = bm.score_all(q)
    want = manual_bm25(["motor", "battery", "battery", "drone"], gensim=gensim)
    assert np.allclose(got, want, rtol=1e-6)


def test_empty_and_unknown_queries_score_zero():
    bm = BM25Index(["a", "b", "c"], DOCS, analyzer="a2", official_query_weighting=False)
    assert not bm.score_all("").any()
    assert not bm.score_all("zeppelin").any()


def test_analyzers_differ_only_where_documented():
    text = "What's the drone's 3 rotor speed? It isn't fast"
    # a1: larger stop list, all 1-char tokens dropped, and apostrophe tokens kept whole, so the
    # possessive "drone's" stems to "drone'" and never matches "drone" (an A1 quirk)
    assert analyze(text) == ["what'", "drone'", "rotor", "speed", "isn't", "fast"]
    # a2: Lucene stop list, [a-z0-9]+ tokens, single letters dropped, single digits kept
    assert analyze_a2(text) == ["what", "drone", "3", "rotor", "speed", "isn", "fast"]
