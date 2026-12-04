import math
import random

import pytest

from src.metrics import (conversation_bootstrap, dedup, ndcg_at_k, pytrec_ndcg10_lists, query_metrics,
                         recall_at_k, rr)


def test_ndcg_hand_cases():
    rels = {"g1": 1, "g2": 1}
    # gold at ranks 1 and 3: DCG = 1 + 1/log2(4); IDCG = 1 + 1/log2(3)
    assert ndcg_at_k(["g1", "x", "g2"], rels) == pytest.approx((1 + 0.5) / (1 + 1 / math.log2(3)), abs=1e-15)
    assert ndcg_at_k(["g2", "g1", "x"], rels) == 1.0
    assert ndcg_at_k(["x"] * 3, rels) == 0.0
    # gold only at rank 11 is outside the cut
    assert ndcg_at_k([f"x{i}" for i in range(10)] + ["g1"], rels) == 0.0
    # one gold of three found at rank 2: IDCG uses all three gold passages
    three = {"a": 1, "b": 1, "c": 1}
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(["x", "a"], three) == pytest.approx((1 / math.log2(3)) / idcg, abs=1e-15)


def test_recall_mrr_and_repeats():
    rels = {"g1": 1, "g2": 1}
    ranked = [f"x{i}" for i in range(10)] + ["g1"]
    assert recall_at_k(ranked, rels, 10) == 0.0
    assert recall_at_k(ranked, rels, 100) == 0.5
    assert rr(ranked, rels, 10) == 0.0          # MRR@10
    assert rr(ranked, rels) == 1 / 11          # uncut, as Assignment 1 reported
    m = query_metrics(["g1", "g1", "x", "g2"], rels)  # the repeat is dropped before scoring
    assert m["recall10"] == 1.0 and m["mrr10"] == 1.0 and m["first_gold_rank"] == 1
    assert m["ndcg10"] == ndcg_at_k(["g1", "x", "g2"], rels)
    assert dedup(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_ap10_and_missing_gold():
    m = query_metrics(["x", "g1", "x2", "g2"], {"g1": 1, "g2": 1, "g3": 1})
    assert m["ap10"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert m["n_gold"] == 3 and m["recall100"] == pytest.approx(2 / 3)


def test_agrees_with_pytrec_eval_on_every_turn():
    rng = random.Random(7)
    docs = [f"d{i}" for i in range(60)]
    qrels, run = {}, {}
    for q in range(300):
        gold = rng.sample(docs, rng.randint(1, 12))
        qrels[f"q{q}"] = {d: 1 for d in gold}
        run[f"q{q}"] = rng.sample(docs, rng.randint(0, 40))
    official = pytrec_ndcg10_lists(run, qrels)
    worst = max(abs(query_metrics(run[q], qrels[q])["ndcg10"] - official[q]) for q in qrels)
    assert worst < 1e-12


def test_bootstrap_identical_systems_and_shift():
    groups = {"d1": {"c1": ["a", "b"], "c2": ["c"]}, "d2": {"c3": ["e", "f"], "c4": ["g"]}}
    x = {q: 0.1 * i for i, q in enumerate("abcefg")}
    same = conversation_bootstrap(x, x, groups, 200, 13)
    assert same["delta"] == 0 and same["ci95"] == [0.0, 0.0] and same["share_le_zero"] == 1.0
    up = conversation_bootstrap({q: v + 0.2 for q, v in x.items()}, x, groups, 200, 13)
    assert up["delta"] == pytest.approx(0.2) and up["ci95"][0] == pytest.approx(0.2) and up["share_le_zero"] == 0.0
    assert conversation_bootstrap(x, x, groups, 50, 13) == conversation_bootstrap(x, x, groups, 50, 13)


def _turns():
    out = []
    for d in ("d1", "d2", "d3"):
        for c in range(8):
            for t in range(3):
                out.append((f"{d}-{c}-{t}", d, f"{d}-{c}"))
    return out


def test_cluster_bootstrap_and_sign_flip():
    from src.metrics import cluster_bootstrap, holm, sign_flip_test
    turns = _turns()
    zero = {q: 0.0 for q, _, _ in turns}
    b = cluster_bootstrap(zero, turns, 500, 13)
    assert b["delta"] == 0 and b["ci95"] == [0.0, 0.0] and b["conversations"] == 24 and b["turns"] == 72
    shift = {q: 0.05 for q, _, _ in turns}
    b = cluster_bootstrap(shift, turns, 500, 13)
    assert b["delta"] == pytest.approx(0.05) and b["ci95"][0] == pytest.approx(0.05) and b["share_le_zero"] == 0
    assert sign_flip_test(zero, turns, 500, 13)["p_two_sided"] == 1.0
    assert sign_flip_test(shift, turns, 2000, 13)["p_two_sided"] < 0.01
    # macro weighting: a domain with fewer turns counts as much as a large one
    uneven = turns + [(f"d1-x-{t}", "d1", "d1-x") for t in range(30)]
    vals = {q: (1.0 if d == "d1" else 0.0) for q, d, _ in uneven}
    assert cluster_bootstrap(vals, uneven, 10, 1)["delta"] == pytest.approx(1 / 3)
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}
