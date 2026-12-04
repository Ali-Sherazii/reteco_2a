import copy

import numpy as np
import pytest

from src.data import list_domains, load_documents, load_turns
from src.drift import FEATURES, DomainIndex, build_records, feature_indices
from src.ranking import fit_ranker, predict

PRIOR, GATED = FEATURES.index("prior"), FEATURES.index("gated_prior")


def domain_rows(mini_release, domain):
    docs, _ = load_documents(mini_release / "track2_recor" / domain / "documents.jsonl")
    rows, qrels = load_turns(str(mini_release), domain, "train")
    return docs, rows, qrels


@pytest.fixture(scope="module")
def drones(mini_release):
    docs, rows, qrels = domain_rows(mini_release, "drones")
    return docs, rows, qrels, DomainIndex(docs, bm25="a2")


def test_first_turn_novelty_one_prior_zero(mini_release):
    for dom in list_domains(str(mini_release), 2):
        docs, rows, qrels = domain_rows(mini_release, dom)
        recs = build_records(rows, qrels, DomainIndex(docs), keep_unscored=True)
        firsts = [r for r in recs if r["row"]["turn_id"] == 1]
        assert firsts
        for r in firsts:
            assert r["novelty"] == 1.0 and r["row"]["history"] == ""
            assert not r["x"][:, PRIOR].any() and not r["x"][:, GATED].any()
        assert any(r["x"][:, PRIOR].any() for r in recs if r["row"]["turn_id"] > 1)


def test_prior_resets_at_conversation_boundaries(drones):
    docs, rows, qrels, index = drones
    twin = []
    for r in rows:   # a second conversation with identical text, processed right after the first
        c = copy.deepcopy(r)
        c["conv_id"] = r["conv_id"] + "_twin"
        c["qid"] = c["qid"].replace(r["conv_id"], c["conv_id"])
        twin.append(c)
        qrels[c["qid"]] = qrels.get(r["qid"], {})
    recs = build_records(rows + twin, qrels, index, keep_unscored=True)
    by_turn = {}
    for r in recs:
        by_turn.setdefault(r["row"]["turn_id"], []).append(r)
    for t, pair in by_turn.items():
        a, b = pair
        assert a["ids"] == b["ids"] and np.array_equal(a["x"], b["x"]), f"state leaked into turn {t}"


def test_prior_is_previous_turn_history_rank(drones):
    docs, rows, qrels, index = drones
    recs = build_records(rows, qrels, index, keep_unscored=True)
    for prev, cur in zip(recs, recs[1:]):
        if cur["row"]["conv_id"] != prev["row"]["conv_id"]:
            continue
        pos = {d: i for i, d in enumerate(prev["bm25_history"], 1)}
        for d, xrow in zip(cur["ids"], cur["x"]):
            assert xrow[PRIOR] == pytest.approx(1 / pos[d] if d in pos else 0.0)
            assert xrow[GATED] == pytest.approx((1 - cur["novelty"]) * xrow[PRIOR])


def test_labels_never_shape_candidates_or_features(drones):
    docs, rows, qrels, index = drones
    real = build_records(rows, qrels, index, keep_unscored=True)
    none = build_records(rows, {}, index, keep_unscored=True)
    rng = np.random.default_rng(0)
    ids = list(docs)
    fake = {q: {ids[i]: 1 for i in rng.choice(len(ids), 3, replace=False)} for q in qrels}
    shuffled = build_records(rows, fake, index, keep_unscored=True)
    for a, b, c in zip(real, none, shuffled):
        assert a["ids"] == b["ids"] == c["ids"]
        assert np.array_equal(a["x"], b["x"]) and np.array_equal(a["x"], c["x"])
    assert any(r["y"].any() for r in real) and not any(r["y"].any() for r in none)


def test_candidates_are_union_of_both_top_lists(drones):
    docs, rows, qrels, index = drones
    for r in build_records(rows, qrels, index, candidate_k=20):
        cand = set(r["ids"])
        assert set(r["bm25_history"][:20]) <= cand and set(r["bm25_current"][:20]) <= cand
        assert len(cand) == len(r["ids"]) <= 40


def test_feature_specs():
    assert feature_indices("base") == list(range(12))
    assert feature_indices("all") == list(range(15))
    assert feature_indices(["base", "drift_match"]) == list(range(12)) + [14]
    assert feature_indices({"drop": ["doc_len_log"]}) == [i for i in range(15) if i != 8]
    with pytest.raises(ValueError):
        feature_indices({"drop": ["nope"]})


def test_fit_and_predict_smoke(drones):
    docs, rows, qrels, index = drones
    recs = build_records(rows, qrels, index)
    cfg = {"hard_negatives": 5, "random_negatives": 5, "l2": 0.01, "max_iterations": 50}
    for kind in ("pairwise", "pointwise"):
        m = fit_ranker(recs, cfg, 42, kind)
        assert m["converged"] and len(m["weights"]) == 15 + (kind == "pointwise")
        assert all(np.isfinite(predict(m, r["x"])).all() for r in recs)


def test_cache_round_trip(drones, tmp_path):
    from src.cache import load_domain, save_domain
    docs, rows, qrels, index = drones
    recs = build_records(rows, qrels, index, extended=True, history_depth=50)
    save_domain(tmp_path / "drones_train", recs, index.ids, {"x": 1})
    back, info = load_domain(tmp_path / "drones_train", index.ids, qrels)
    assert info == {"x": 1} and len(back) == len(recs)
    for a, b in zip(recs, back):
        assert a["ids"] == b["ids"] and np.array_equal(a["x"], b["x"]) and np.array_equal(a["y"], b["y"])
        for k in ("hist_rows", "cur_rows", "prevq_rows", "cand_rows"):
            assert np.array_equal(a[k], b[k])
        assert len(b["hist_rows"]) == 50 and a["novelty"] == b["novelty"]


def test_history_without_answers(drones):
    from src.drift import bm25_query
    docs, rows, qrels, index = drones
    full = build_records(rows, qrels, index, keep_unscored=True)
    qonly = build_records(rows, qrels, index, keep_unscored=True, history_mode="questions_only")
    by_conv = {}
    for r in sorted(rows, key=lambda r: (r["conv_id"], r["turn_id"])):
        by_conv.setdefault(r["conv_id"], []).append(r["query"])
    for f, q in zip(full, qonly):
        earlier = by_conv[q["row"]["conv_id"]][:q["row"]["turn_id"] - 1]
        assert q["row"]["history"] == "\n".join(earlier)
        if f["row"]["turn_id"] == 1:
            assert np.array_equal(f["x"], q["x"])
    assert any(f["ids"] != q["ids"] for f, q in zip(full, qonly))
    first = dict(rows[0], turn_id=1, history="No previous conversation.")
    assert bm25_query(first, "history", [], "\n\nConversation History:\n") == first["query"]
