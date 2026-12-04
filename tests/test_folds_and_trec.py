import pytest

from src.data import write_ranked_run
from src.folds import check_folds, fold_of, make_folds
from src.metrics import pytrec_ndcg10_lists
from src.ranking import split_rows


def test_folds_disjoint_complete_balanced_deterministic():
    convs = {"law": [f"c{i}" for i in range(23)], "drones": [str(i) for i in range(11)], "tiny": ["x", "y"]}
    folds = make_folds(convs, 5, 42)
    for dom, parts in folds.items():
        members = [c for p in parts for c in p]
        assert sorted(members) == sorted(convs[dom]) and len(members) == len(set(members))
        sizes = [len(p) for p in parts]
        assert max(sizes) - min(sizes) <= 1
    assert folds == make_folds(convs, 5, 42)
    assert make_folds({"law": convs["law"]}, 5, 42)["law"] == folds["law"]   # independent of other domains
    assert len(fold_of(folds)) == sum(len(v) for v in convs.values())


def test_check_folds_rejects_overlap_and_gaps():
    with pytest.raises(ValueError):
        check_folds({"d": [["a", "b"], ["b"]]})
    with pytest.raises(ValueError):
        check_folds({"d": [["a"], ["b"]]}, {"d": ["a", "b", "c"]})


def test_pilot_split_keeps_conversations_whole():
    rows = [{"conv_id": f"c{i // 3}", "qid": f"q{i}"} for i in range(30)]
    train, valid = split_rows(rows, {"split_seed": 42, "validation_fraction": 0.2})
    assert not {r["conv_id"] for r in train} & {r["conv_id"] for r in valid}
    assert len(train) + len(valid) == len(rows) and len({r["conv_id"] for r in valid}) == 2


def test_trec_writer_strictly_decreasing_unique_capped(tmp_path):
    ranked = [f"d{i}" for i in range(130)]
    ranked.insert(5, "d2")  # a repeat
    p = tmp_path / "run.trec"
    write_ranked_run(p, {"conv_turn_1": ranked, "conv_turn_2": ["a", "b"]}, tag="t", k=100)
    raw = p.read_bytes()
    assert b"\r" not in raw
    lines = [ln.split() for ln in raw.decode().splitlines()]
    q1 = [ln for ln in lines if ln[0] == "conv_turn_1"]
    ids = [ln[2] for ln in q1]
    scores = [float(ln[4]) for ln in q1]
    assert len(ids) == 100 == len(set(ids)) and ids[:6] == ["d0", "d1", "d2", "d3", "d4", "d5"]
    assert [int(ln[3]) for ln in q1] == list(range(1, 101))
    assert all(a > b for a, b in zip(scores, scores[1:]))
    # pytrec_eval sees exactly our order
    qrels = {"conv_turn_1": {"d0": 1, "d99": 1}}
    got = pytrec_ndcg10_lists({"conv_turn_1": ids}, qrels)["conv_turn_1"]
    assert got == pytest.approx(1 / (1 + 1 / 1.584962500721156))
