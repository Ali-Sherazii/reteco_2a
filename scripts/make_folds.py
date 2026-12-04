"""Five train-only folds over whole conversations, per domain -> splits/folds.json.

    python scripts/make_folds.py [--data work/reteco_data] [--seed 42]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import list_domains, load_turns  # noqa: E402
from src.folds import check_folds, make_folds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work/reteco_data")
    ap.add_argument("--out", default="splits/folds.json")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data = str(ROOT / a.data)
    convs, turns = {}, {}
    for dom in list_domains(data, 2):
        rows, _ = load_turns(data, dom, "train")
        convs[dom] = sorted({r["conv_id"] for r in rows})
        turns[dom] = {c: sum(1 for r in rows if r["conv_id"] == c) for c in convs[dom]}
    folds = make_folds(convs, a.n_folds, a.seed)
    check_folds(folds, convs)
    dev_convs = {dom: {r["conv_id"] for r in load_turns(data, dom, "dev")[0]} for dom in convs}
    assert not any(set(c for p in folds[d] for c in p) & dev_convs[d] for d in folds), "a dev conversation is in a fold"
    out = {"description": ("Per domain: training conversation IDs sorted, shuffled with "
                           f"numpy.random.default_rng({a.seed}) (fresh per domain), dealt round-robin."),
           "n_folds": a.n_folds, "seed": a.seed, "folds": folds,
           "turns_per_fold": {d: [sum(turns[d][c] for c in p) for p in parts] for d, parts in folds.items()}}
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out["turns_per_fold"]))


if __name__ == "__main__":
    main()
