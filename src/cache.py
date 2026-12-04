"""Per-domain cache of the label-free Drift-PR inputs (candidates, raw features, BM25 lists).

Built once by scripts/build_candidates.py; fold fitting only re-standardises and re-fits.
Labels are never stored: load_domain() attaches them from the qrels at load time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

META_KEYS = ("qid", "raw_qid", "conv_id", "turn_id", "split", "domain")


def save_domain(path_stem, records, doc_ids, info: dict) -> None:
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)

    def cat(key, dtype):
        arrs = [np.asarray(r[key], dtype=dtype) for r in records]
        off = np.cumsum([0] + [len(a) for a in arrs]).astype(np.int64)
        return (np.concatenate(arrs) if arrs else np.zeros((0,), dtype)), off

    x, x_off = cat("x", np.float64)
    cand, cand_off = cat("cand_rows", np.int32)
    hist, hist_off = cat("hist_rows", np.int32)
    cur, cur_off = cat("cur_rows", np.int32)
    prevq, prevq_off = cat("prevq_rows", np.int32)
    assert np.array_equal(x_off, cand_off)
    np.savez_compressed(path_stem.with_suffix(".npz"), x=x.reshape(-1, records[0]["x"].shape[1]) if records else x,
                        offsets=x_off, cand_rows=cand, hist_rows=hist, hist_off=hist_off, cur_rows=cur,
                        cur_off=cur_off, prevq_rows=prevq, prevq_off=prevq_off,
                        novelty=np.array([r["novelty"] for r in records]))
    meta = {"info": info, "n_docs": len(doc_ids), "turns": [{k: r["row"][k] for k in META_KEYS} for r in records]}
    path_stem.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8", newline="\n")


def load_domain(path_stem, doc_ids, qrels):
    """Records as build_records() returns them (plus row-index lists), labels attached from qrels."""
    path_stem = Path(path_stem)
    meta = json.loads(path_stem.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["n_docs"] != len(doc_ids):
        raise ValueError(f"{path_stem}: cache built for {meta['n_docs']} documents, corpus has {len(doc_ids)}")
    z = np.load(path_stem.with_suffix(".npz"))
    x, off, cand = z["x"], z["offsets"], z["cand_rows"]
    recs = []
    for i, row in enumerate(meta["turns"]):
        rows = cand[off[i]:off[i + 1]]
        ids = [doc_ids[j] for j in rows]
        gold = qrels.get(row["qid"], {})
        recs.append({"row": dict(row), "x": x[off[i]:off[i + 1]], "ids": ids, "cand_rows": rows,
                     "y": np.array([float(d in gold) for d in ids]), "qrels": gold,
                     "hist_rows": z["hist_rows"][z["hist_off"][i]:z["hist_off"][i + 1]],
                     "cur_rows": z["cur_rows"][z["cur_off"][i]:z["cur_off"][i + 1]],
                     "prevq_rows": z["prevq_rows"][z["prevq_off"][i]:z["prevq_off"][i + 1]],
                     "novelty": float(z["novelty"][i])})
    return recs, meta["info"]
