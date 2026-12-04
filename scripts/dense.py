"""S8-S10 (frozen E5, RRF, MiniLM cross-encoder), and S11 retrieval with a fine-tuned encoder.

    python scripts/dense.py --config configs/dense.json --tag e5_frozen              # GPU
    python scripts/dense.py --config configs/dense.json --tag e5_ft --model-path DIR --no-ce
    python scripts/dense.py --config configs/dense.json --tag smoke --encoder debug-tfidf-svd --no-ce   # CPU

Per domain and split it writes <dense_out>/<tag>/<domain>_<split>.npz with corpus-row rankings:
dense_cur and dense_hist (top dense_depth), rrf = RRF(BM25-history top 1000, dense_hist), and
ce (cross-encoder over the RRF top ce_k, then the rest of the RRF list), plus a JSON with
timings, GPU, peak memory and the resolved model revisions. Queries follow A1: the current
question, or the current question first and then the newest history that fits the window.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import load_config, rooted  # noqa: E402
from src.cost import hardware, peak_rss_gb  # noqa: E402
from src.data import list_domains, load_corpus, load_turns  # noqa: E402
from src.retrieval import DenseEncoder, dense_search, rrf  # noqa: E402
from src.run_baselines import fit_query  # noqa: E402


def resolve(model):
    if model == "debug-tfidf-svd" or Path(model).exists():
        return None
    from huggingface_hub import HfApi
    return HfApi().model_info(model).sha


def cache_turns(features_dir, dom, split):
    meta = json.loads((features_dir / f"{dom}_{split}.json").read_text(encoding="utf-8"))
    z = np.load(features_dir / f"{dom}_{split}.npz")
    hist = [z["hist_rows"][z["hist_off"][i]:z["hist_off"][i + 1]] for i in range(len(meta["turns"]))]
    return meta["turns"], hist, meta["n_docs"]


def pad(lists, k):
    out = np.full((len(lists), k), -1, dtype=np.int32)
    for i, l in enumerate(lists):
        out[i, :min(k, len(l))] = l[:k]
    return out


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpu": torch.cuda.get_device_name(0),
                    "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}
    except ImportError:
        pass
    return {"gpu": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dense.json")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data")
    ap.add_argument("--features-dir")
    ap.add_argument("--out")
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--encoder", help="override dense_model (e.g. debug-tfidf-svd)")
    ap.add_argument("--model-path", help="fine-tuned encoder directory (S11)")
    ap.add_argument("--no-ce", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = str(rooted(a.data or cfg["data_root"]))
    feats = rooted(a.features_dir or cfg["cache_dir"])
    out = rooted(a.out or cfg["dense_out"]) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    model = a.model_path or a.encoder or cfg["dense_model"]
    revs = {"dense": {"model": model, "revision": resolve(model)}}
    enc = DenseEncoder(model, cfg["max_seq_len"], cfg["dense_batch_size"], revision=revs["dense"]["revision"],
                       prefixes=("query: ", "passage: ") if a.model_path else None)
    ce = None
    if not a.no_ce:
        from src.retrieval import Reranker
        revs["ce"] = {"model": cfg["ce_model"], "revision": resolve(cfg["ce_model"])}
        ce = Reranker(cfg["ce_model"], revision=revs["ce"]["revision"], batch_size=cfg["ce_batch_size"])
    report = {"tag": a.tag, "config": cfg, "models": revs, "hardware": hardware(), "domains": {}}
    for dom in a.domains or list_domains(data, 2):
        t0 = time.perf_counter()
        ids, texts = load_corpus(str(Path(data) / "track2_recor" / dom))
        pos = {d: i for i, d in enumerate(ids)}
        D = enc.encode_docs(texts, str(out / "emb"), dom)
        t_corpus = time.perf_counter() - t0
        rep = {"passages": len(ids), "encode_corpus_seconds": t_corpus, "splits": {}}
        for split in a.splits:
            t1 = time.perf_counter()
            turns, bm25_hist, n_docs = cache_turns(feats, dom, split)
            assert n_docs == len(ids)
            rows = {r["qid"]: r for r in load_turns(data, dom, split)[0]}
            topics = [SimpleNamespace(query=rows[t["qid"]]["query"], history=rows[t["qid"]]["history"],
                                      prev_queries=[]) for t in turns]
            q_cur = [t.query for t in topics]
            q_hist = [fit_query(t, enc.tokenizer, cfg["max_seq_len"] - 4, enc.q_prefix, 300) for t in topics]
            res_cur = dense_search(enc.encode_queries(q_cur), D, ids, k=cfg["dense_depth"])
            res_hist = dense_search(enc.encode_queries(q_hist), D, ids, k=cfg["dense_depth"])
            t_dense = time.perf_counter() - t1
            cur_rows = [[pos[d] for d in r] for r in res_cur]
            hist_rows = [[pos[d] for d in r] for r in res_hist]
            fused = []
            for b, dh in zip(bm25_hist, res_hist):
                bm = {ids[j]: float(len(b) - i) for i, j in enumerate(b)}
                fused.append([pos[d] for d in rrf([bm, dh], k=cfg["rrf_k"], top=cfg["rrf_depth"])])
            srep = {"turns": len(turns), "dense_seconds": t_dense}
            arrays = {"qids": np.array([t["qid"] for t in turns]), "dense_cur": pad(cur_rows, cfg["dense_depth"]),
                      "dense_hist": pad(hist_rows, cfg["dense_depth"]), "rrf": pad(fused, cfg["rrf_depth"])}
            if ce is not None:
                t2 = time.perf_counter()
                ce_rows = []
                for t, f in zip(topics, fused):
                    head = f[:cfg["ce_k"]]
                    q = fit_query(t, ce.tokenizer, cfg["ce_query_tokens"], "", 300)
                    sc = ce.rerank(q, [ids[j] for j in head], [texts[j] for j in head])
                    order = sorted(range(len(head)), key=lambda i: -sc[ids[head[i]]])   # stable on ties
                    ce_rows.append([head[i] for i in order] + f[cfg["ce_k"]:100])
                arrays["ce"] = pad(ce_rows, 100)
                srep["ce_seconds"] = time.perf_counter() - t2
            np.savez_compressed(out / f"{dom}_{split}.npz", **arrays)
            rep["splits"][split] = srep
        rep["seconds"] = time.perf_counter() - t0
        rep.update(gpu_info())
        report["domains"][dom] = rep
        print(f"{dom:20s} {rep['seconds']:7.1f}s  corpus {t_corpus:6.1f}s", flush=True)
    report["peak_rss_gb"] = peak_rss_gb()
    report.update(gpu_info())
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
