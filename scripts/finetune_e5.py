"""S11: fine-tune E5-small-v2 on training conversations with InfoNCE (GPU).

    python scripts/finetune_e5.py --stage select   # train on folds != 0, validate on fold 0 after each epoch
    python scripts/finetune_e5.py --stage final    # retrain on all training turns for the chosen epoch count

An example is one (turn, gold passage) pair. The query is the current question followed by the
newest history within 512 tokens (as for S8). Each example gets one hard negative sampled from
the top non-gold passages of S2 (BM25 + history) and S8 (frozen E5 + history) on that turn; the
other examples' positives and negatives in the batch act as in-batch negatives. Passages that are
gold for the query's turn, or repeat a gold passage's text, are masked out as negatives. Dev is
never read. Results: results/finetune/<stage>.json; the final model is saved to model_out.
"""
import argparse
import hashlib
import json
import math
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
from src.folds import fold_of  # noqa: E402
from src.metrics import query_metrics  # noqa: E402
from src.retrieval import dense_search  # noqa: E402
from src.run_baselines import fit_query  # noqa: E402

Q, P = "query: ", "passage: "


def norm_sig(t):
    return hashlib.sha256(" ".join(t.lower().split()).encode()).hexdigest()


def load_domain_examples(cfg, data, dom, tokenizer, fold_map, feats, frozen):
    ids, texts = load_corpus(str(Path(data) / "track2_recor" / dom))
    pos = {d: i for i, d in enumerate(ids)}
    sig = [norm_sig(t) for t in texts]
    rows, qrels = load_turns(data, dom, "train")
    rows = {r["qid"]: r for r in rows}
    meta = json.loads((feats / f"{dom}_train.json").read_text(encoding="utf-8"))["turns"]
    z = np.load(feats / f"{dom}_train.npz")
    zf = np.load(frozen / f"{dom}_train.npz")
    assert list(zf["qids"]) == [t["qid"] for t in meta]
    turns = []
    for i, t in enumerate(meta):
        gold = [pos[d] for d in qrels.get(t["qid"], {}) if d in pos]
        if not gold:
            continue
        gold_sigs = {sig[g] for g in gold}
        r = rows[t["qid"]]
        q = fit_query(SimpleNamespace(query=r["query"], history=r["history"], prev_queries=[]), tokenizer,
                      cfg["max_seq_len"] - 4, Q, 300)
        pool = []
        for lst, n in ((z["hist_rows"][z["hist_off"][i]:z["hist_off"][i + 1]], cfg["hard_negatives_from"]["S2_bm25_history"]),
                       (zf["dense_hist"][i], cfg["hard_negatives_from"]["S8_e5_history"])):
            picked = [int(j) for j in lst if j >= 0 and sig[j] not in gold_sigs][:n]
            pool += [j for j in picked if j not in pool]
        turns.append({"qid": t["qid"], "domain": dom, "fold": fold_map[(dom, t["conv_id"])], "query": q,
                      "gold": gold, "gold_sigs": gold_sigs, "pool": pool})
    return {"ids": ids, "texts": texts, "sig": sig, "turns": turns, "qrels": qrels}


def batches(examples, size, rng):
    order = rng.permutation(len(examples))
    return [[examples[i] for i in order[s:s + size]] for s in range(0, len(order), size)]


def train(model, examples, corpora, cfg, epochs, on_epoch_end=None):
    """The learning-rate schedule always spans max_epochs, so a final run stopped after the chosen
    epoch count follows the same schedule as the selected checkpoint."""
    import torch
    from sentence_transformers.util import batch_to_device
    from transformers import get_linear_schedule_with_warmup
    rng = np.random.default_rng(cfg["ft_seed"])
    torch.manual_seed(cfg["ft_seed"])
    steps_per_epoch = math.ceil(len(examples) / cfg["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_fraction"] * steps_per_epoch * cfg["max_epochs"]),
                                            steps_per_epoch * cfg["max_epochs"])
    dev = model.device
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses, t0 = [], time.perf_counter()
        for batch in batches(examples, cfg["batch_size"], rng):
            negs = [int(rng.choice(e["turn"]["pool"])) if e["turn"]["pool"] else None for e in batch]
            docs = [(e["domain"], e["gold"]) for e in batch] + [(e["domain"], n) for e, n in zip(batch, negs) if n is not None]
            def embed(texts):
                feats = batch_to_device(model.tokenize(texts), dev)   # tokenize() may return non-tensors too
                return torch.nn.functional.normalize(model(feats)["sentence_embedding"], dim=-1)
            q = embed([e["turn"]["query"] for e in batch])
            d = embed([P + corpora[dm]["texts"][j] for dm, j in docs])
            scores = cfg["scale"] * q @ d.T
            mask = np.zeros(tuple(scores.shape), dtype=bool)
            for i, e in enumerate(batch):
                for c, (dm, j) in enumerate(docs):
                    if c != i and dm == e["domain"] and (j in e["turn"]["gold"] or corpora[dm]["sig"][j] in e["turn"]["gold_sigs"]):
                        mask[i, c] = True
            scores = scores.masked_fill(torch.from_numpy(mask).to(dev), float("-inf"))
            loss = torch.nn.functional.cross_entropy(scores, torch.arange(len(batch), device=dev))
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(float(loss.detach()))
        entry = {"epoch": epoch, "mean_loss": float(np.mean(losses)), "steps": len(losses),
                 "train_seconds": time.perf_counter() - t0}
        if on_epoch_end:
            entry.update(on_epoch_end(model, epoch))
        log.append(entry)
        print(json.dumps(entry), flush=True)
    return log


def validate(model, corpora, turns, cfg):
    """Fold-0 retrieval over every full domain corpus: domain-macro nDCG@10 of the top 100."""
    import torch
    model.eval()
    t0 = time.perf_counter()
    per_dom = {}
    with torch.no_grad():
        for dom, c in corpora.items():
            mine = [t for t in turns if t["domain"] == dom]
            if not mine:
                continue
            D = model.encode([P + x for x in c["texts"]], batch_size=cfg["dense_batch_size"],
                             normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            Qm = model.encode([t["query"] for t in mine], batch_size=cfg["dense_batch_size"],
                              normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            res = dense_search(Qm, D, c["ids"], k=100)
            per_dom[dom] = float(np.mean([query_metrics(list(r), {c["ids"][g]: 1 for g in t["gold"]})["ndcg10"]
                                          for t, r in zip(mine, res)]))
    return {"fold0_macro_ndcg10": float(np.mean(list(per_dom.values()))), "fold0_per_domain": per_dom,
            "validate_seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/finetune.json")
    ap.add_argument("--stage", choices=["select", "final"], required=True)
    ap.add_argument("--data")
    ap.add_argument("--features-dir")
    ap.add_argument("--dense-dir", help="where the frozen run (frozen_tag) lives")
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--epochs", type=int, help="final stage: override the epoch count read from select")
    ap.add_argument("--results-dir", default="results/finetune")
    ap.add_argument("--model-out", help="override model_out (e.g. a path on the Modal volume)")
    a = ap.parse_args()
    import torch
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer
    cfg = load_config(a.config)
    data = str(rooted(a.data or cfg["data_root"]))
    feats = rooted(a.features_dir or cfg["cache_dir"])
    frozen = rooted(a.dense_dir or cfg["dense_out"]) / cfg["frozen_tag"]
    resdir = rooted(a.results_dir)
    resdir.mkdir(parents=True, exist_ok=True)
    folds = json.loads(rooted(cfg["folds"]).read_text(encoding="utf-8"))["folds"]
    fold_map = fold_of(folds)
    rev = HfApi().model_info(cfg["dense_model"]).sha
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def fresh():
        torch.manual_seed(cfg["ft_seed"])
        m = SentenceTransformer(cfg["dense_model"], revision=rev, device=device)
        m.max_seq_length = cfg["max_seq_len"]
        return m

    model = fresh()
    corpora = {dom: load_domain_examples(cfg, data, dom, model.tokenizer, fold_map, feats, frozen)
               for dom in (a.domains or list_domains(data, 2))}
    all_turns = [t for c in corpora.values() for t in c["turns"]]
    k = cfg["inner_validation_fold"]

    def examples(turns):
        return [{"turn": t, "domain": t["domain"], "gold": g} for t in turns for g in t["gold"]]

    t0 = time.perf_counter()
    if a.stage == "select":
        tr = [t for t in all_turns if t["fold"] != k]
        va = [t for t in all_turns if t["fold"] == k]
        log = train(model, examples(tr), corpora, cfg, cfg["max_epochs"],
                    on_epoch_end=lambda m, e: validate(m, corpora, va, cfg))
        d = cfg["epoch_tie_decimals"]
        best = max(log, key=lambda e: (round(e["fold0_macro_ndcg10"], d), -e["epoch"]))["epoch"]
        out = {"stage": "select", "model": cfg["dense_model"], "revision": rev, "train_turns": len(tr),
               "train_examples": len(examples(tr)), "validation_turns": len(va), "epochs": log,
               "chosen_epochs": best, "tie_rule": f"equal at {d} decimals -> fewer epochs"}
    else:
        epochs = a.epochs or json.loads((resdir / "select.json").read_text(encoding="utf-8"))["chosen_epochs"]
        log = train(model, examples(all_turns), corpora, cfg, epochs)
        mdir = rooted(a.model_out or cfg["model_out"])
        model.save(str(mdir))
        out = {"stage": "final", "model": cfg["dense_model"], "revision": rev, "epochs_trained": epochs,
               "train_turns": len(all_turns), "train_examples": len(examples(all_turns)), "epochs": log,
               "saved_to": str(a.model_out or cfg["model_out"])}
    out.update(seconds=time.perf_counter() - t0, hardware=hardware(), peak_rss_gb=peak_rss_gb(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else None,
               config=cfg)
    (resdir / f"{a.stage}.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k2: out[k2] for k2 in ("stage", "seconds", "gpu", "peak_gpu_memory_gb")}, indent=1))


if __name__ == "__main__":
    main()
