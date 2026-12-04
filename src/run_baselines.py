"""Run all baselines for RETECO sub-tracks 2a, 1a (and optionally 1b).

Baseline A (classical, interpretable)
  bm25_cur      2a  BM25, current turn only                (official 'Base')
  bm25_hist     2a  BM25, turn + full conversation history (official '+Hist')
  bm25_prevq    2a  BM25, turn + previous USER turns only  (ablation: no assistant answers)
  bm25_raw      1a  BM25, raw query incl. HTML              (official setup)
  bm25_clean    1a  BM25, query with HTML/URLs removed
  bm25_title    1a  BM25, title line only
  bm25_step     1b  BM25, Query + Step                      (official 1b setup)
  ltr_lr        2a/1a  logistic-regression re-ranker over BM25 top-K with
                       engineered features (src/features.py)
Baseline B (pretrained, frozen -- no fine-tuning)
  dense_cur / dense_hist (2a), dense_clean (1a), dense_step (1b)
                bi-encoder zero-shot retrieval (default intfloat/e5-small-v2)
  hybrid        RRF fusion of the best BM25 run and the dense run
  ce_rerank     cross-encoder re-ranking of hybrid top-K (optional, --rerank);
                --ce-name / --ce-query give other variants. `--systems rerank` alone
                re-ranks the hybrid run already on disk

Runs are written per domain as TREC files: <out>/runs/t<track>/<system>/<domain>_<split>.trec

Usage (Colab):
  python -m src.run_baselines --data reteco_data --out outputs --tracks 2 1 \
      --systems bm25 ltr dense hybrid --dense-model intfloat/e5-small-v2
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import pickle
import time

try:
    import resource
except ImportError:  # Windows: no getrusage; peak RAM is then reported as NaN
    resource = None
from collections import defaultdict

import numpy as np

from .data import (domain_dir, list_domains, load_corpus, load_topics, read_run,
                   restrict_gold_to_corpus, write_run, NO_HISTORY)
from .features import T1_FEATURES, T2_FEATURES, build_t1, build_t2
from .metrics import ndcg_at_k, per_topic, mean, _ranked
from .retrieval import BM25Index, DenseEncoder, dense_search, rrf, topk
from .text_utils import strip_html


def hist_tail(topic, n_words: int) -> str:
    """Word-based fallback (used only when no tokenizer is available, e.g. tests):
    current turn first, then the MOST RECENT n_words of history."""
    h = topic.history if topic.history and topic.history != NO_HISTORY else ""
    w = h.split()
    tail = " ".join(w[-n_words:]) if n_words and len(w) > n_words else h
    return topic.query + ("\n\nConversation History:\n" + tail if tail else "")


HIST_SEP = "\n\nConversation History:\n"


def fit_query(topic, tokenizer, budget: int, prefix: str = "", fallback_words: int = 300) -> str:
    """Current turn + as much of the MOST RECENT history as fits in `budget` tokens.

    Bug fixed in v2: the old version built `turn + last 300 words of history` and let the
    model truncate at the END, which cut exactly the most recent history (the part closest
    to the current turn) once history exceeded the model window (from about turn 3 on).
    Here the history is trimmed from the LEFT, in tokens, so the model sees
    [prefix] current turn + newest history, and nothing is cut afterwards.
    """
    h = topic.history if topic.history and topic.history != NO_HISTORY else ""
    if tokenizer is None:
        return hist_tail(topic, fallback_words)
    if not h:
        return topic.query
    n_fixed = len(tokenizer.encode(prefix + topic.query + HIST_SEP, add_special_tokens=False))
    room = budget - n_fixed
    if room <= 8:
        return topic.query
    h_ids = tokenizer.encode(h, add_special_tokens=False)
    if len(h_ids) > room:
        h = tokenizer.decode(h_ids[-room:], skip_special_tokens=True).strip()
    return topic.query + HIST_SEP + h


def fit_user_turns(topic, tokenizer, budget: int) -> str:
    """Current turn + earlier USER questions only (no assistant answers) within `budget` tokens.

    Cross-encoder query variant. With a short budget, `fit_query` keeps only the tail of the
    last answer and loses the opening question from about turn 3 on. Here the first question
    (the conversation topic) is kept first, then the newest ones; output is in turn order.
    """
    prev = list(topic.prev_queries)
    if not prev:
        return topic.query
    head = topic.query + "\n\nEarlier questions:\n"
    if tokenizer is None:
        return head + "\n".join(prev)
    room = budget - len(tokenizer.encode(head, add_special_tokens=False))
    keep = []
    for i in [0] + list(range(len(prev) - 1, 0, -1)):
        cost = len(tokenizer.encode(prev[i], add_special_tokens=False)) + 1
        if cost > room:
            break
        keep.append(i)
        room -= cost
    return head + "\n".join(prev[i] for i in sorted(keep)) if keep else topic.query


def t1_clean(topic, max_words=None):
    c = strip_html(topic.query)
    return " ".join(c.split()[:max_words]) if max_words else c


def t1_title(topic):
    return strip_html(topic.query.split("\n", 1)[0])


class Runner:
    def __init__(self, a):
        self.a = a
        self.runs = defaultdict(lambda: defaultdict(dict))   # (track,system) -> split -> {domain:run}
        self.ltr_data = defaultdict(list)                    # track -> list of dicts
        self.encoder = None
        self.timing = {}

    def out_run(self, track, system, domain, split, run, keep=True):
        p = os.path.join(self.a.out, "runs", f"t{track}", system, f"{domain}_{split}.trec")
        write_run(p, run, tag=system, top_k=self.a.top_k)
        if keep:  # only the current domain's runs are kept (needed for LTR/hybrid)
            self.runs[(track, system)][split][domain] = run

    # ------------------------------------------------------------ resume --
    def expected_outputs(self, track, dom):
        a = self.a
        sysdirs = []
        if "bm25" in a.systems:
            sysdirs += ["bm25_cur", "bm25_hist", "bm25_prevq"] if track == 2 else \
                       ["bm25_raw", "bm25_clean", "bm25_title"] + (["bm25_step"] if a.with_1b else [])
        if "dense" in a.systems:
            sysdirs += ["dense_cur", "dense_hist"] if track == 2 else \
                       ["dense_clean"] + (["dense_step"] if a.with_1b else [])
        if "hybrid" in a.systems:
            sysdirs.append("hybrid")
        if "rerank" in a.systems:
            sysdirs.append(a.ce_name)
        files = [os.path.join(a.out, "runs", f"t{track}", s_, f"{dom}_{sp}.trec")
                 for s_ in sysdirs for sp in a.splits]
        if "ltr" in a.systems:
            files.append(self.ltr_feat_path(track, dom))
        return files

    def ltr_feat_path(self, track, dom):
        return os.path.join(self.a.out, "ltr_feats", f"t{track}_{dom}.pkl")

    @staticmethod
    def peak_rss_gb():
        if resource is None:
            return float("nan")
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024

    # -------------------------------------------------------------- domain --
    def do_domain(self, track, dom):
        a = self.a
        if a.skip_done and all(os.path.exists(f) for f in self.expected_outputs(track, dom)):
            print(f"[t{track}/{dom}] already done, skipped", flush=True)
            return
        ddir = domain_dir(a.data, track, dom)
        # Memory: drop all runs of previous domains (they are already on disk).
        self.runs = defaultdict(lambda: defaultdict(dict))
        gc.collect()
        t0 = time.time()
        ids, texts = load_corpus(ddir)
        idset = set(ids)
        bm = BM25Index(ids, texts, cache_dir=os.path.join(a.out, "cache"),
                       name=f"t{track}_{dom}")
        pos = {d: i for i, d in enumerate(ids)}
        print(f"[t{track}/{dom}] {len(ids):,} docs indexed in {time.time()-t0:.0f}s", flush=True)

        topics = {sp: restrict_gold_to_corpus(load_topics(a.data, track, dom, sp), idset)
                  for sp in a.splits}
        steps = {}
        if track == 1 and a.with_1b:
            steps = {sp: restrict_gold_to_corpus(load_topics(a.data, 1, dom, sp, "step"), idset)
                     for sp in a.splits}

        # ---- query representations per system
        if track == 2:
            reps = {"bm25_cur": lambda t: t.text("current"),
                    "bm25_hist": lambda t: t.text("history"),
                    "bm25_prevq": lambda t: t.text("prev_queries")}
            ltr_first, ltr_text = "bm25_hist", (lambda t: t.text("history"))
        else:
            reps = {"bm25_raw": lambda t: t.query,
                    "bm25_clean": lambda t: t1_clean(t),
                    "bm25_title": lambda t: t1_title(t)}
            ltr_first, ltr_text = "bm25_clean", (lambda t: t1_clean(t))

        if "bm25" in a.systems or "ltr" in a.systems or "hybrid" in a.systems:
            for sp, tps in topics.items():
                for sysname, fn in reps.items():
                    if "bm25" not in a.systems and sysname != ltr_first:
                        continue
                    run = {t.qid: bm.search(fn(t), a.top_k) for t in tps}
                    self.out_run(track, sysname, dom, sp, run)
            if steps:
                for sp, tps in steps.items():
                    self.out_run(1, "bm25_step", dom, sp,
                                 {t.qid: bm.search(t.text("step"), a.top_k) for t in tps})

        # ---- LTR candidate features
        if "ltr" in a.systems:
            for sp, tps in topics.items():
                first = self.runs[(track, ltr_first)][sp][dom]
                for t in tps:
                    ranked = _ranked(first[t.qid])[: a.ltr_k]
                    if not ranked:
                        continue
                    idx = np.array([pos[d] for d in ranked])
                    sc = [first[t.qid][d] for d in ranked]
                    if track == 2:
                        X = build_t2(t, ranked, idx, sc, texts, bm, ltr_text(t))
                    else:
                        X = build_t1(t, ranked, idx, sc, texts, bm, t.query)
                    y = np.array([1 if d in t.gold else 0 for d in ranked])
                    self.ltr_data[track].append({"split": sp, "domain": dom, "qid": t.qid,
                                                 "docs": ranked, "X": X, "y": y,
                                                 "gold": dict(t.gold)})
            # write this domain's candidate features to disk; training reads them back
            os.makedirs(os.path.dirname(self.ltr_feat_path(track, dom)), exist_ok=True)
            mine = [r for r in self.ltr_data[track] if r["domain"] == dom]
            with open(self.ltr_feat_path(track, dom) + ".tmp", "wb") as f:
                pickle.dump(mine, f, protocol=pickle.HIGHEST_PROTOCOL)
            self.ltr_data[track] = [r for r in self.ltr_data[track] if r["domain"] != dom]

        # ---- dense
        if "dense" in a.systems or "hybrid" in a.systems:
            if self.encoder is None:
                self.encoder = DenseEncoder(a.dense_model, a.max_seq_len, a.batch_size)
            t0 = time.time()
            D = self.encoder.encode_docs(texts, os.path.join(a.out, "cache"), f"t{track}_{dom}")
            print(f"[t{track}/{dom}] encoded corpus in {time.time()-t0:.0f}s", flush=True)
            for sp, tps in topics.items():
                if track == 2:
                    budget = a.max_seq_len - 4
                    qreps = {"dense_cur": [t.query for t in tps],
                             "dense_hist": [fit_query(t, self.encoder.tokenizer, budget,
                                                      self.encoder.q_prefix, a.hist_words) for t in tps]}
                else:
                    qreps = {"dense_clean": [t1_clean(t, a.t1_query_words) for t in tps]}
                for sysname, qtexts in qreps.items():
                    Q = self.encoder.encode_queries(qtexts)
                    res = dense_search(Q, D, ids, k=a.top_k)
                    self.out_run(track, sysname, dom, sp, {t.qid: r for t, r in zip(tps, res)})
            if steps:
                for sp, tps in steps.items():
                    Q = self.encoder.encode_queries(
                        [t1_clean(t, a.t1_query_words) + " Step: " + t.step_instruction for t in tps])
                    res = dense_search(Q, D, ids, k=a.top_k)
                    self.out_run(1, "dense_step", dom, sp, {t.qid: r for t, r in zip(tps, res)})

        # ---- hybrid + rerank
        if "hybrid" in a.systems or "rerank" in a.systems:
            b, d = ("bm25_hist", "dense_hist") if track == 2 else ("bm25_clean", "dense_clean")
            for sp, tps in topics.items():
                if "hybrid" in a.systems:
                    rb, rd = self.runs[(track, b)][sp][dom], self.runs[(track, d)][sp][dom]
                    hy = {t.qid: rrf([rb[t.qid], rd[t.qid]], top=a.top_k) for t in tps}
                    self.out_run(track, "hybrid", dom, sp, hy)
                else:  # re-rank only: candidates come from the hybrid run already on disk
                    hy = read_run(os.path.join(a.out, "runs", f"t{track}", "hybrid", f"{dom}_{sp}.trec"))
                if "rerank" in a.systems:
                    from .retrieval import Reranker
                    if not hasattr(self, "reranker"):
                        self.reranker = Reranker(a.rerank_model)
                    rr_run = {}
                    for t in tps:
                        full = _ranked(hy.get(t.qid, {}))
                        cands = full[: a.rerank_k]
                        if track != 2:
                            q = t1_clean(t, a.t1_query_words)
                        elif a.ce_query == "user_turns":
                            q = fit_user_turns(t, self.reranker.tokenizer, a.ce_query_tokens)
                        else:
                            q = fit_query(t, self.reranker.tokenizer, a.ce_query_tokens, "", a.hist_words)
                        sc = self.reranker.rerank(q, cands, [texts[pos[c]] for c in cands])
                        # v2: keep the rest of the hybrid list BELOW the re-ranked head, so the run
                        # has 1000 docs and R@100 / MRR stay comparable with the other systems
                        floor = min(sc.values()) if sc else 0.0
                        for i, d_ in enumerate(full[a.rerank_k:]):
                            sc[d_] = floor - 1.0 - 1e-4 * i
                        rr_run[t.qid] = sc
                    self.out_run(track, a.ce_name, dom, sp, rr_run)
        self.timing[f"t{track}/{dom}"] = time.time() - t0
        if "ltr" in a.systems and os.path.exists(self.ltr_feat_path(track, dom) + ".tmp"):
            os.replace(self.ltr_feat_path(track, dom) + ".tmp", self.ltr_feat_path(track, dom))
        print(f"[t{track}/{dom}] done, peak RAM of this process so far {self.peak_rss_gb():.1f} GB", flush=True)
        del bm, texts, ids, pos
        self.runs = defaultdict(lambda: defaultdict(dict))
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------------------------------------------------------------- LTR --
    def train_ltr(self, track):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupKFold
        a = self.a
        names = T2_FEATURES if track == 2 else T1_FEATURES
        recs = []
        for p_ in sorted(glob.glob(os.path.join(a.out, "ltr_feats", f"t{track}_*.pkl"))):
            with open(p_, "rb") as f:
                recs.extend(pickle.load(f))
        doms_found = sorted({r["domain"] for r in recs})
        expected = list_domains(a.data, track)
        missing = [d for d in expected if d not in doms_found]
        if missing:
            print(f"[ltr t{track}] WARNING: no features for {missing}; run those domains first")
        print(f"[ltr t{track}] training on features from {len(doms_found)} domains")
        tr = [r for r in recs if r["split"] == "train"]
        if not tr or sum(r["y"].sum() for r in tr) == 0:
            print(f"[ltr t{track}] no positives in train candidates; skipped")
            return
        X = np.vstack([r["X"] for r in tr]); y = np.concatenate([r["y"] for r in tr])
        groups = np.concatenate([[i] * len(r["y"]) for i, r in enumerate(tr)])

        def fit(C, Xa, ya):
            sc = StandardScaler().fit(Xa)
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
            m.fit(sc.transform(Xa), ya)
            return sc, m

        def ndcg_of(sc, m, rs):
            out = []
            for r in rs:
                s = m.decision_function(sc.transform(r["X"]))
                ranked = [r["docs"][i] for i in np.argsort(-s, kind="stable")]
                out.append(ndcg_at_k(ranked, r["gold"], 10))
            return mean(out)

        # choose C by grouped CV over training queries (no dev peeking)
        best_c, best = 1.0, -1
        n_split = min(5, len(tr))
        if n_split >= 2:
            for C in a.ltr_c:
                scores = []
                for f_tr, f_te in GroupKFold(n_splits=n_split).split(X, y, groups):
                    if y[f_tr].sum() == 0:
                        continue
                    sc, m = fit(C, X[f_tr], y[f_tr])
                    te_q = sorted(set(groups[f_te]))
                    scores.append(ndcg_of(sc, m, [tr[i] for i in te_q]))
                cv = mean(scores)
                print(f"[ltr t{track}] C={C:<6} cv nDCG@10={cv:.4f}")
                if cv > best:
                    best, best_c = cv, C
        sc, m = fit(best_c, X, y)
        coef = dict(zip(names, map(float, m.coef_[0])))
        info = {"C": best_c, "cv_ndcg10": best, "n_train_pairs": int(len(y)),
                "pos_rate": float(y.mean()), "coef_standardised": coef,
                "candidates_k": a.ltr_k}
        os.makedirs(os.path.join(a.out, "ltr"), exist_ok=True)
        with open(os.path.join(a.out, "ltr", f"ltr_t{track}.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(f"[ltr t{track}] C={best_c} coefficients:",
              json.dumps({k: round(v, 3) for k, v in coef.items()}))
        # ablation: each feature group dropped, on train CV is too slow; report
        # single-feature-removal on dev instead (diagnostic only)
        for sp in a.splits:
            by_dom = defaultdict(dict)
            for r in recs:
                if r["split"] != sp:
                    continue
                s = m.decision_function(sc.transform(r["X"]))
                by_dom[r["domain"]][r["qid"]] = {d: float(v) for d, v in zip(r["docs"], s)}
            for dom, run in by_dom.items():
                self.out_run(track, "ltr_lr", dom, sp, run, keep=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tracks", nargs="+", type=int, default=[2, 1])
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--domains", nargs="*", help="restrict to these domains (smoke tests)")
    ap.add_argument("--systems", nargs="+", default=["bm25", "ltr", "dense", "hybrid"],
                    choices=["bm25", "ltr", "dense", "hybrid", "rerank"])
    ap.add_argument("--with-1b", action="store_true", help="also run sub-track 1b")
    ap.add_argument("--top-k", type=int, default=1000)
    ap.add_argument("--ltr-k", type=int, default=100)
    ap.add_argument("--ltr-c", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0])
    ap.add_argument("--dense-model", default="intfloat/e5-small-v2")
    ap.add_argument("--max-seq-len", type=int, default=512,
                    help="dense encoder window (E5 supports 512); queries and passages")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--hist-words", type=int, default=300,
                    help="most recent history words kept for dense/CE queries")
    ap.add_argument("--t1-query-words", type=int, default=200,
                    help="Track 1 queries truncated to this many words for dense/CE")
    ap.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--rerank-k", type=int, default=50)
    ap.add_argument("--ce-query-tokens", type=int, default=160,
                    help="token budget for the cross-encoder query (turn + newest history); "
                         "the passage gets the rest of the 512-token window")
    ap.add_argument("--ce-query", default="hist_tail", choices=["hist_tail", "user_turns"],
                    help="cross-encoder query: turn + newest history (hist_tail) or "
                         "turn + earlier user questions, first question kept first (user_turns)")
    ap.add_argument("--ce-name", default="ce_rerank",
                    help="system (run directory) name for the cross-encoder run")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip domains whose outputs already exist (resume after a crash)")
    ap.add_argument("--no-ltr-train", action="store_true",
                    help="only compute/save LTR features; train later with --ltr-train-only")
    ap.add_argument("--ltr-train-only", action="store_true",
                    help="train the LR re-ranker from saved features of all domains and write its runs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = Runner(a)
    for track in a.tracks:
        if a.ltr_train_only:
            R.train_ltr(track)
            continue
        doms = list_domains(a.data, track)
        if a.domains:
            doms = [d for d in doms if d in a.domains]
        for dom in doms:
            R.do_domain(track, dom)
        if "ltr" in a.systems and not a.no_ltr_train:
            R.train_ltr(track)
    cfg = os.path.join(a.out, f"run_config_t{'_'.join(map(str, a.tracks))}.json")
    hist = []
    if os.path.exists(cfg):
        try:
            prev = json.load(open(cfg))
            hist = prev if isinstance(prev, list) else [prev]
        except Exception:
            hist = []
    hist.append({**vars(a), "timing_s": R.timing, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(cfg, "w") as f:
        json.dump(hist, f, indent=1)   # v2: one entry per call (v1 overwrote, so only the last call survived)
    print("done. runs in", os.path.join(a.out, "runs"))


if __name__ == "__main__":
    main()
