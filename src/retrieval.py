"""Retrievers: sparse BM25 (scipy), frozen dense bi-encoder, cross-encoder.

BM25 follows the official configuration (k1=0.9, b=0.4, Lucene IDF). The
tokenizer approximates the Lucene English analyzer, so scores land close to,
not exactly on, the official pyserini+gensim numbers. For the exact official
figure run starter_kit/official_baseline.py (see README).
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from .text_utils import ANALYZERS, analyze, batched


def _cache_key(*parts: str) -> str:
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def topk(scores: np.ndarray, k: int):
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


# ------------------------------------------------------------------ BM25 ----
# Named configurations. "a1" is the Assignment 1 baseline (larger stop list, gensim/Lucene
# query weighting, history appended after "Conversation History:"). "a2" is the
# Assignment 2 protocol (Lucene stop list, raw query term frequency, history appended
# after a space). Both run through the same index and scoring code below.
BM25_CONFIGS = {
    "a1": {"analyzer": "a1", "official_query_weighting": True, "history_sep": "\n\nConversation History:\n"},
    "a2": {"analyzer": "a2", "official_query_weighting": False, "history_sep": " "},
}


class BM25Index:
    def __init__(self, doc_ids: Sequence[str], texts: Sequence[str],
                 k1: float = 0.9, b: float = 0.4, cache_dir: Optional[str] = None,
                 name: str = "", official_query_weighting: bool = True, analyzer: str = "a1"):
        """official_query_weighting: the official baseline (gensim
        LuceneBM25Model) also passes the *query* bag-of-words through the BM25
        transform, so each query term is weighted by idf * qtf/(qtf + k1*(1-b+b*|q|/avgdl)).
        True reproduces that; False gives textbook BM25 (raw query tf).
        analyzer: key of text_utils.ANALYZERS ("a1" or "a2")."""
        self.doc_ids = list(doc_ids)
        self.official_qw = official_query_weighting
        self.analyzer_name = analyzer
        self.analyze = ANALYZERS[analyzer]
        self.k1, self.b = k1, b
        tf, vocab = self._load_or_build(texts, cache_dir, name, analyzer)
        self.vocab = vocab
        self.tf = tf  # csr, docs x terms, raw counts
        N = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        self.doc_len = dl
        avgdl = float(dl.mean()) if N else 1.0
        self.avgdl = avgdl
        df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.float32)
        self.df = df
        self.idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        # w(t,d) = tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl)) * idf(t), evaluated in float32 in
        # exactly this order so A2 pilot features are bit-identical. The (k1+1) factor is a
        # constant scale and does not change any ranking.
        tf_coo = tf.tocoo()
        data = tf_coo.data.astype(np.float32)
        denom = data + k1 * (1 - b + b * dl[tf_coo.row] / avgdl)
        w = data * (k1 + 1) / denom * self.idf[tf_coo.col]
        self.W = sp.csc_matrix((w, (tf_coo.row, tf_coo.col)), shape=tf.shape,
                               dtype=np.float32)

    @staticmethod
    def _load_or_build(texts, cache_dir, name, analyzer="a1"):
        analyze_fn = ANALYZERS[analyzer]
        path = None
        if cache_dir and name:
            os.makedirs(cache_dir, exist_ok=True)
            # a1 keeps the Assignment 1 cache name so existing volume caches stay valid
            path = os.path.join(cache_dir, f"bm25tf_{name}" + ("" if analyzer == "a1" else f"_{analyzer}"))
            if os.path.exists(path + ".npz") and os.path.exists(path + ".vocab"):
                tf = sp.load_npz(path + ".npz").tocsr()
                with open(path + ".vocab", encoding="utf-8") as f:
                    vocab = {w.rstrip("\n"): i for i, w in enumerate(f)}
                return tf, vocab
        vocab: Dict[str, int] = {}
        indptr, indices, data = [0], [], []
        for t in texts:
            counts: Dict[int, int] = {}
            for tok in analyze_fn(t):
                j = vocab.setdefault(tok, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            indices.extend(counts.keys())
            data.extend(counts.values())
            indptr.append(len(indices))
        tf = sp.csr_matrix((np.array(data, dtype=np.float32),
                            np.array(indices, dtype=np.int32),
                            np.array(indptr, dtype=np.int64)),
                           shape=(len(texts), max(1, len(vocab))))
        if path:
            sp.save_npz(path + ".npz", tf)
            with open(path + ".vocab", "w", encoding="utf-8") as f:
                for w in sorted(vocab, key=vocab.get):
                    f.write(w + "\n")
        return tf, vocab

    def query_vec(self, text: str):
        vals = {}
        toks = self.analyze(text)
        for tok in toks:
            j = self.vocab.get(tok)
            if j is not None:
                vals[j] = vals.get(j, 0) + 1
        cols = np.fromiter(vals.keys(), dtype=np.int64, count=len(vals))
        qtf = np.fromiter(vals.values(), dtype=np.float32, count=len(vals))
        if self.official_qw and len(cols):
            ql = float(qtf.sum())  # gensim: length of the in-vocabulary query bag
            qtf = self.idf[cols] * qtf / (qtf + self.k1 * (1 - self.b + self.b * ql / self.avgdl))
        return cols, qtf.astype(np.float32)

    def score_all(self, text: str) -> np.ndarray:
        cols, qtf = self.query_vec(text)
        if len(cols) == 0:
            return np.zeros(len(self.doc_ids), dtype=np.float32)
        return np.asarray(self.W[:, cols] @ qtf).ravel()

    def search(self, text: str, k: int = 1000) -> Dict[str, float]:
        s = self.score_all(text)
        idx = topk(s, k)
        return {self.doc_ids[i]: float(s[i]) for i in idx if s[i] > 0}

    def score_docs(self, text: str, doc_idx: np.ndarray) -> np.ndarray:
        cols, qtf = self.query_vec(text)
        if len(cols) == 0:
            return np.zeros(len(doc_idx), dtype=np.float32)
        sub = self.W[:, cols].tocsr()[doc_idx]
        return np.asarray(sub @ qtf).ravel()


# ----------------------------------------------------------------- dense ----
E5_PREFIX = {"query": "query: ", "doc": "passage: "}
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def prefixes_for(model_name: str):
    m = model_name.lower()
    if "e5" in m and "instruct" not in m:
        return E5_PREFIX["query"], E5_PREFIX["doc"]
    if "bge" in m and "m3" not in m:
        return BGE_QUERY_PREFIX, ""
    return "", ""


class DenseEncoder:
    """Frozen sentence-transformers bi-encoder (no fine-tuning).

    model_name='debug-tfidf-svd' gives a CPU-only stand-in used for tests.
    """

    def __init__(self, model_name: str = "intfloat/e5-small-v2",
                 max_seq_len: int = 256, batch_size: int = 128, device: str = None,
                 revision: str = None, prefixes: tuple = None):
        """revision pins a Hub commit; prefixes overrides the (query, passage) prefixes, e.g.
        for a fine-tuned copy saved under a local path."""
        self.name = model_name
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.tokenizer = None
        self.q_prefix, self.d_prefix = prefixes or prefixes_for(model_name)
        if model_name == "debug-tfidf-svd":
            self.model = None
            self._svd = None
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device=device, revision=revision)
            self.model.max_seq_length = max_seq_len
            self.tokenizer = self.model.tokenizer
            # v2: the model stays in fp32 on GPU too (v1 called .half(), so embeddings carried
            # fp16 precision even after the cast to float32 below)

    def fit_debug(self, texts: List[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(analyzer=analyze, min_df=1)
        X = self._vec.fit_transform(texts)
        n = max(2, min(64, X.shape[1] - 1, X.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=n, random_state=0).fit(X)

    def _enc(self, texts: List[str]) -> np.ndarray:
        if self.model is None:
            Z = self._svd.transform(self._vec.transform(texts))
            Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
            return Z.astype(np.float32)
        return self.model.encode(texts, batch_size=self.batch_size,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 5000,
                                 convert_to_numpy=True).astype(np.float32)

    def encode_docs(self, texts: List[str], cache_dir: str = None, name: str = "") -> np.ndarray:
        path = None
        if cache_dir and name:
            os.makedirs(cache_dir, exist_ok=True)
            safe = self.name.replace("/", "__")
            # v2: fp32 embeddings; seq len in the name so caches from other settings are never reused
            path = os.path.join(cache_dir, f"dense_v2_{safe}_L{self.max_seq_len}_{name}.npy")
            if os.path.exists(path):
                return np.load(path, mmap_mode="r")
        if self.model is None:
            self.fit_debug(texts)
        out = self._enc([self.d_prefix + t for t in texts])
        if path:
            np.save(path, out)
        return out

    def encode_queries(self, texts: List[str]) -> np.ndarray:
        return self._enc([self.q_prefix + t for t in texts])


def dense_search(Q: np.ndarray, D: np.ndarray, doc_ids: List[str], k: int = 1000,
                 chunk: int = 100_000, q_batch: int = 256) -> List[Dict[str, float]]:
    """Exact inner-product search with bounded memory.

    Documents are processed in chunks and queries in batches, so the largest
    score matrix is q_batch x chunk (about 100 MB in fp32) instead of
    n_queries x n_docs. On GPU the top-k is taken on the device and only
    k scores per query come back to RAM.
    """
    try:
        import torch
        use_torch = torch.cuda.is_available()
    except Exception:
        use_torch = False
    nq, nd = Q.shape[0], D.shape[0]
    kk_total = min(k, nd)
    best_s = np.full((nq, 0), -np.inf, dtype=np.float32)
    best_i = np.zeros((nq, 0), dtype=np.int64)
    for start in range(0, nd, chunk):
        Dc = np.asarray(D[start:start + chunk])
        kk = min(k, Dc.shape[0])
        if use_torch:
            Dg = torch.from_numpy(np.ascontiguousarray(Dc, dtype=np.float32)).cuda()
        cs, ci = [], []
        for qs in range(0, nq, q_batch):
            Qb = Q[qs:qs + q_batch]
            if use_torch:
                S = torch.from_numpy(np.ascontiguousarray(Qb, dtype=np.float32)).cuda() @ Dg.T
                v, i = torch.topk(S, kk, dim=1)
                cs.append(v.cpu().numpy()); ci.append(i.cpu().numpy().astype(np.int64))
                del S, v, i
            else:
                S = Qb.astype(np.float32) @ Dc.astype(np.float32).T
                part = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
                cs.append(np.take_along_axis(S, part, axis=1)); ci.append(part)
                del S
        if use_torch:
            del Dg
            torch.cuda.empty_cache()
        best_s = np.concatenate([best_s, np.vstack(cs)], axis=1)
        best_i = np.concatenate([best_i, np.vstack(ci) + start], axis=1)
        if best_s.shape[1] > kk_total:
            sel = np.argpartition(-best_s, kk_total - 1, axis=1)[:, :kk_total]
            best_s = np.take_along_axis(best_s, sel, axis=1)
            best_i = np.take_along_axis(best_i, sel, axis=1)
    runs = []
    for r in range(nq):
        o = np.argsort(-best_s[r])
        runs.append({doc_ids[best_i[r, j]]: float(best_s[r, j]) for j in o})
    return runs


# ------------------------------------------------------------ cross-enc -----
class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 max_len: int = 512, batch_size: int = 64, revision: str = None):
        import torch
        from sentence_transformers import CrossEncoder
        # raw logits: the default sigmoid saturates to exactly 1.0 in fp32 for large logits,
        # which would tie the top candidates (order then falls back to doc id)
        try:
            self.model = CrossEncoder(model_name, max_length=max_len, activation_fn=torch.nn.Identity(),
                                      revision=revision)
        except TypeError:  # sentence-transformers < 4
            self.model = CrossEncoder(model_name, max_length=max_len, revision=revision,
                                      default_activation_function=torch.nn.Identity())
        self.batch_size = batch_size
        self.max_len = max_len
        self.tokenizer = self.model.tokenizer

    def rerank(self, query: str, cands: List[str], texts: List[str]) -> Dict[str, float]:
        pairs = [(query, t) for t in texts]
        s = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return {d: float(x) for d, x in zip(cands, s)}


# ------------------------------------------------------------- fusion -------
def rrf(runs: List[Dict[str, float]], k: int = 60, top: int = 1000) -> Dict[str, float]:
    """Reciprocal rank fusion (Cormack et al., 2009)."""
    agg: Dict[str, float] = {}
    for run in runs:
        for r, d in enumerate(sorted(run, key=run.get, reverse=True)):
            agg[d] = agg.get(d, 0.0) + 1.0 / (k + r + 1)
    return dict(sorted(agg.items(), key=lambda x: -x[1])[:top])
