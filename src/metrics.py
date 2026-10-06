"""Evaluation: nDCG@k as computed by trec_eval / pytrec_eval, plus helpers.

The official RETECO metric is nDCG@10 from pytrec_eval, averaged over the
topics of a domain, then macro-averaged over domains.

nDCG@k for one topic q with ranked list d_1..d_n and graded relevance rel(d):

    DCG@k  = sum_{i=1}^{min(k,n)} rel(d_i) / log2(i + 1)
    IDCG@k = DCG@k of the ideal ordering of the judged documents
    nDCG@k = DCG@k / IDCG@k

RETECO qrels are binary, so rel in {0,1}. Ranking follows trec_eval: score
descending, ties broken by docno descending. pytrec_eval only scores topics
present in BOTH run and qrels, so a topic missing from a run is silently
skipped -- `evaluate()` instead adds it with score 0 and warns, which is the
honest choice for a leaderboard.
"""
from __future__ import annotations

import math
import warnings
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional

Run = Dict[str, Dict[str, float]]
Qrels = Dict[str, Dict[str, int]]


def _ranked(docs: Dict[str, float]) -> List[str]:
    # trec_eval order: sim desc, then docno desc
    return [d for d, _ in sorted(docs.items(), key=lambda x: (x[1], x[0]), reverse=True)]


def ndcg_at_k(ranked: List[str], rels: Dict[str, int], k: int = 10) -> float:
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: List[str], rels: Dict[str, int], k: int) -> float:
    pos = {d for d, r in rels.items() if r > 0}
    return len(pos & set(ranked[:k])) / len(pos) if pos else 0.0


def rr(ranked: List[str], rels: Dict[str, int]) -> float:
    for i, d in enumerate(ranked):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def per_topic(run: Run, qrels: Qrels, k_list=(10,), recall_k=(10, 100)) -> Dict[str, dict]:
    out = {}
    missing = [q for q in qrels if q not in run]
    if missing:
        warnings.warn(f"{len(missing)} topics have no ranking; scored as 0 "
                      f"(pytrec_eval would skip them)")
    for qid, rels in qrels.items():
        ranked = _ranked(run.get(qid, {}))
        m = {f"ndcg@{k}": ndcg_at_k(ranked, rels, k) for k in k_list}
        for k in recall_k:
            m[f"recall@{k}"] = recall_at_k(ranked, rels, k)
        m["mrr"] = rr(ranked, rels)
        m["n_gold"] = sum(1 for r in rels.values() if r > 0)
        out[qid] = m
    return out


def pytrec_ndcg10(run: Run, qrels: Qrels) -> Optional[Dict[str, float]]:
    """Official implementation, if pytrec_eval is installed."""
    try:
        import pytrec_eval
    except ImportError:
        return None
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    return {q: v["ndcg_cut_10"] for q, v in ev.evaluate(run).items()}


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def macro_by(per_q: Dict[str, dict], key_of: Callable[[str], str],
             metric: str = "ndcg@10") -> Dict[str, float]:
    """Average a metric within groups (e.g. domain, turn depth)."""
    g = defaultdict(list)
    for q, m in per_q.items():
        g[key_of(q)].append(m[metric])
    return {k: mean(v) for k, v in sorted(g.items())}


def macro_over_domains(domain_scores: Dict[str, float]) -> float:
    return mean(domain_scores.values())


def paired_bootstrap(a: Dict[str, float], b: Dict[str, float], n: int = 2000,
                     seed: int = 13) -> dict:
    """Paired bootstrap over topics: P(mean(a) <= mean(b)) and a 95% CI of
    the difference. Inputs are per-topic scores keyed by qid."""
    import random
    qs = sorted(set(a) & set(b))
    rng = random.Random(seed)
    diffs = [a[q] - b[q] for q in qs]
    obs = mean(diffs)
    boots = []
    for _ in range(n):
        s = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boots.append(mean(s))
    boots.sort()
    return {"delta": obs, "ci_low": boots[int(0.025 * n)],
            "ci_high": boots[int(0.975 * n)],
            "p_le_zero": sum(1 for x in boots if x <= 0) / n, "n_topics": len(qs)}


def depth_bucket(turn_id: int) -> str:
    return f"T{turn_id}" if turn_id < 5 else "T5+"

# --------------------------------------------------------------- v2 stats ---
def conv_of(qid: str) -> str:
    """Track 2 topic id '<conversation>_turn_<n>' -> conversation id (others unchanged)."""
    import re
    return re.sub(r"_turn_\d+$", "", str(qid))


def cluster_bootstrap_macro(df, sys_a: str, sys_b: str, n: int = 2000, seed: int = 13) -> dict:
    """Paired bootstrap of the MACRO (over domains) nDCG@10 difference sys_a - sys_b.

    v2 fix. The v1 bootstrap keyed topics by qid alone; BRIGHT domains reuse qids
    ('0_turn_1' exists in several domains), so 224 of 858 dev topics were silently dropped.
    It also resampled single turns (turns of one conversation are correlated, and the split
    is by conversation) and measured a micro average while the official metric is macro.
    Here: rows are keyed by (domain, qid); whole conversations are resampled, stratified by
    domain; the statistic is the mean over domains of the per-domain mean difference.
    df: per-topic frame with columns system, domain, qid, ndcg@10 (one split).
    """
    import numpy as np
    w = (df[df.system.isin([sys_a, sys_b])]
         .pivot_table(index=["domain", "qid"], columns="system", values="ndcg@10")
         .dropna().reset_index())
    if w.empty or sys_a not in w or sys_b not in w:
        return {}
    w["d"] = w[sys_a] - w[sys_b]
    w["conv"] = w.qid.map(conv_of)
    rng = np.random.default_rng(seed)
    per_dom = []
    for dom, g in w.groupby("domain"):
        c = g.groupby("conv")["d"].agg(["sum", "count"])
        per_dom.append((c["sum"].to_numpy(), c["count"].to_numpy()))
    obs = float(np.mean([s.sum() / k.sum() for s, k in per_dom]))
    boots = np.empty(n)
    for b in range(n):
        vals = []
        for s, k in per_dom:
            idx = rng.integers(0, len(s), len(s))
            vals.append(s[idx].sum() / k[idx].sum())
        boots[b] = np.mean(vals)
    return {"delta": obs, "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)),
            "p_le_zero": float((boots <= 0).mean()), "n_topics": int(len(w)),
            "n_conversations": int(w.groupby(["domain", "conv"]).ngroups),
            "unit": "conversation (stratified by domain)", "average": "macro over domains"}


def split_gap_permutation(df, system: str, n: int = 1000, seed: int = 13) -> dict:
    """Train-minus-dev macro nDCG@10 gap and a conversation-level permutation p-value.
    A frozen (never trained) model should show no systematic gap."""
    import numpy as np
    x = df[df.system == system].copy()
    if x.empty or set(x.split) < {"train", "dev"}:
        return {}
    x["conv"] = x.qid.map(conv_of)
    c = x.groupby(["domain", "conv", "split"])["ndcg@10"].agg(["sum", "count"]).reset_index()
    doms = [(g["sum"].to_numpy(), g["count"].to_numpy(), (g.split == "train").to_numpy())
            for _, g in c.groupby("domain")]

    def gap(labels):
        v = []
        for (s, k, _), lab in zip(doms, labels):
            v.append(s[lab].sum() / k[lab].sum() - s[~lab].sum() / k[~lab].sum())
        return float(np.mean(v))
    obs = gap([t for _, _, t in doms])
    rng = np.random.default_rng(seed)
    null = np.array([gap([rng.permutation(t) for _, _, t in doms]) for _ in range(n)])
    return {"gap_train_minus_dev": obs, "perm_p_two_sided": float((np.abs(null) >= abs(obs)).mean())}
