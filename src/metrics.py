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


def rr(ranked: List[str], rels: Dict[str, int], k: Optional[int] = None) -> float:
    """Reciprocal rank of the first relevant passage; with k, zero if none is in the top k
    (MRR@k). Assignment 1 reported the uncut version."""
    for i, d in enumerate(ranked if k is None else ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def dedup(seq: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def query_metrics(ranked: List[str], rels: Dict[str, int]) -> dict:
    """Every per-turn number reported from Assignment 2 on. `ranked` is best-first; repeated
    IDs are dropped. All metrics use the ranking as given (no re-sorting by score)."""
    ranked = dedup(ranked)
    n_rel = sum(1 for r in rels.values() if r > 0)
    hits10 = [1 if rels.get(d, 0) > 0 else 0 for d in ranked[:10]]
    ap, seen = 0.0, 0
    for i, h in enumerate(hits10):
        if h:
            seen += 1
            ap += seen / (i + 1)
    return {
        "n_gold": n_rel,
        "ndcg10": ndcg_at_k(ranked, rels, 10),
        "recall10": recall_at_k(ranked, rels, 10),
        "recall100": recall_at_k(ranked, rels, 100),
        "mrr10": rr(ranked, rels, 10),
        "ap10": ap / n_rel if n_rel else 0.0,
        "first_gold_rank": next((i + 1 for i, d in enumerate(ranked[:100]) if rels.get(d, 0) > 0), -1),
    }


def pytrec_ndcg10_lists(run: Dict[str, List[str]], qrels: Qrels) -> Dict[str, float]:
    """pytrec_eval nDCG@10 for best-first ID lists, scored with strictly decreasing values so
    that pytrec_eval sees exactly the given order."""
    import pytrec_eval
    scored = {q: {d: float(len(ds) - i) for i, d in enumerate(dedup(ds))} for q, ds in run.items()}
    ev = pytrec_eval.RelevanceEvaluator({q: r for q, r in qrels.items() if r}, {"ndcg_cut.10"})
    res = ev.evaluate({q: scored.get(q, {}) for q in qrels if qrels[q]})
    return {q: v["ndcg_cut_10"] for q, v in res.items()}


def conversation_bootstrap(a: Dict[str, float], b: Dict[str, float], groups, n: int, seed: int) -> dict:
    """Paired cluster bootstrap of the domain-macro difference mean(a) - mean(b).

    groups: {domain: {conversation_id: [qid, ...]}}. Each draw resamples whole conversations
    with replacement within every domain, averages the per-turn differences within the
    domain, then averages over domains. The tail share is descriptive, not a p-value.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    obs = float(np.mean([np.mean([a[q] - b[q] for g in gg.values() for q in g]) for gg in groups.values()]))
    diffs = []
    for _ in range(n):
        dom = []
        for gg in groups.values():
            keys = sorted(gg)
            picked = rng.choice(keys, len(keys), replace=True)
            dom.append(np.mean([a[q] - b[q] for g in picked for q in gg[g]]))
        diffs.append(np.mean(dom))
    lo, hi = np.quantile(diffs, [.025, .975]).tolist()
    return {"delta": obs, "ci95": [lo, hi], "share_le_zero": float(np.mean(np.asarray(diffs) <= 0)),
            "draws": n, "seed": seed, "unit": "conversation, resampled within domain",
            "average": "macro over domains"}


def _conversation_sums(diff: Dict[str, float], turns):
    """turns: iterable of (qid, domain, conversation). Per domain: arrays of conversation sums
    of the per-turn differences and conversation turn counts."""
    import numpy as np
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for q, d, c in turns:
        acc[d][c][0] += diff[q]
        acc[d][c][1] += 1
    return {d: (np.array([v[0] for v in cs.values()]), np.array([v[1] for v in cs.values()], dtype=float))
            for d, cs in sorted(acc.items())}


def cluster_bootstrap(diff: Dict[str, float], turns, n: int = 10000, seed: int = 13) -> dict:
    """Paired conversation-level bootstrap of the domain-macro mean of per-turn differences.
    Conversations are resampled with replacement within each domain; each draw averages the
    turn differences within a domain, then the domains. The tail share is descriptive."""
    import numpy as np
    rng = np.random.default_rng(seed)
    per = _conversation_sums(diff, turns)
    obs = float(np.mean([s.sum() / k.sum() for s, k in per.values()]))
    draws = np.zeros(n)
    for s, k in per.values():
        idx = rng.integers(0, len(s), size=(n, len(s)))
        draws += s[idx].sum(1) / k[idx].sum(1)
    draws /= len(per)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"delta": obs, "ci95": [float(lo), float(hi)], "share_le_zero": float((draws <= 0).mean()),
            "draws": n, "seed": seed, "domains": len(per),
            "conversations": int(sum(len(s) for s, _ in per.values())), "turns": int(sum(k.sum() for _, k in per.values()))}


def sign_flip_test(diff: Dict[str, float], turns, n: int = 10000, seed: int = 13) -> dict:
    """Paired randomisation test: flip the sign of each conversation's turn differences at
    random (stratified by domain, i.e. the domain-macro statistic is recomputed per draw).
    Two-sided p with the +1 correction: (1 + #{|T*| >= |T|}) / (1 + n)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    per = _conversation_sums(diff, turns)
    obs = float(np.mean([s.sum() / k.sum() for s, k in per.values()]))
    stat = np.zeros(n)
    for s, k in per.values():
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n, len(s)))
        stat += (signs @ s) / k.sum()
    stat /= len(per)
    p = (1 + np.sum(np.abs(stat) >= abs(obs) - 1e-15)) / (1 + n)
    return {"delta": obs, "p_two_sided": float(p), "permutations": n, "seed": seed}


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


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
