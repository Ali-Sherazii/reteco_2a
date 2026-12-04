"""Five train-only folds over whole conversations, defined per domain."""
from __future__ import annotations

import numpy as np


def make_folds(conversations_by_domain: dict, n_folds: int = 5, seed: int = 42) -> dict:
    """{domain: [conversation ids]} -> {domain: [[ids of fold 0], ..., [ids of fold n-1]]}.

    Within each domain the conversation IDs are sorted, shuffled with a fresh
    numpy.random.default_rng(seed) and dealt round-robin, so a domain's folds do not
    depend on which other domains are present.
    """
    out = {}
    for domain in sorted(conversations_by_domain):
        convs = sorted(set(map(str, conversations_by_domain[domain])))
        np.random.default_rng(seed).shuffle(convs)
        out[domain] = [sorted(convs[i::n_folds]) for i in range(n_folds)]
    check_folds(out, conversations_by_domain)
    return out


def check_folds(folds: dict, conversations_by_domain: dict | None = None) -> None:
    """Every conversation sits in exactly one fold of its own domain."""
    for domain, parts in folds.items():
        members = [c for part in parts for c in part]
        if len(members) != len(set(members)):
            raise ValueError(f"{domain}: a conversation appears in two folds")
        if conversations_by_domain is not None and set(members) != set(map(str, conversations_by_domain[domain])):
            raise ValueError(f"{domain}: folds do not cover exactly the given conversations")


def fold_of(folds: dict) -> dict:
    """{(domain, conversation id): fold index}."""
    return {(d, c): i for d, parts in folds.items() for i, part in enumerate(parts) for c in part}
