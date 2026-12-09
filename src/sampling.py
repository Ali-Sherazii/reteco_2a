"""Stratified subsets for the manual error analysis."""
from collections import defaultdict
from typing import Hashable, List, Sequence

import numpy as np


def stratified_subset(keys: Sequence[Hashable], total: int, seed: int) -> List[int]:
    """Indices of `total` items drawn without replacement, proportionally to each stratum's size.

    Each stratum gets floor(total * size / n). The remaining places go first to strata that have
    none yet, then to the largest strata, then by stratum key order. Within a stratum the items
    are drawn with numpy's default_rng(seed), strata visited in sorted key order.
    """
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    n = len(keys)
    alloc = {k: (total * len(v)) // n for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (alloc[k] > 0, -((total * len(groups[k])) % n), -len(groups[k]), str(k)))
    i = 0
    while sum(alloc.values()) < total:
        k = order[i % len(order)]
        if alloc[k] < len(groups[k]):
            alloc[k] += 1
        i += 1
    rng = np.random.default_rng(seed)
    out = []
    for k in sorted(groups, key=str):
        v = groups[k]
        out += [v[j] for j in sorted(rng.choice(len(v), alloc[k], replace=False).tolist())]
    return sorted(out)
