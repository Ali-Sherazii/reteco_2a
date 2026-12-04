"""Linear ranking heads (Assignment 2, Eq. 4): fitting, prediction, checkpoints, splits.

Pairwise heads minimise a RankNet-style logistic loss over (positive, negative) candidate
pairs; pointwise heads minimise a class-balanced logistic loss with an unpenalised
intercept. Both weight every domain equally and every query equally within its domain.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from .drift import FEATURES, rank


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def split_rows(rows, cfg):
    """A2 pilot holdout: shuffle the sorted conversation IDs with split_seed and hold out
    ceil(validation_fraction * n) whole conversations."""
    groups = sorted({r["conv_id"] for r in rows})
    rng = np.random.default_rng(cfg["split_seed"])
    rng.shuffle(groups)
    n = min(len(groups) - 1, max(1, math.ceil(len(groups) * cfg["validation_fraction"])))
    validation = set(groups[:n])
    train = [r for r in rows if r["conv_id"] not in validation]
    valid = [r for r in rows if r["conv_id"] in validation]
    if not train or not valid:
        raise ValueError("Need at least two query/conversation groups")
    return train, valid


def fit_ranker(records, cfg, seed, kind="pairwise", keep=None, weighting="balanced"):
    """seed controls the N(0, 0.01^2) initialisation and the random negatives.
    weighting "balanced" gives every domain, and every query within it, equal total weight
    (A2 Eq. 4); "uniform" (ablation A9) weights every training pair or candidate equally,
    with the same sampled pairs."""
    if weighting not in ("balanced", "uniform"):
        raise ValueError(weighting)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    scaler = StandardScaler().fit(np.vstack([r["x"] for r in records]))
    keep = list(range(len(FEATURES))) if keep is None else keep
    X, y, weights = [], [], []
    eligible = [r for r in records if r["y"].any() and not r["y"].all()]
    counts = defaultdict(int)
    for r in eligible:
        counts[r["row"]["domain"]] += 1
    for r in eligible:
        z = scaler.transform(r["x"])[:, keep]
        pos = np.flatnonzero(r["y"])
        neg = np.flatnonzero(1 - r["y"])
        if kind == "pairwise":
            ordered = neg[rank(r["x"][neg, 1])]          # hard negatives by full-history BM25
            hard = ordered[:cfg["hard_negatives"]]
            rest = ordered[cfg["hard_negatives"]:]
            sampled = rng.choice(rest, min(len(rest), cfg["random_negatives"]), replace=False)
            nn = np.concatenate([hard, sampled])
            xx = np.array([z[p] - z[n] for p in pos for n in nn])
            X.extend(xx)
            y.extend(np.ones(len(xx)))
            weights.extend(np.full(len(xx), 1 / (counts[r["row"]["domain"]] * len(xx))))
        else:
            X.extend(z)
            y.extend(r["y"])
            weights.extend([1 / (counts[r["row"]["domain"]] * 2 * (len(pos) if yy else len(neg))) for yy in r["y"]])
    if not X:
        raise ValueError("No training query has both positive and negative candidates")
    X, y, weights = np.array(X), np.array(y), np.array(weights)
    if weighting == "uniform":
        weights = np.ones(len(weights))
    weights /= weights.sum()
    if kind != "pairwise":
        X = np.column_stack([X, np.ones(len(X))])
    penalty = np.ones(X.shape[1])
    if kind != "pairwise":
        penalty[-1] = 0

    def objective(w):
        s = X @ w
        loss = np.sum(weights * (np.logaddexp(0, s) - y * s)) + cfg["l2"] / 2 * np.sum(penalty * w * w)
        grad = X.T @ (weights * (expit(s) - y)) + cfg["l2"] * penalty * w
        return loss, grad

    initial = rng.normal(0, 0.01, X.shape[1])
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   options={"maxiter": cfg["max_iterations"], "ftol": 1e-10})
    return {"kind": kind, "features": FEATURES, "keep": keep, "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "weights": fit.x.tolist(), "seed": seed,
            "l2": cfg["l2"], "weighting": weighting,
            "objective_initial": float(objective(initial)[0]), "objective_final": float(fit.fun),
            "converged": bool(fit.success), "message": str(fit.message), "iterations": int(fit.nit),
            "training_instances": len(X), "eligible_queries": len(eligible),
            "excluded_queries": len(records) - len(eligible),
            "training_seconds": time.perf_counter() - t0}


def predict(model, x):
    z = ((x - np.array(model["mean"])) / np.array(model["scale"]))[:, model["keep"]]
    if model["kind"] != "pairwise":
        z = np.column_stack([z, np.ones(len(z))])
    return z @ np.array(model["weights"])
