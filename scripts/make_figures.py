"""Paper and slide figures from results files -> figures/*.pdf (vector) and figures/preview/*.png.

    python scripts/make_figures.py

Categorical colours follow the system, never its rank, and come from the validated palette
(dataviz reference instance; validated with validate_palette.js, light mode). The same numbers
are in the paper's tables, which is the table view for every figure.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

R, OUT = ROOT / "results", ROOT / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"S2_bm25_history": ("BM25 + history (S2)", "#257de0", "o"),
          "S4_classical_lr": ("Classical LR (S4)", "#f47230", "s"),
          "S7_drift_pr": ("Drift-PR (S7)", "#00b894", "D"),
          "S8_e5_history": ("E5 frozen + hist. (S8)", "#f2a600", "^"),
          "S11_e5ft_history": ("E5 fine-tuned + hist. (S11)", "#6a4ce2", "v")}
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
BINS = [(0, .25), (.25, .5), (.5, .75), (.75, 1.0001)]


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
        "axes.labelcolor": INK2, "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "legend.fontsize": 7, "lines.linewidth": 2.0, "lines.markersize": 4.5, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def per_turn(name):
    s = json.loads((R / "dev" / "systems" / f"{name}.json").read_text(encoding="utf-8"))
    acc, meta = defaultdict(list), {}
    for r in s["per_seed"]:
        for m in r["per_turn"]:
            acc[m["qid"]].append(m["ndcg10"])
            meta[m["qid"]] = m
    return {q: float(np.mean(v)) for q, v in acc.items()}, meta


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    (OUT / "preview").mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / "preview" / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_depth():
    keys = ["1", "2", "3", "4", "5+"]
    fig, ax = plt.subplots(figsize=(3.25, 2.25))
    n = None
    for name, (lab, col, mk) in SERIES.items():
        v, meta = per_turn(name)
        groups = defaultdict(list)
        for q, x in v.items():
            t = meta[q]["turn"]
            groups[str(t) if t < 5 else "5+"].append(x)
        y = [np.mean(groups[k]) for k in keys]
        n = [len(groups[k]) for k in keys]
        ax.plot(range(5), y, color=col, marker=mk, label=lab, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xticks(range(5), [f"{k}\n(n={c})" for k, c in zip(keys, n)])
    ax.set_xlabel("Turn position")
    ax.set_ylabel("Dev nDCG@10")
    ax.set_ylim(0, None)
    ax.set_title("History lifts later turns; E5 needs fine-tuning", loc="left", color=INK)
    ax.legend(loc="lower right", ncol=1, handlelength=1.6)
    save(fig, "fig_depth")


def fig_novelty():
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    labels, n = [], None
    for name in ("S2_bm25_history", "S4_classical_lr", "S7_drift_pr"):
        lab, col, mk = SERIES[name]
        v, meta = per_turn(name)
        ys, ns = [], []
        for lo, hi in BINS:
            qs = [q for q in v if meta[q]["turn"] > 1 and lo <= meta[q]["novelty"] < hi]
            ys.append(np.mean([v[q] for q in qs]))
            ns.append(len(qs))
        n = ns
        ax.plot(range(4), ys, color=col, marker=mk, label=lab, markeredgecolor="white", markeredgewidth=0.6)
    labels = ["[0, .25)", "[.25, .5)", "[.5, .75)", "[.75, 1]"]
    ax.set_xticks(range(4), [f"{l}\n(n={c})" for l, c in zip(labels, n)])
    ax.set_xlabel("Lexical novelty of the question (turns 2+)")
    ax.set_ylabel("Dev nDCG@10")
    ax.set_title("No novelty bin where Drift-PR pulls ahead", loc="left", color=INK)
    ax.legend(loc="upper right", handlelength=1.6)
    save(fig, "fig_novelty")


def fig_ablation():
    ab = json.loads((R / "stats" / "ablations.json").read_text(encoding="utf-8"))["results"]
    thr = json.loads((R / "stats" / "ablations.json").read_text(encoding="utf-8"))["threshold_practically_negligible"]
    lab = {"A1": "A1 no prior", "A2": "A2 no drift", "A3": "A3 prior, no gating", "A4": "A4 pairwise base",
           "A5": "A5 pointwise loss", "A6": "A6 no length", "A7": "A7 no answers", "A8": "A8 hist.-only cand.",
           "A9": "A9 unweighted pairs", "A10": "A10 frozen vs fine-tuned E5"}
    items = [(k.split("_")[0], r) for k, r in ab.items() if "delta_a_minus_b" in r]
    small = [(k, r) for k, r in items if abs(r["delta_a_minus_b"]) < 0.05]
    big = [(k, r) for k, r in items if abs(r["delta_a_minus_b"]) >= 0.05]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.25, 2.55), gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.12})
    for ax, group in ((a1, small), (a2, big)):
        ys = np.arange(len(group))[::-1]
        for y, (k, r) in zip(ys, group):
            sup = r["outcome"] == "supported"
            ax.plot(r["ci95"], [y, y], color="#257de0", lw=1.6, solid_capstyle="round")
            ax.plot([r["delta_a_minus_b"]], [y], marker="o", ms=5, color="#257de0",
                    markerfacecolor="#257de0" if sup else "white", markeredgewidth=1.4)
        ax.set_yticks(ys, [lab[k] for k, _ in group])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="y", visible=False)
    for x in (-thr, thr):
        a1.axvline(x, color=INK2, lw=0.8, ls=(0, (2, 2)))
    a2.yaxis.tick_right()
    a2.set_xlim(0, 0.21)
    a2.set_xticks([0.1, 0.2])
    a1.set_xlabel(r"$\Delta$ nDCG@10 (95% CI)")
    a2.set_xlabel(r"$\Delta$ (wider scale)")
    a1.set_title("Only answers and fine-tuning matter", loc="left", color=INK)
    fig.text(0.01, -0.1, "Filled: supported after Holm correction. Dotted: the +/-0.01 practical threshold.\n"
             "Positive: the removed part helped (A10: fine-tuning helped).", fontsize=6, color=INK2)
    save(fig, "fig_ablation")


def fig_robustness():
    robj = json.loads((R / "robustness.json").read_text(encoding="utf-8"))
    rob, minn = robj["comparisons"], robj["descriptive_below_turns"]
    rows = []
    groups = [("seed", "Seed"), ("source", "Source"), ("depth", "Turn"), ("novelty", "Novelty"), ("metric", "Metric")]
    mnames = {"ndcg10": "nDCG@10", "recall10": "R@10", "recall100": "R@100", "mrr10": "MRR@10"}
    for g, gl in groups:
        for k in rob["P1"][g]:
            rows.append((g, k, f"{gl}: {mnames.get(k, k)}"))
    M = np.array([[rob[p][g][k]["delta"] for p in ("P1", "P2", "P3")] for g, k, _ in rows])
    N = np.array([[rob[p][g][k]["n_turns"] for p in ("P1", "P2", "P3")] for g, k, _ in rows])
    D = np.array([[rob[p][g][k]["descriptive_only"] for p in ("P1", "P2", "P3")] for g, k, _ in rows])
    lim = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(3.25, 4.3))
    ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(3):
            txt = f"{100 * M[i, j]:+.1f}" + ("*" if D[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(3), ["P1 vs S2", "P2 vs S4", "P3 vs S5"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, (g, _, _) in enumerate(rows[:-1]):
        if rows[i + 1][0] != g:
            ax.axhline(i + 0.5, color="white", lw=2)
    ax.set_title("Drift-PR minus comparator, $\\Delta\\times100$", loc="left", color=INK, pad=18)
    ax.text(-0.5, len(rows) - 0.2, f"Blue: Drift-PR better; red: worse; * fewer than {minn} turns (descriptive only).",
            fontsize=6, color=INK2, va="top", ha="left", transform=ax.transData)
    save(fig, "fig_robustness")


def main():
    style()
    fig_depth()
    fig_novelty()
    fig_ablation()
    fig_robustness()
    print(sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
