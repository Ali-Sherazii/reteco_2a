"""Paper figures from results files -> figures/*.pdf (vector) and figures/preview/*.png.

    python scripts/make_figures.py

Figures are drawn at the ACL column width (7.7 cm), so they print at 1:1 and no text is below
7 pt. They carry no titles; the LaTeX captions say what they show. Categorical colours follow the
system, never its rank, and come from the validated palette (dataviz reference instance;
validated with validate_palette.js, light mode). Lines also differ by marker, and every heat-map
cell prints its value, so the figures read in greyscale. The same numbers are in the paper's
tables, which are the table view for every figure.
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
W = 7.7 / 2.54                      # ACL column width in inches
INK, INK2, GRID, SHADE = "#191919", "#555555", "#e6e6e6", "#f1f3f6"
SERIES = {"S2_bm25_history": ("BM25 + history (S2)", "#257de0", "o"),
          "S4_classical_lr": ("Classical LR (S4)", "#f47230", "s"),
          "S7_drift_pr": ("Drift-PR (S7)", "#00b894", "D"),
          "S8_e5_history": ("E5 frozen + hist. (S8)", "#f2a600", "^"),
          "S11_e5ft_history": ("E5 fine-tuned + hist. (S11)", "#6a4ce2", "v")}
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f6f6f6", "#257de0"])
BINS = [(0, .25), (.25, .5), (.5, .75), (.75, 1.0001)]
SCALE = 100                         # robustness cells show differences x 100


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.labelcolor": INK2, "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK, "legend.frameon": False,
        "legend.fontsize": 7.5, "lines.linewidth": 1.8, "lines.markersize": 4.5, "pdf.fonttype": 42,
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
    fig, ax = plt.subplots(figsize=(W, 2.3))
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
    ax.set_ylim(0, 0.86)
    ax.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.8, borderaxespad=0.2)
    save(fig, "fig_depth")


def fig_novelty():
    fig, ax = plt.subplots(figsize=(W, 2.2))
    n = None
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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, handlelength=1.4, columnspacing=0.8)
    save(fig, "fig_novelty")


def fig_ablation():
    abj = json.loads((R / "stats" / "ablations.json").read_text(encoding="utf-8"))
    ab, thr = abj["results"], abj["threshold_practically_negligible"]
    # the same names as the "Removed or changed" column of Table 4
    lab = {"A1": "A1 prior, gated prior", "A2": "A2 gated prior, drift m.", "A3": "A3 gated prior",
           "A4": "A4 all three new feat.", "A5": "A5 pointwise loss", "A6": "A6 length feature",
           "A7": "A7 answers in history", "A8": "A8 current-q. branch", "A9": "A9 domain/query wts.",
           "A10": "A10 E5 fine-tuning"}
    items = [(k.split("_")[0], r) for k, r in ab.items() if "delta_a_minus_b" in r]
    small = [(k, r) for k, r in items if abs(r["delta_a_minus_b"]) < 0.05]
    big = [(k, r) for k, r in items if abs(r["delta_a_minus_b"]) >= 0.05]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.35),
                                 gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.85})
    a1.axvspan(-thr, thr, color=SHADE, zorder=0, lw=0)
    for ax, group in ((a1, small), (a2, big)):
        ys = np.arange(len(group))[::-1]
        for y, (k, r) in zip(ys, group):
            sup = r["outcome"] == "supported"
            col = "#257de0" if sup else INK2
            ax.plot(r["ci95"], [y, y], color=col, lw=1.6, solid_capstyle="round")
            ax.plot([r["delta_a_minus_b"]], [y], marker="o", ms=5, color=col,
                    markerfacecolor=col if sup else "white", markeredgewidth=1.3)
        ax.set_yticks(ys, [lab[k] for k, _ in group])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(group) - 0.3)
    for x in (-thr, thr):
        a1.axvline(x, color=INK2, lw=0.8, ls=(0, (2, 2)))
    a2.set_facecolor(SHADE)
    a2.set_xlim(0, 0.21)
    a2.set_xticks([0, 0.1, 0.2])
    a1.set_xlabel(r"$\Delta$ nDCG@10 (95% CI)")
    a2.set_xlabel(r"$\Delta$ nDCG@10")
    a1.text(0, 1.02, "Small effects", transform=a1.transAxes, fontsize=7.5, color=INK2, va="bottom")
    a2.text(0, 1.02, "Wider scale", transform=a2.transAxes, fontsize=7.5, color=INK, va="bottom",
            fontweight="bold")
    save(fig, "fig_ablation")


def fig_robustness():
    robj = json.loads((R / "robustness.json").read_text(encoding="utf-8"))
    rob = robj["comparisons"]
    rows = []
    groups = [("seed", "Seed"), ("source", "Source"), ("depth", "Turn"), ("novelty", "Novelty"), ("metric", "Metric")]
    mnames = {"ndcg10": "nDCG@10", "recall10": "R@10", "recall100": "R@100", "mrr10": "MRR@10",
              "StackExchange": "StackEx."}
    for g, gl in groups:
        for k in rob["P1"][g]:
            rows.append((g, k, f"{gl}: {mnames.get(k, k)}"))
    M = np.array([[rob[p][g][k]["delta"] for p in ("P1", "P2", "P3")] for g, k, _ in rows])
    D = np.array([[rob[p][g][k]["descriptive_only"] for p in ("P1", "P2", "P3")] for g, k, _ in rows])
    lim = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(W, 3.95))
    ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(3):
            txt = f"{SCALE * M[i, j]:+.2f}" + ("*" if D[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(3), ["P1 vs S2", "P2 vs S4", "P3 vs S5"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, (g, _, _) in enumerate(rows[:-1]):
        if rows[i + 1][0] != g:
            ax.axhline(i + 0.5, color="white", lw=2.5)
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
