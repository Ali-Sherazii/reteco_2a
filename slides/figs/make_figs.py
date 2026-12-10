"""Slide figures for the RETECO 2a Assignment 3 talk, read from results/*.json.

    python slides/figs/make_figs.py

Every plotted number comes from a results file; each one is recorded with its source in
slides/numbers.json, which scripts/check_paper.py re-reads against the results. The design
(palette, Fira Sans from slides/fonts/, build steps _1/_2/_3) is the slide deck's own.
"""
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
RES = ROOT / "results"
CM = 1 / 2.54
NUMBERS = {}

for f in sorted((OUT.parent / "fonts").glob("FiraSans-*.ttf")):
    font_manager.fontManager.addfont(str(f))

INK = "#1b2a41"
MUTED = "#5f6b7a"
GRID = "#e3e7ec"
LEX = "#9aa3ad"
LEARN = "#257de0"
PRE = "#f47230"

mpl.rcParams.update({
    "font.family": "Fira Sans",
    "font.size": 8.5,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def load(rel):
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def num(name, value, source, path, scale=1, digits=None, default=None):
    """Record a plotted number with the results file and key path it comes from (default: the value
    used when the last key is absent, as for a category with no failures)."""
    NUMBERS[name] = {"value": value, "source": f"results/{source}",
                     "path": path if isinstance(path, list) else path.split("."), "scale": scale, "digits": digits,
                     "default": default}
    return value


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def hide(*artists):
    # alpha 0 instead of set_visible so every build step keeps the same bounding box
    for a in artists:
        for o in a.findobj():
            if hasattr(o, "set_alpha"):
                o.set_alpha(0)
            if hasattr(o, "get_bbox_patch") and o.get_bbox_patch() is not None:
                o.get_bbox_patch().set_alpha(0)


MAIN = [("S1_bm25_current", "S1 BM25, current question", LEX),
        ("S8_e5_history", "S8 E5 frozen + history", PRE),
        ("S3_bm25_prev_questions", "S3 BM25 + earlier questions", LEX),
        ("S10_ce_minilm", "S10 MiniLM cross-encoder", PRE),
        ("S9_rrf_bm25_e5", "S9 RRF (BM25 + E5)", PRE),
        ("S11_e5ft_history", "S11 E5 fine-tuned + history", PRE),
        ("S2_bm25_history", "S2 BM25 + history", LEX),
        ("S6_pointwise_all", "S6 Pointwise-all (15)", LEARN),
        ("S4_classical_lr", "S4 Classical LR (12)", LEARN),
        ("S5_pairwise_base", "S5 Pairwise base (12)", LEARN),
        ("S7_drift_pr", "S7 Drift-PR (15)", LEARN)]


def main_results(step=3):
    mt = load("dev/main_table.json")
    rows = [(lab, num(f"main.{k}", round(mt[k]["ndcg10"]["mean"], 3), "dev/main_table.json",
                      f"{k}.ndcg10.mean", digits=3), c) for k, lab, c in MAIN]
    s2 = rows[[k for k, _, _ in MAIN].index("S2_bm25_history")][1]
    fig, ax = plt.subplots(figsize=(8.9 * CM, 6.1 * CM))
    shown_from = {LEX: 1, PRE: 2, LEARN: 3}
    hidden_rows = []
    for i, (name, v, c) in enumerate(rows):
        bar = ax.barh(i, v, height=0.62, color=c, edgecolor="white", linewidth=1)
        bold = name.startswith("S7")
        t = ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=8,
                    color=INK, fontweight="bold" if bold else "normal",
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        if step < shown_from[c]:
            hide(bar.patches[0], t)
            hidden_rows.append(i)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    for i, lab in enumerate(ax.get_yticklabels()):
        if lab.get_text().startswith("S7"):
            lab.set_fontweight("bold")
        if i in hidden_rows:
            lab.set_alpha(0)
    ax.axvline(s2, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(s2, -1.05, "BM25 + history", fontsize=7, color=MUTED, ha="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.set_xlim(0, 0.54)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Dev nDCG@10 (domain macro)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [mpl.patches.Patch(color=c, label=l) for c, l in
               [(LEX, "Lexical"), (LEARN, "Learned re-ranker"), (PRE, "Pretrained")]]
    ax.set_ylim(-1.3, len(rows) - 0.5)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3,
              frameon=False, fontsize=7.5, handlelength=1, handleheight=0.8)
    save(fig, f"main_results_{step}")


def primary(step=3):
    p = load("stats/primary.json")["comparisons"]
    thr = load("stats/ablations.json")["threshold_practically_negligible"]
    names = {"P3": "P3  vs pairwise base", "P2": "P2  vs classical LR", "P1": "P1  vs BM25 + history"}
    rows = []
    for pid in ("P3", "P2", "P1"):
        c = p[pid]
        rows.append((names[pid],
                     num(f"{pid}.delta", round(c["delta"], 4), "stats/primary.json", f"comparisons.{pid}.delta", digits=4),
                     num(f"{pid}.lo", round(c["ci95"][0], 4), "stats/primary.json", f"comparisons.{pid}.ci95.0", digits=4),
                     num(f"{pid}.hi", round(c["ci95"][1], 4), "stats/primary.json", f"comparisons.{pid}.ci95.1", digits=4)))
    fig, ax = plt.subplots(figsize=(11.0 * CM, 3.5 * CM))
    ax.axvspan(-thr, thr, color="#eef1f5", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.text(0.0, 2.55, f"negligible zone  |Δ| < {thr:g}  (fixed in advance)", fontsize=7,
            color=MUTED, va="bottom", ha="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="#eef1f5", ec="none"))
    for i, (name, d, lo, hi) in enumerate(rows):
        c = LEARN if lo > 0 else LEX
        a = ax.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="round", zorder=2)
        b = ax.plot(d, i, "o", ms=7.5, color=c, mec="white", mew=1.5, zorder=3)
        t = ax.text(thr + 0.0022, i, f"{d:+.4f}   [{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=7.8, color=INK)
        if 3 - i > step:
            hide(a[0], b[0], t)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, 3.0)
    ax.set_xlim(-0.012, 0.03)
    ax.set_xticks([-thr, 0, thr])
    ax.set_xlabel("Drift-PR minus comparator, dev nDCG@10 (95% CI)")
    ax.spines["bottom"].set_bounds(-0.012, 0.012)
    for i, lab in enumerate(ax.get_yticklabels()):
        if 3 - i > step:
            lab.set_alpha(0)
    save(fig, f"primary_{step}")


ABL = {"A1": "A1 prior, gated prior", "A2": "A2 gated prior, drift match", "A3": "A3 gated prior",
       "A4": "A4 all three new features", "A5": "A5 pointwise loss", "A6": "A6 length feature",
       "A7": "A7 answers in history", "A8": "A8 current-question branch", "A9": "A9 domain/query weights",
       "A10": "A10 E5 fine-tuning"}   # as in the paper's Table 4


def ablations(step=2):
    ab = load("stats/ablations.json")
    thr = ab["threshold_practically_negligible"]
    items = []
    for k, r in ab["results"].items():
        if "delta_a_minus_b" not in r:
            continue
        a = k.split("_")[0]
        items.append((ABL[a],
                      num(f"{a}.delta", round(r["delta_a_minus_b"], 4), "stats/ablations.json",
                          f"results.{k}.delta_a_minus_b", digits=4),
                      num(f"{a}.lo", round(r["ci95"][0], 4), "stats/ablations.json", f"results.{k}.ci95.0", digits=4),
                      num(f"{a}.hi", round(r["ci95"][1], 4), "stats/ablations.json", f"results.{k}.ci95.1", digits=4),
                      r["outcome"] == "supported"))
    small = [x for x in items if abs(x[1]) < 0.05]
    big = [x for x in items if abs(x[1]) >= 0.05]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4 * CM, 4.5 * CM),
        gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.95})
    n = len(small)
    ax1.axvspan(-thr, thr, color="#eef1f5", zorder=0)
    ax1.axvline(0, color=MUTED, lw=0.8)
    for i, (name, d, lo, hi, sup) in enumerate(reversed(small)):
        ax1.plot([lo, hi], [i, i], color=LEX, lw=2, solid_capstyle="round")
        ax1.plot(d, i, "o", ms=6, mfc="white", mec=MUTED, mew=1.4, zorder=3)
    ax1.set_yticks(range(n))
    ax1.set_yticklabels([s[0] for s in reversed(small)])
    ax1.set_xlim(-0.006, 0.012)
    ax1.set_xticks([-0.005, 0, 0.005, thr])
    ax1.set_xticklabels(["−0.005", "0", "0.005", f"{thr:g}"])
    ax1.set_title(f"{len(small)} small effects: none survive Holm", fontsize=8, color=MUTED, loc="left", x=-0.02)
    ax1.set_xlabel("Δ nDCG@10 (95% CI)")
    for i, (name, d, lo, hi, sup) in enumerate(reversed(big)):
        ax2.plot([lo, hi], [i, i], color=LEARN, lw=2.4, solid_capstyle="round")
        ax2.plot(d, i, "o", ms=7.5, color=LEARN, mec="white", mew=1.4, zorder=3)
        ax2.text(d, i + 0.28, f"{d:+.3f}", ha="center", fontsize=8, color=INK, fontweight="bold")
    ax2.set_yticks(range(len(big)))
    ax2.set_yticklabels([b[0] for b in reversed(big)])
    ax2.set_ylim(-0.7, 1.75)
    ax2.set_xlim(0, 0.2)
    ax2.set_xticks([0, 0.1, 0.2])
    ax2.axvline(0, color=MUTED, lw=0.8)
    ax2.set_title(f"{len(big)} large effects", fontsize=8, color=MUTED, loc="left", x=-0.02)
    ax2.set_xlabel("Δ nDCG@10 (wider scale)")
    if step < 2:
        hide(ax2)
    save(fig, f"ablations_{step}")


def robustness():
    rob = load("robustness.json")
    comp, minn = rob["comparisons"], rob["descriptive_below_turns"]
    groups = [("source", {"BRIGHT": "BRIGHT", "StackExchange": "StackExchange"}),
              ("depth", {k: f"Turn {k}" for k in ("1", "2", "3", "4", "5+")}),
              ("novelty", {"[0,0.25)": "Novelty [0, .25)", "[0.25,0.5)": "Novelty [.25, .5)",
                           "[0.5,0.75)": "Novelty [.5, .75)", "[0.75,1]": "Novelty [.75, 1]"}),
              ("metric", {"ndcg10": "nDCG@10", "recall10": "Recall@10", "recall100": "Recall@100", "mrr10": "MRR@10"})]
    rows = []
    for gi, (g, labels) in enumerate(groups):
        if gi:
            rows.append((None, None))
        for k, lab in labels.items():
            vals = [num(f"rob.{p}.{g}.{k}", round(100 * comp[p][g][k]["delta"], 2), "robustness.json",
                        ["comparisons", p, g, k, "delta"], scale=100, digits=2) for p in ("P1", "P2", "P3")]
            star = any(comp[p][g][k]["descriptive_only"] for p in ("P1", "P2", "P3"))
            rows.append((lab + ("*" if star else ""), vals))
    lim = max(abs(v) for _, vals in rows if vals for v in vals)
    cmap = LinearSegmentedColormap.from_list("div", ["#c43c3c", "#f3d6d6", "#eceef1", "#cfe0f6", "#1f6fd1"])
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, ax = plt.subplots(figsize=(7.0 * CM, 6.2 * CM))
    labels, y, ys = [], 0, []
    for name, vals in rows:
        if name is None:
            y += 0.35
            continue
        for j, v in enumerate(vals):
            ax.add_patch(mpl.patches.Rectangle((j + 0.03, y + 0.04), 0.94, 0.92, color=cmap(norm(v)), lw=0))
            ax.text(j + 0.5, y + 0.5, f"{v:+.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if abs(v) >= 0.75 * lim else INK)
        ys.append(y + 0.5)
        labels.append(name)
        y += 1
    ax.set_xlim(0, 3)
    ax.set_ylim(y, 0)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.xaxis.tick_top()
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_xticklabels(["P1\nvs BM25+hist", "P2\nvs classical LR", "P3\nvs pairwise"], fontsize=7.4, color=INK)
    ax.spines["bottom"].set_visible(False)
    num("rob.minn", minn, "robustness.json", "descriptive_below_turns")
    save(fig, "robustness")


DOMS = [("biology", "Biology"), ("earth_science", "Earth science"), ("economics", "Economics"),
        ("psychology", "Psychology"), ("robotics", "Robotics"), ("sustainable_living", "Sustainable living"), None,
        ("drones", "Drones"), ("hardware", "Hardware"), ("law", "Law"), ("medicalsciences", "Medical sciences"),
        ("politics", "Politics")]


def domains(step=2):
    mt = load("dev/main_table.json")
    fig, ax = plt.subplots(figsize=(9.0 * CM, 6.0 * CM))
    y, ys, labels = 0, [], []
    for row in DOMS:
        if row is None:
            ax.axhline(y + 0.1, color=GRID, lw=0.8)
            y += 0.6
            continue
        d, name = row
        s2, s7, s11 = (num(f"dom.{s}.{d}", round(mt[s]["per_domain_ndcg10"][d], 4), "dev/main_table.json",
                           f"{s}.per_domain_ndcg10.{d}", digits=4)
                       for s in ("S2_bm25_history", "S7_drift_pr", "S11_e5ft_history"))
        lo, hi = min(s2, s7, s11), max(s2, s7, s11)
        ax.plot([min(s2, s7), max(s2, s7)], [y, y], color=GRID, lw=2.4, zorder=1, solid_capstyle="round")
        full = ax.plot([lo, hi], [y, y], color=GRID, lw=2.4, zorder=1, solid_capstyle="round")
        ax.plot(s2, y, "o", ms=6.5, color=LEX, mec="white", mew=1, zorder=3)
        ax.plot(s7, y, "D", ms=5, color=LEARN, mec="white", mew=1, zorder=4)
        e5 = ax.plot(s11, y, "s", ms=6, color=PRE, mec="white", mew=1, zorder=3)
        if step < 2:
            hide(full[0], e5[0])
        ys.append(y)
        labels.append(name)
        y += 1
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.4, -0.9)
    ax.set_xlim(0.1, 0.72)
    ax.set_xlabel("Dev nDCG@10")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(0.715, 2.5, "BRIGHT", rotation=270, va="center", ha="right", fontsize=7.5, color=MUTED)
    ax.text(0.715, 8.6, "StackExchange", rotation=270, va="center", ha="right", fontsize=7.5, color=MUTED)
    handles = [
        mpl.lines.Line2D([], [], marker="o", ls="", color=LEX, ms=6, label="BM25 + history (S2)"),
        mpl.lines.Line2D([], [], marker="D", ls="", color=LEARN, ms=5, label="Drift-PR (S7)"),
        mpl.lines.Line2D([], [], marker="s", ls="", color=PRE, ms=6, label="E5 fine-tuned + history (S11)"),
    ]
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3,
                    frameon=False, fontsize=7.2, handletextpad=0.3, columnspacing=1.0)
    if step < 2:
        leg.legend_handles[2].set_alpha(0)
        leg.get_texts()[2].set_alpha(0)
    save(fig, f"domains_{step}")


def errors():
    s = load("errors/summary.json")
    names = [("E1", "E1 Retrieval miss"), ("E2", "E2 Duplicate-text miss"), ("E3", "E3 History drift"),
             ("E4", "E4 Prior over-persistence"), ("E5", "E5 Vocabulary / reasoning gap"), ("E7", "None of E1–E5")]
    cats = []
    for code, lab in names:
        b, se = (num(f"err.{src}.{code}", s["by_source"][src]["primary_counts"].get(code, 0), "errors/summary.json",
                     f"by_source.{src}.primary_counts.{code}", default=0) for src in ("BRIGHT", "StackExchange"))
        cats.append((lab, b, se))
    total = num("err.n", s["overall"]["failures"], "errors/summary.json", "overall.failures")
    fig, ax = plt.subplots(figsize=(8.4 * CM, 4.7 * CM))
    for i, (name, b, se) in enumerate(reversed(cats)):
        ax.barh(i, b, height=0.6, color=LEARN, edgecolor="white", linewidth=1.2)
        ax.barh(i, se, left=b, height=0.6, color=PRE, edgecolor="white", linewidth=1.2)
        ax.text(b + se + 2, i, str(b + se), va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([c[0] for c in reversed(cats)])
    ax.set_xlim(0, 1.1 * max(b + se for _, b, se in cats))
    ax.set_xlabel(f"Failing dev turns, primary category (n = {total})")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [mpl.patches.Patch(color=LEARN, label="BRIGHT"), mpl.patches.Patch(color=PRE, label="StackExchange")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2,
              frameon=False, fontsize=7.5, handlelength=1, handleheight=0.8)
    save(fig, "errors")


def demo_crops():
    """The top of the demo's fallback screenshots (case, question, scores, both rankings) for the
    demo-screens slide; the full pages are demo/fallback/case1.png and case2.png."""
    from PIL import Image
    for src, name in (("case1.png", "demo_success.png"), ("case2.png", "demo_drift.png")):
        im = Image.open(ROOT / "demo" / "fallback" / src)
        im.crop((100, 300, min(1340, im.width), min(1180, im.height))).save(OUT / name, optimize=True)


if __name__ == "__main__":
    for k in (1, 2, 3):
        main_results(k)
        primary(k)
    for k in (1, 2):
        ablations(k)
        domains(k)
    robustness()
    errors()
    demo_crops()
    (OUT.parent / "numbers.json").write_text(json.dumps(NUMBERS, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(NUMBERS)} numbers recorded in slides/numbers.json")
