"""Checkpoint 2 one-page summary, built only from results files -> results/checkpoint2_summary.md.

    python scripts/checkpoint2_summary.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def load(p):
    p = R / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


ORDER = ["S1_bm25_current", "S2_bm25_history", "S3_bm25_prev_questions", "S4_classical_lr", "S4b_classical_lr_hist100",
         "S5_pairwise_base", "S6_pointwise_all", "S7_drift_pr", "S8_e5_current", "S8_e5_history", "S9_rrf_bm25_e5",
         "S10_ce_minilm", "S11_e5ft_current", "S11_e5ft_history"]


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def main():
    main_t, prim, abl = load("dev/main_table.json"), load("stats/primary.json"), load("stats/ablations.json")
    err, win, gap, fv = load("errors/summary.json"), load("errors/win_loss.json"), load("stats/split_gap.json"), load("stats/fold_variation.json")
    L = ["# Checkpoint 2 summary (generated from results files)", "", "## Main dev results (domain-macro)", "",
         "| System | nDCG@10 | SD (seeds) | R@10 | R@100 | MRR@10 | Cand. recall |", "|---|---|---|---|---|---|---|"]
    for n in ORDER + sorted(k for k in main_t if k not in ORDER and not k.startswith("A")):
        if n in main_t:
            e = main_t[n]
            L.append(f"| {n} | {f(e['ndcg10']['mean'])} | {f(e['ndcg10']['sd'], 4)} | {f(e['recall10']['mean'])} | "
                     f"{f(e['recall100']['mean'])} | {f(e['mrr10']['mean'])} | {f(e['candidate_recall']['mean'])} |")
    if prim:
        L += ["", f"## Primary comparisons (bootstrap, {prim['draws']} draws, seed {prim['seed']}; negligible if |delta| < {prim['threshold_practically_negligible']})", "",
              "| | Comparison | Delta | 95% CI | Share <= 0 | Negligible | Turns better/tied/worse |", "|---|---|---|---|---|---|---|"]
        for pid, c in prim["comparisons"].items():
            L.append(f"| {pid} | {c['a']} - {c['b']} | {c['delta']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | "
                     f"{c['share_le_zero']:.3f} | {c['practically_negligible']} | {'/'.join(map(str, c['turns_better_tied_worse']))} |")
    if fv:
        L += ["", "Fold check (train, out-of-fold, seed 42), S7 minus: " + "; ".join(
            f"{b} {d['mean']:+.4f} (positive in {d['folds_positive']}/5 folds)" for b, d in fv["differences_vs_S7"].items())]
    if abl:
        L += ["", "## Ablations (sign-flip test, Holm-corrected)", "", "| Ablation | Delta (ref - ablation) | 95% CI | p (Holm) | Cand. recall ref / abl | Outcome |", "|---|---|---|---|---|---|"]
        for aid, r in abl["results"].items():
            if "outcome" in r:
                L.append(f"| {aid} | {r['delta_a_minus_b']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['p_holm']:.4f} | "
                         f"{f(r['candidate_recall_a'])} / {f(r['candidate_recall_b'])} | {r['outcome']} |")
            else:
                L.append(f"| {aid} | {r['status']} | | | | |")
    if err:
        o = err["overall"]
        L += ["", f"## Error analysis (Drift-PR seed 42; failure = nDCG@10 < {err['failure_threshold_ndcg10']})", "",
              f"Failures: {o['failures']} of {err['turns']} turns ({err['failure_rate']:.1%}); retrieval misses {o['retrieval_miss']}, ranking misses {o['ranking_miss']}.",
              "Automatic flags (can overlap): " + ", ".join(f"{k} {v} ({o['flag_share'][k]:.0%})" for k, v in o["flag_counts"].items()) + ".",
              "Primary category: " + ", ".join(f"{k} {v}" for k, v in sorted(o["primary_counts"].items())) + "."]
    if win:
        w = win["overall"]
        L += [f"Drift-PR vs classical LR per turn: better {w['better']}, tied {w['tied']}, worse {w['worse']}."]
    if gap:
        L += ["", "## Train-vs-dev gap of frozen systems (permutation test)", ""] + [
            f"- {n}: gap {g['gap_train_minus_dev']:+.4f}, p = {g['perm_p_two_sided']:.3f}, positive in {g['domains_positive']}/11 domains"
            for n, g in gap["systems"].items()]
    (R / "checkpoint2_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
