"""Generate every LaTeX table and in-text number from results files.

    python scripts/make_tables.py

Writes tables/*.tex and paper/macros.tex (copied to slides/ too). In the text a number is
written \\R{key}; an unknown key prints ??key in bold and raises a LaTeX warning, so a missing
result can never be silently replaced by a typed number.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

R = ROOT / "results"
T = ROOT / "tables"
MAC = {}


def J(p):
    return json.loads((R / p).read_text(encoding="utf-8"))


def C(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def put(key, value):
    if key in MAC and MAC[key] != value:
        raise ValueError(f"macro {key} defined twice with different values")
    MAC[key] = value


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def sg(x, d=3):
    return f"{x:+.{d}f}"


def ci(c, d=3):
    return f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def num(n):
    return f"{n:,}".replace(",", "{,}")


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def bold_best(values, fmt):
    """Format values with fmt and bold every one equal to the best at that displayed precision."""
    shown = [fmt(v) for v in values]
    best = max(float(s) for s in shown)
    return [f"\\textbf{{{s}}}" if float(s) == best else s for s in shown]


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tex(s):
    s = re.sub(r"-{3,}", " ", s)
    s = s.replace("\\", " ").replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#")
    s = s.replace("_", "\\_").replace("{", "(").replace("}", ")").replace("~", "-").replace("^", "")
    return re.sub(r"[^\x20-\x7e]", lambda m: {"’": "'", "‘": "'", "“": "``", "”": "''",
                                             "—": "--", "–": "--", "°": "$^\\circ$"}.get(m.group(), ""), s)


def write(name, lines, scale=None):
    """Every tabular is shrunk (never enlarged) to fit its column or, for table*, the page."""
    T.mkdir(exist_ok=True)
    text = "\n".join(lines)
    width = scale or ("\\textwidth" if "table*" in text else "\\columnwidth")
    text = text.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=" + width + "}\n\\begin{tabular}", 1)
    text = text.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    (T / f"{name}.tex").write_text(text + "\n", encoding="utf-8", newline="\n")


SYS = {"S1_bm25_current": "S1 BM25, current question", "S2_bm25_history": "S2 BM25 + history",
       "S3_bm25_prev_questions": "S3 BM25 + earlier questions", "S4_classical_lr": "S4 Classical LR (12)",
       "S4b_classical_lr_hist100": "S4b Classical LR (12), hist.\\ top 100",
       "S5_pairwise_base": "S5 Pairwise base (12)", "S6_pointwise_all": "S6 Pointwise-all (15)",
       "S7_drift_pr": "S7 \\sys{} (15)", "S8_e5_current": "S8c E5 frozen, current", "S8_e5_history": "S8h E5 frozen + history",
       "S9_rrf_bm25_e5": "S9 RRF (S2, S8h)", "S10_ce_minilm": "S10 MiniLM cross-encoder, S9 top 50",
       "S11_e5ft_current": "S11c E5 fine-tuned, current", "S11_e5ft_history": "S11h E5 fine-tuned + history"}
SHORT = {"S1_bm25_current": "S1", "S2_bm25_history": "S2", "S3_bm25_prev_questions": "S3", "S4_classical_lr": "S4",
         "S4b_classical_lr_hist100": "S4b", "S5_pairwise_base": "S5", "S6_pointwise_all": "S6", "S7_drift_pr": "S7",
         "S8_e5_current": "S8c", "S8_e5_history": "S8h", "S9_rrf_bm25_e5": "S9", "S10_ce_minilm": "S10",
         "S11_e5ft_current": "S11c", "S11_e5ft_history": "S11h"}
LEARNED = {"S4_classical_lr", "S4b_classical_lr_hist100", "S5_pairwise_base", "S6_pointwise_all", "S7_drift_pr"}
DOM = {"biology": "Biology", "earth_science": "Earth science", "economics": "Economics", "psychology": "Psychology",
       "robotics": "Robotics", "sustainable_living": "Sustainable living", "drones": "Drones", "hardware": "Hardware",
       "law": "Law", "medicalsciences": "Medical sciences", "politics": "Politics"}
DOM_ORDER = list(DOM)
from src.experiment import BRIGHT as BRIGHT_DOMS  # noqa: E402
SE_DOMS = set(DOM_ORDER) - BRIGHT_DOMS


def config_macros():
    cfg, dense, ft = C("configs/main.json"), C("configs/dense.json"), C("configs/finetune.json")
    put("cfg.candk", str(cfg["candidate_k"]))
    put("cfg.candmax", str(2 * cfg["candidate_k"]))
    put("cfg.hard", str(cfg["hard_negatives"]))
    put("cfg.rand", str(cfg["random_negatives"]))
    put("cfg.maxiter", str(cfg["max_iterations"]))
    put("cfg.lambdas", ", ".join(str(x) for x in cfg["lambda_grid"]))
    put("cfg.seeds", ", ".join(str(x) for x in cfg["seeds"]))
    put("cfg.nseeds", str(len(cfg["seeds"])))
    put("cfg.cvseed", str(cfg["cv_seed"]))
    put("cfg.draws", num(cfg["bootstrap_draws"]))
    put("cfg.bootseed", str(cfg["bootstrap_seed"]))
    put("cfg.threshold", str(cfg["practical_threshold"]))
    put("cfg.nfolds", str(len(json.loads((ROOT / cfg["folds"]).read_text(encoding="utf-8"))["folds"]["drones"])))
    put("cfg.foldseed", str(cfg["fold_seed"]))
    put("cfg.histdepth", num(cfg["history_depth"]))
    put("cfg.window", str(dense["max_seq_len"]))
    put("cfg.rrfk", str(dense["rrf_k"]))
    put("cfg.cek", str(dense["ce_k"]))
    put("cfg.cetokens", str(dense["ce_query_tokens"]))
    put("cfg.ftlr", "2\\times10^{-5}" if ft["lr"] == 2e-5 else str(ft["lr"]))
    put("cfg.ftbatch", str(ft["batch_size"]))
    put("cfg.ftepochs", str(ft["max_epochs"]))
    put("cfg.ftwd", str(ft["weight_decay"]))
    put("cfg.ftwarm", str(int(100 * ft["warmup_fraction"])) + "\\%")
    put("cfg.ftscale", str(int(ft["scale"])))
    put("cfg.ftseed", str(ft["ft_seed"]))
    put("cfg.ftneg", str(ft["hard_negatives_from"]["S2_bm25_history"]))
    put("cfg.revision", cfg["data_revision"][:8])
    import inspect
    from src.retrieval import BM25Index
    sig = inspect.signature(BM25Index.__init__).parameters
    put("cfg.k1", str(sig["k1"].default))
    put("cfg.b", str(sig["b"].default))
    put("cfg.failthr", str(J("errors/summary.json")["failure_threshold_ndcg10"]))
    put("cfg.alpha", str(J("stats/ablations.json")["alpha"]))
    put("cfg.ninetyfive", "95\\%")


def data_tables():
    a = J("data_audit.json")
    cand = J("candidates/main.json")
    t = a["totals"]
    put("data.passages", num(t["passages"]))
    put("data.dup", num(t["duplicate_texts"]))
    put("data.dupshare", pct(a["duplicate_share_total"]))
    for src, key in (("BRIGHT", "bright"), ("StackExchange", "se")):
        med = [v["passage_words_median"] for v in a["domains"].values() if v["source"] == src]
        put(f"data.{key}medlo", f"{min(med):.0f}")
        put(f"data.{key}medhi", f"{max(med):.0f}")
    put("data.convtr", num(t["train_conversations"]))
    put("data.convdev", num(t["dev_conversations"]))
    put("data.turnstr", num(t["train_scored_turns"]))
    put("data.turnsdev", num(t["dev_scored_turns"]))
    put("data.domains", str(len(a["domains"])))
    put("data.bright", str(sum(d["source"] == "BRIGHT" for d in a["domains"].values())))
    put("data.se", str(sum(d["source"] != "BRIGHT" for d in a["domains"].values())))
    put("data.missingids", str(t["train_missing_gold_ids_in_benchmark"] + t["dev_missing_gold_ids_in_benchmark"]))
    put("data.missingocc", str(t["train_missing_gold_occurrences_in_benchmark"] + t["dev_missing_gold_occurrences_in_benchmark"]))
    put("data.shared", str(t["gold_in_both_train_and_dev"]))
    j = a["consecutive_gold_jaccard_all"]
    pairs = j["train"]["pairs"] + j["dev"]["pairs"]
    w = lambda k: (j["train"][k] * j["train"]["pairs"] + j["dev"][k] * j["dev"]["pairs"]) / pairs  # noqa: E731
    put("data.jpairs", num(pairs))
    put("data.jmean", f"{w('mean'):.2f}")
    put("data.jident", pct(w("identical_share")))
    put("data.jdisj", pct(w("disjoint_share")))
    hd = a["history_words_by_depth"]["dev"]
    put("data.hist3", f"{hd['3']['median']:.0f}")
    put("data.histover", pct(np.mean([hd[k]["share_over_512_tokens"] for k in hd]), 0))
    m = cand["macro"]
    put("cand.uniondev", f3(m["dev"]["candidate_recall"]))
    put("cand.uniontr", f3(m["train"]["candidate_recall"]))
    put("cand.histdev", f3(m["dev"]["recall_history_top100"]))
    put("cand.curdev", f3(m["dev"]["recall_current_top100"]))
    put("cand.hist1000dev", f3(m["dev"]["recall_history_top1000"]))
    put("cand.gain", f3(m["dev"]["candidate_recall"] - m["dev"]["recall_history_top100"]))
    put("cand.mean", f"{np.mean([d['splits']['dev']['candidates_mean'] for d in cand['domains'].values()]):.0f}")
    put("cand.missdev", pct(1 - m["dev"]["candidate_recall"], 0))
    a7 = J("candidates/abl_a7_no_answers.json")["macro"]["dev"]["candidate_recall"]
    put("cand.a7dev", f3(a7))
    L = ["\\begin{table*}[t]\\centering\\small", "\\begin{tabular}{llrrrrr}\\toprule",
         "Domain & Source & Passages & Dup.\\ \\% & Conv.\\ (train/dev) & Turns (train/dev) & Cand.\\ recall (dev)\\\\\\midrule"]
    for i, d in enumerate(DOM_ORDER):
        r = a["domains"][d]
        if i == 6:
            L.append("\\midrule")
        L.append(f"{DOM[d]} & {r['source']} & {num(r['passages'])} & {100 * r['duplicate_share']:.1f} & "
                 f"{r['splits']['train']['conversations']} / {r['splits']['dev']['conversations']} & "
                 f"{r['splits']['train']['scored_turns']} / {r['splits']['dev']['scored_turns']} & "
                 f"{f3(cand['domains'][d]['splits']['dev']['candidate_recall'])}\\\\")
    L += ["\\midrule", f"All & & {num(t['passages'])} & {100 * a['duplicate_share_total']:.1f} & {t['train_conversations']} / "
          f"{t['dev_conversations']} & {num(t['train_scored_turns'])} / {t['dev_scored_turns']} & {f3(m['dev']['candidate_recall'])}\\\\",
          "\\bottomrule\\end{tabular}",
          "\\caption{Data audit of the eleven domains of sub-track 2a (RETECO v1.1, Track~2). Dup.\\ \\%: passages whose lower-cased, "
          "whitespace-normalised text repeats an earlier passage. Cand.\\ recall: share of gold passages inside the "
          "union candidate set $C_t$ (macro average in the last row); it bounds every re-ranker.}\\label{tab:data}",
          "\\end{table*}"]
    write("tab_data", L)


def main_tables():
    mt = J("dev/main_table.json")
    for n, e in mt.items():
        k = SHORT.get(n, n)
        for m in ("ndcg10", "recall10", "recall100", "mrr10", "candidate_recall"):
            put(f"{k}.{m}", f3(e[m]["mean"]))
            put(f"{k}.{m}4", f4(e[m]["mean"]))
        if e["ndcg10"]["sd"] is not None:
            put(f"{k}.sd", f4(e["ndcg10"]["sd"]))
    put("sd.max", f4(max(mt[n]["ndcg10"]["sd"] for n in LEARNED)))
    from src.drift import BASE_FEATURES, FEATURES
    put("feat.base", str(len(BASE_FEATURES)))
    put("feat.all", str(len(FEATURES)))
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3.2pt}",
         "\\begin{tabular}{lccccc}\\toprule", "System & nDCG@10 & SD & R@10 & R@100 & MRR@10\\\\\\midrule"]
    groups = [("Lexical", ["S1_bm25_current", "S2_bm25_history", "S3_bm25_prev_questions"]),
              ("Learned re-rankers", ["S4_classical_lr", "S4b_classical_lr_hist100", "S5_pairwise_base", "S6_pointwise_all", "S7_drift_pr"]),
              ("Pretrained", ["S8_e5_current", "S8_e5_history", "S9_rrf_bm25_e5", "S10_ce_minilm", "S11_e5ft_current", "S11_e5ft_history"])]
    shown = [n for _, names in groups for n in names]
    cell = {m: dict(zip(shown, bold_best([mt[n][m]["mean"] for n in shown], f3)))
            for m in ("ndcg10", "recall10", "recall100", "mrr10")}
    for gi, (g, names) in enumerate(groups):
        if gi:
            L.append("\\midrule")
        L.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{g}}}}}\\\\")
        for n in names:
            e = mt[n]
            sd = f4(e["ndcg10"]["sd"]) if e["ndcg10"]["sd"] is not None else "--"
            L.append(f"{SYS[n]} & {cell['ndcg10'][n]} & {sd} & {cell['recall10'][n]} & {cell['recall100'][n]} & "
                     f"{cell['mrr10'][n]}\\\\")
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Official dev split (a reused benchmark), domain-macro averages. Learned systems: mean over three seeds; "
          "SD is the sample SD of nDCG@10 over seeds, shown to four decimals (an SD of 0.0000 means identical rankings, not zero "
          "uncertainty). Bold: best in the column at the precision shown, ties included. Re-rankers S4--S7 order the union "
          "candidates $C_t$ except S4b; numbers in brackets are feature counts; c and h mark the current-question and "
          "with-history variants.}\\label{tab:main}", "\\end{table}"]
    write("tab_main", L, scale="\\columnwidth")
    # per-domain (appendix, four decimals)
    cols = ["S2_bm25_history", "S4_classical_lr", "S5_pairwise_base", "S7_drift_pr", "S8_e5_history", "S9_rrf_bm25_e5",
            "S10_ce_minilm", "S11_e5ft_history"]
    L = ["\\begin{table*}[t]\\centering\\small", "\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule",
         "Domain & " + " & ".join(SHORT[c] for c in cols) + "\\\\\\midrule"]
    for i, d in enumerate(DOM_ORDER):
        if i == 6:
            L.append("\\midrule")
        vals = [mt[c]["per_domain_ndcg10"][d] for c in cols]
        L.append(DOM[d] + " & " + " & ".join(bold_best(vals, f4)) + "\\\\")
    ft, bm = mt["S11_e5ft_history"], mt["S2_bm25_history"]
    for s, key in (("BRIGHT", "bright"), ("StackExchange", "se")):
        doms = [d for d in DOM_ORDER if d in (BRIGHT_DOMS if s == "BRIGHT" else SE_DOMS)]
        put(f"S11h.{key}", f3(ft["by_source_ndcg10"][s]))
        put(f"S2.{key}", f3(bm["by_source_ndcg10"][s]))
        put(f"S11h.{key}wins", str(sum(ft["per_domain_ndcg10"][d] > bm["per_domain_ndcg10"][d] for d in doms)))
        put(f"S11h.{key}n", str(len(doms)))
    src = {s: [mt[c]["by_source_ndcg10"][s] for c in cols] for s in ("BRIGHT", "StackExchange")}
    L += ["\\midrule"] + [f"{s} (macro) & " + " & ".join(bold_best(vals, f4)) + "\\\\" for s, vals in src.items()]
    L += ["All (macro) & " + " & ".join(bold_best([mt[c]["ndcg10"]["mean"] for c in cols], f4)) + "\\\\",
          "\\bottomrule\\end{tabular}",
          "\\caption{Dev nDCG@10 per domain (learned systems: mean over seeds); BRIGHT domains first. Bold: best in the row "
          "at the precision shown, ties included. S8h, S11h: E5 with history.}\\label{tab:domains}", "\\end{table*}"]
    write("tab_domains", L)
    for s in ("BRIGHT", "StackExchange"):
        for c in ("S2_bm25_history", "S4_classical_lr", "S7_drift_pr", "S9_rrf_bm25_e5", "S11_e5ft_history"):
            put(f"{SHORT[c]}.{s.lower()}", f3(mt[c]["by_source_ndcg10"][s]))
    dp = mt["S7_drift_pr"]["by_depth_ndcg10"]
    put("S7.depth1", f3(dp["1"]["mean"]))
    put("S2.depth1", f3(mt["S2_bm25_history"]["by_depth_ndcg10"]["1"]["mean"]))


def stats_tables():
    p = J("stats/primary.json")
    fv = J("stats/fold_variation.json")
    rob = J("robustness.json")
    put("rob.minn", str(rob["descriptive_below_turns"]))
    put("rob.scale", "100")   # the robustness figure prints differences x 100 (make_figures.SCALE)
    names = {"P1": "\\sys{} $-$ BM25 + history (S2)", "P2": "\\sys{} $-$ classical LR (S4)", "P3": "\\sys{} $-$ pairwise base (S5)"}
    fold_of = {"P1": "S2_bm25_history", "P2": "S4_classical_lr", "P3": "S5_pairwise_base"}
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{2.6pt}", "\\begin{tabular}{lcccc}\\toprule",
         "Comparison & $\\Delta$ & 95\\% CI & $\\Delta{\\le}0$ & Folds $+$\\\\\\midrule"]
    for pid, c in p["comparisons"].items():
        put(f"{pid}.delta", sg(c["delta"]))
        put(f"{pid}.delta4", sg(c["delta"], 4))
        put(f"{pid}.ci", ci(c["ci95"]))
        put(f"{pid}.ci4", ci(c["ci95"], 4))
        put(f"{pid}.lo", sg(c["ci95"][0]))
        put(f"{pid}.hi", sg(c["ci95"][1]))
        put(f"{pid}.share", f3(c["share_le_zero"]))
        b, t_, w = c["turns_better_tied_worse"]
        put(f"{pid}.better", str(b))
        put(f"{pid}.tied", str(t_))
        put(f"{pid}.worse", str(w))
        fd = fv["differences_vs_S7"][fold_of[pid]]
        put(f"{pid}.foldmean", sg(fd["mean"]))
        put(f"{pid}.foldpos", str(fd["folds_positive"]))
        rc = rob["comparisons"][pid]
        put(f"{pid}.cellspos", str(rc["cells_positive"]))
        put(f"{pid}.cells", str(rc["cells_total"]))
        put(f"{pid}.bright", sg(rc["source"]["BRIGHT"]["delta"]))
        put(f"{pid}.se", sg(rc["source"]["StackExchange"]["delta"]))
        put(f"{pid}.r100", sg(rc["metric"]["recall100"]["delta"], 4))
        L.append(f"{pid}: {names[pid]} & {sg(c['delta'], 4)} & {ci(c['ci95'], 4)} & {f3(c['share_le_zero'])} & {fd['folds_positive']}/5\\\\")
    L += ["\\bottomrule\\end{tabular}",
          f"\\caption{{Primary comparisons, declared before the dev runs. $\\Delta$: dev domain-macro nDCG@10 difference on "
          f"seed-averaged per-turn scores; 95\\% percentile interval of a paired bootstrap that resamples conversations within "
          f"each domain ({num(p['draws'])} draws, seed {p['seed']}). $\\Delta{{\\le}}0$: share of draws at or below zero "
          f"(descriptive, not a $p$-value). Folds $+$: training folds where the out-of-fold difference is positive. Differences are "
          f"shown to four decimals because they are small.}}"
          "\\label{tab:primary}", "\\end{table}"]
    write("tab_primary", L, scale="\\columnwidth")
    s7 = fv["systems"]["S7_drift_pr"]
    put("S7.oof", f3(s7["mean"]))
    put("S7.oofsd", f3(s7["sd"]))
    put("S7.lambda", str(s7["lambda"]))
    put("S4b.lambda", str(fv["systems"]["S4b_classical_lr_hist100"]["lambda"]))
    L = ["\\begin{table}[t]\\centering\\small", "\\begin{tabular}{lccc}\\toprule",
         "System & $\\lambda$ & OOF nDCG@10 & SD (folds)\\\\\\midrule"]
    base = J("cv/baselines.json")["S2_bm25_history"]
    L.append(f"S2 BM25 + history & -- & {f4(base['mean'])} & {f4(base['sd'])}\\\\")
    for n, v in fv["systems"].items():
        specs = C("configs/systems.json")["ablations"]
        lab = SYS.get(n) or (n.split("_")[0] + " " + specs[n]["label"] if n in specs else n.replace("_", "\\_"))
        L.append(f"{lab} & {v['lambda']} & {f4(v['mean'])} & {f4(v['sd'])}\\\\")
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Training folds: chosen $\\lambda$ and out-of-fold domain-macro nDCG@10 (mean and SD over the five "
          "folds, seed 42). No dev turn is involved.}\\label{tab:folds}", "\\end{table}"]
    write("tab_folds", L)


def ablation_table():
    ab = J("stats/ablations.json")["results"]
    reg = J("ablations.json")["ablations"]
    eff = {"A7_no_answers": "cand.+ord.", "A8_history_candidates": "cand.", "A10_frozen_vs_finetuned_e5": "retriever"}
    L = ["\\begin{table*}[t]\\centering\\small", "\\begin{tabular}{llp{6.1cm}cccc}\\toprule",
         "ID & Removed or changed & Registered hypothesis & Effect on & $\\Delta$ & 95\\% CI & $p_\\mathrm{Holm}$ / outcome\\\\\\midrule"]
    label = {"A1_no_prior": "prior, gated prior", "A2_no_drift": "gated prior, drift match", "A3_prior_no_gating": "gated prior",
             "A4_pairwise_base": "all three new features", "A5_pointwise_all": "pairwise $\\to$ pointwise loss",
             "A6_no_length": "length feature", "A7_no_answers": "answers in history", "A8_history_candidates": "current-question branch",
             "A9_unweighted_pairs": "domain/query weights", "A10_frozen_vs_finetuned_e5": "E5 fine-tuning (S11h vs S8h)"}
    for aid, r in ab.items():
        k = aid.split("_")[0]
        put(f"{k}.delta", sg(r["delta_a_minus_b"]))
        put(f"{k}.delta4", sg(r["delta_a_minus_b"], 4))
        put(f"{k}.ci", ci(r["ci95"]))
        put(f"{k}.ci4", ci(r["ci95"], 4))
        put(f"{k}.p", pval(r["p_two_sided"]))
        put(f"{k}.pholm", pval(r["p_holm"]))
        put(f"{k}.outcome", r["outcome"])
        out = {"supported": "supported", "not supported": "not supported",
               "significant but practically negligible": "negligible", "opposite direction": "opposite"}[r["outcome"]]
        L.append(f"{k} & {label[aid]} & {tex(reg[aid]['hypothesis'])} & {eff.get(aid, 'order')} & {sg(r['delta_a_minus_b'], 4)} & "
                 f"{ci(r['ci95'], 4)} & {pval(r['p_holm'])} {out}\\\\")
    put("abl.nsupported", str(sum(r["outcome"] == "supported" for r in ab.values())))
    put("abl.n", str(len(ab)))
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Ablations. Hypotheses were registered before any ablation was fitted (\\texttt{results/ablations.json}). "
          "$\\Delta$ is \\sys{} minus the ablation on dev nDCG@10 (A10: S11 minus S8), so a positive value means the removed "
          "part helped. Paired conversation sign-flip test stratified by domain, Holm-corrected over the ten ablations; "
          "``supported'' requires $p_\\mathrm{Holm}<0.05$ and $\\Delta\\ge0.01$. The intervals are unadjusted bootstrap "
          "intervals over conversations, so one can exclude zero while the corrected test does not reject (A5, A8). A4 and "
          "A5 are S5 and S6, so A4 is the comparison P3; A1 differs from A4 only beyond four decimals. A7 changes both the "
          "candidates and their order, and the two parts are not separated.}\\label{tab:ablation}",
          "\\end{table*}"]
    write("tab_ablation", L, scale="\\textwidth")
    a = ab
    put("A6.q1", sg(a["A6_no_length"]["by_gold_length_quartile"]["Q1"]["delta"]))
    put("A6.q4", sg(a["A6_no_length"]["by_gold_length_quartile"]["Q4"]["delta"]))
    put("A8.nov3", sg(a["A8_history_candidates"]["by_novelty_bin"]["[0.5,0.75)"]["delta"]))
    put("A9.gold1", sg(a["A9_unweighted_pairs"]["by_n_gold"]["1"]["delta"]))
    put("A7.candabl", f3(a["A7_no_answers"]["candidate_recall_b"]))


def error_tables():
    s = J("errors/summary.json")
    w = J("errors/win_loss.json")
    o = s["overall"]
    put("err.n", str(o["failures"]))
    put("err.turns", str(s["turns"]))
    put("err.rate", pct(s["failure_rate"]))
    put("err.retr", str(o["retrieval_miss"]))
    put("err.rank", str(o["ranking_miss"]))
    put("err.e5thr", f"{s['e5_threshold_terms_train_p25']:.0f}")
    for k in ("E1", "E2", "E3", "E4", "E5"):
        put(f"err.{k}", str(o["flag_counts"][k]))
        put(f"err.{k}share", pct(o["flag_share"][k], 0))
        put(f"err.{k}prim", str(o["primary_counts"].get(k, 0)))
    put("err.E7prim", str(o["primary_counts"].get("E7", 0)))
    put("err.rate1", pct(s["by_depth"]["1"]["failure_rate"]))
    put("err.fail1", str(s["by_depth"]["1"]["failures"]))
    put("err.turns1", str(s["by_depth"]["1"]["turns"]))
    put("err.ratehinov", pct(s["by_novelty"]["[0.75,1]"]["failure_rate"]))
    wo = w["overall"]
    put("wl.better", str(wo["better"]))
    put("wl.tied", str(wo["tied"]))
    put("wl.worse", str(wo["worse"]))
    names = {"E1": "Retrieval miss (no gold in $C_t$)", "E2": "Duplicate-text miss", "E3": "History drift",
             "E4": "Prior over-persistence", "E5": "Vocabulary or reasoning gap"}
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llccc}\\toprule",
         "& Category & Flagged & Primary & BRIGHT / SE\\\\\\midrule"]
    bs, se = s["by_source"]["BRIGHT"]["primary_counts"], s["by_source"]["StackExchange"]["primary_counts"]
    for k, nm in names.items():
        L.append(f"{k} & {nm} & {o['flag_counts'][k]} ({100 * o['flag_share'][k]:.0f}\\%) & {o['primary_counts'].get(k, 0)} & "
                 f"{bs.get(k, 0)} / {se.get(k, 0)}\\\\")
    L.append(f"E7 & None of E1--E5 & -- & {o['primary_counts'].get('E7', 0)} & {bs.get('E7', 0)} / {se.get('E7', 0)}\\\\")
    L += ["\\bottomrule\\end{tabular}",
          f"\\caption{{Automatic error categories for the {o['failures']} failing dev turns of \\sys{{}} (seed 42; nDCG@10 $<$ 0.5, "
          "the failure threshold of our first assignment), defined before any example was read; the exact rules are in "
          "Appendix~\\ref{app:rules}. Flags can co-occur; the primary category is the first match in the order E1--E5. E6 "
          "(plausible but unjudged) needs a reader. E1--E7 are error codes, unrelated to the E5 encoder.}\\label{tab:errors}",
          "\\end{table}"]
    write("tab_errors", L)
    rows = list(csv.DictReader(open(ROOT / "analysis" / "manual_sample.csv", encoding="utf-8")))
    cnt = Counter(r["draft_label"] for r in rows)
    put("man.n", str(len(rows)))
    for k in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
        put(f"man.{k}", str(cnt.get(k, 0)))
    e4 = [r for r in rows if r["auto_primary"] == "E4"]
    put("man.e4n", str(len(e4)))
    put("man.e4agree", str(sum(r["draft_label"] == "E4" for r in e4)))
    human_label_macros(rows)


def human_label_macros(rows):
    """Sentences on the human labels for Sections 5, 7 and 9 and the slides, and the appendix table,
    written from results/errors/human_agreement.json (scripts/human_labels.py score). Their wording
    follows the labelling state, so the text never claims labels that do not exist."""
    a = J("errors/human_agreement.json")
    lab = list(csv.DictReader(open(ROOT / "analysis" / "human_labels_30.csv", encoding="utf-8")))
    adj_p = ROOT / "analysis" / "adjudication.csv"
    adj = list(csv.DictReader(open(adj_p, encoding="utf-8"))) if adj_p.exists() else []
    key = [[r["id"], r["labeller_1"], r["labeller_2"]] for r in lab] + [[x["id"], x["agreed_label"]] for x in adj]
    if hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest() != a["fingerprint"]:
        raise SystemExit("results/errors/human_agreement.json is older than analysis/human_labels_30.csv: "
                         "run scripts/human_labels.py score")
    n, st, cite = a["n"], a["state"], "\\citep{cohen1960kappa}"
    lvl = f"{round(100 * a['ci_level'])}\\%"
    put("man.human", str(n))

    def k(x):
        return "--" if x is None else f"${x:.2f}$"

    def kci(p):
        b = p.get("bootstrap")
        return k(p["kappa"]) + (f" ({lvl} bootstrap interval {k(b['ci'][0])} to {k(b['ci'][1])})" if b else "")

    def prec(t):
        per = ", ".join(f"{c} {v['correct']} of {v['tagged']}" for c, v in t["per_tag"].items())
        return f"{t['correct']} of its {t['tagged']} tagged turns ({per})"

    table = ["% no human labels yet: the agreement table appears once scripts/human_labels.py score has both labellers"]
    if st == "none":
        text = ("No team member has checked these drafts, so we report only that plausible but unjudged passages "
                f"(E6) are their most frequent label (\\R{{man.E6}} of \\R{{man.n}}) and draw no conclusion from it.")
        dev = "No team member has checked the coding assistant's draft error labels (Section~\\ref{sec:errors})."
        limit = "The manual error labels are drafts written by the coding assistant that no team member has checked."
        slide = "Draft labels by the coding assistant, not checked by the team"
    elif st == "one":
        m = 1 if "draft_vs_labeller_1" in a else 2
        p, t = a[f"draft_vs_labeller_{m}"], a["tag_precision"][f"labeller_{m}"]
        text = (f"One team member labelled {n} of these turns without the drafts or the automatic tags; the second "
                f"labeller is missing, so no agreement between team members is reported. The drafts give the same "
                f"label on {p['agree']} of {n} turns, and the primary automatic tag is correct for {prec(t)}.")
        dev = (f"Only one team member labelled the error sample, so no inter-annotator agreement is reported "
               "(Section~\\ref{sec:errors}).")
        limit = "The manual error labels rest on one team member, with no second labeller."
        slide = f"One member labelled {n} turns; no second labeller"
    else:
        mm = a["labeller_1_vs_labeller_2"]
        ref = "agreed" if a.get("adjudication", {}).get("complete") else None
        refs = ("the agreed labels" if ref else "the first labeller's labels")
        t = a["tag_precision"][ref or "labeller_1"]
        ag = a["counts"]["agreed" if ref else "labeller_1"]
        top = max(ag, key=ag.get)
        rest = ", ".join(f"{c} {v}" for c, v in sorted(ag.items()) if c != top)
        names = {"E1": "retrieval misses", "E2": "duplicate-text misses", "E3": "history drift",
                 "E4": "prior over-persistence", "E5": "vocabulary or reasoning gaps",
                 "E6": "plausible unjudged passages", "E7": "other"}
        put("man.top", top)
        put("man.topn", str(ag[top]))
        put("man.E6h", str(ag.get("E6", 0)))
        put("man.kappa", k(mm["kappa"]))
        dv = a.get("draft_vs_agreed")
        pt = t["per_tag"]
        text = (f"Two team members labelled {n} of them independently, without the drafts or the automatic tags, "
                f"and settled the {a['adjudication']['disagreements']} disagreements together. Cohen's $\\kappa$ "
                f"{cite} is {kci(mm)} (Table~\\ref{{tab:agreement}}). In this stratified sample, {names[top]} "
                f"({top}) are the main cause, {ag[top]} of {n} turns ({rest}). Against the agreed labels, the E1 and "
                f"E5 tags are right on {pt['E1']['correct']} of {pt['E1']['tagged']} and {pt['E5']['correct']} of "
                f"{pt['E5']['tagged']} turns, while the drift and prior tags (E3, E4) are never confirmed."
                + (f" Our coding assistant's draft labels match on only {dv['agree']} of {n}, so we do not use them."
                   if dv else ""))
        dev = (f"The error labels come from two team members labelling {n} turns independently "
               "(Section~\\ref{sec:errors}).")
        limit = f"The human error labels cover {n} turns, so the category shares are coarse."
        slide = f"Two members labelled {n} turns independently: $\\kappa$ = {k(mm['kappa'])}"
        d1, d2 = a["draft_vs_labeller_1"], a["draft_vs_labeller_2"]
        draws = num(mm.get("bootstrap", {}).get("draws", 0))
        table = ["\\begin{table}[t]\\centering\\small", "\\begin{tabular}{lccc}\\toprule",
                 "Pair & Same label & $\\kappa$ & " + lvl + " interval\\\\\\midrule"]
        pairs = [("Labeller 1 vs labeller 2", mm), ("Drafts vs labeller 1", d1), ("Drafts vs labeller 2", d2)]
        if a.get("draft_vs_agreed"):
            pairs.append(("Drafts vs agreed", a["draft_vs_agreed"]))
        for nm, p in pairs:
            b = p.get("bootstrap", {}).get("ci", [None, None])
            table.append(f"{nm} & {p['agree']} of {p['n']} & {k(p['kappa'])} & {k(b[0])} to {k(b[1])}\\\\")
        table.append("\\midrule Automatic tag & Tagged & Correct & \\\\\\midrule")
        for c, v in t["per_tag"].items():
            table.append(f"{c} & {v['tagged']} & {v['correct']} & \\\\")
        table += ["\\bottomrule\\end{tabular}",
                  f"\\caption{{Agreement on the {n} human-labelled failures (bootstrap over turns, {draws} draws) "
                  f"and precision of the primary automatic tag against {refs}.}}\\label{{tab:agreement}}",
                  "\\end{table}"]
    put("man.slidebullet", {
        "none": f"The coding assistant drafted labels for \\R{{man.n}} sampled failures; no conclusion is drawn from them.",
        "one": f"One team member labelled {n} failures; a second labeller is missing.",
        "both": (f"Team labels: vocabulary gaps (E5) in \\R{{man.topn}} of {n}; drift tag never confirmed.") if st == "both" and a["counts"].get("agreed") else
                f"Two members labelled {n} failures independently."}[st])
    put("man.slidelimit", {"none": "Error labels are unchecked drafts.",
                           "one": "Error labels from one labeller only.",
                           "both": f"Human error labels cover only {n} turns."}[st])
    put("man.deveffect", {"none": "No human labels yet; the drafts are treated as unverified",
                          "one": "One labeller only; no agreement reported",
                          "both": "Drafts replaced by team labels; agreement in Table~\\ref{tab:agreement}"}[st])
    both = st == "both" and a["counts"].get("agreed")
    put("man.abstract", "Ranking errors outnumber missing evidence, and two team members' labels of \\R{man.human} "
        "failures ($\\kappa$ = \\R{man.kappa}) make vocabulary gaps, not drift, the main cause." if both else
        "Error analysis shows that ranking errors outnumber missing evidence.")
    put("man.whytext", " The team's labels agree (Section~\\ref{sec:errors})." if both else "")
    put("man.sparsetext", " The team labelled \\R{man.E6h} of the \\R{man.human} sampled failures this way (E6)."
        if both else "")
    put("man.nextstep", "Most labelled failures are vocabulary or reasoning gaps, which a semantic signal, such as a "
        "question rewritten by a language model, could close." if both else
        "Turns with a genuine change of focus need a semantic signal, such as a question rewritten by a language "
        "model, and the strict drift proxy shows where to test it.")
    put("man.humantext", text)
    put("man.devtext", dev)
    put("man.limittext", limit)
    put("man.slidetext", slide)
    write("tab_agreement", table)

def examples_table():
    ex = J("errors/examples.json")["examples"]
    order = [("success", "Success"), ("history_drift", "History drift (E3)"),
             ("duplicate_text_miss", "Duplicate-text miss (E2)"), ("vocabulary_gap", "Vocabulary gap (E5)"),
             ("plausible_unjudged", "Plausible unjudged (E6)")]
    L = ["\\begin{table*}[t]\\centering\\footnotesize", "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{3.7cm}"
         ">{\\raggedright\\arraybackslash}p{4.4cm}>{\\raggedright\\arraybackslash}p{4.4cm}}\\toprule",
         "Case & Turn & \\sys{} passage (rank) & Gold passage\\\\\\midrule"]
    for k, nm in order:
        e = ex[k]
        top, gold = e["shown_system"], e["shown_gold"]
        cut = lambda t, n=150: tex(t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " ...")  # noqa: E731
        why = {
            "success": f"Gold at rank {top['rank']}; BM25 + history scores {f3(e['ndcg10']['S2_bm25_history'])}.",
            "history_drift": (f"Rank {top['rank']} was gold for turn "
                              f"{', '.join(map(str, e.get('earlier_turns_with_shown_passage', [])))}; this turn's gold is new."),
            "duplicate_text_miss": (f"Rank {top['rank']} has the gold text under another identifier"
                                    + (f"; the team labelled the turn {e['team_label']}." if e.get("team_label")
                                       and e["team_label"] != "E2" else ".")),
            "vocabulary_gap": (f"The best gold passage shares {e.get('e5_overlap')} terms with question and history "
                               f"(rule: fewer than {e.get('e5_threshold', 0):.0f})."),
            "plausible_unjudged": (f"Team label: rank {top['rank']} answers part of the question but is not judged."
                                   if e.get("team_label") == "E6" else
                                   "Draft reading: the top passage seems to answer the turn but is not judged."),
        }[k]
        L.append(f"{nm} ({DOM[e['domain']]}, turn {e['turn']}; nDCG {f3(e['ndcg10']['S7_drift_pr_seed42'])}) & "
                 f"{cut(e['question'], 130)} & (rank {top['rank']}{', gold' if top['gold'] else ''}) {cut(top['text'])} & "
                 f"{cut(gold['text'])}\\\\")
        L.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{Why:}} {why}}}\\\\[2pt]")
        put(f"ex.{k}.ndcg", f3(e["ndcg10"]["S7_drift_pr_seed42"]))
        put(f"ex.{k}.bm25", f3(e["ndcg10"]["S2_bm25_history"]))
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Representative dev turns (\\sys{}, seed 42). The success case is chosen by a rule (largest gain over S2 "
          "among turns with nDCG@10 $\\ge$ 0.8 in Drones and Politics, the two domains of the demo), and the E3 row is the "
          "demo's history-drift case. The E2, E3 and E5 rows meet their automatic rules, and "
          "the passages shown are the ones the rule refers to (for E2, a duplicate and its gold twin). " + (
              "The E6 row is the one turn the team labelled E6, and the passage shown is the one their reason names. "
              if ex["plausible_unjudged"].get("team_label") == "E6" else
              "The E6 row is a draft reading by the coding assistant, not checked by a team member. ") +
          "Passages are shortened.}\\label{tab:examples}",
          "\\end{table*}"]
    write("tab_examples", L)


def comparison_table():
    x = J("external_reference.json")
    mt = J("dev/main_table.json")
    o, rc = x["organisers_bm25"], x["recor_paper"]
    put("ext.orgcur", f3(o["current_turn"]["dev"]))
    put("ext.orghist", f3(o["with_history"]["dev"]))
    put("ext.recorbm25", f3(rc["bm25"]["history"]))
    put("ext.recore5", f3(rc["e5"]["history"]))
    put("ext.recorbm25hr", f3(rc["bm25"]["history_plus_reasoning"]))
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llcc}\\toprule",
         "Reference result & Comparability & Theirs & Ours\\\\\\midrule",
         f"Organisers' BM25, current & direct & {f3(o['current_turn']['dev'])} & {f3(mt['S1_bm25_current']['ndcg10']['mean'])}\\\\",
         f"Organisers' BM25 + history & direct & {f3(o['with_history']['dev'])} & {f3(mt['S2_bm25_history']['ndcg10']['mean'])}\\\\",
         f"RECOR BM25 + history & approximate & {f3(rc['bm25']['history'])} & {f3(mt['S2_bm25_history']['ndcg10']['mean'])}\\\\",
         f"RECOR E5 + history (ours frozen, S8h) & approximate & {f3(rc['e5']['history'])} & {f3(mt['S8_e5_history']['ndcg10']['mean'])}\\\\",
         f"RECOR E5 + history (ours fine-tuned, S11h) & approximate & {f3(rc['e5']['history'])} & "
         f"{f3(mt['S11_e5ft_history']['ndcg10']['mean'])}\\\\",
         "BRIGHT (single-turn) & not comparable & -- & --\\\\",
         "Hidden test / leaderboard & none & -- & --\\\\",
         "\\bottomrule\\end{tabular}",
         "\\caption{Comparison with published results (nDCG@10, macro over the eleven domains). Organisers' runs: same "
         "split, corpus, qrels and metric, but Lucene analysis. RECOR \\citep{ali-etal-2026-recor}: same domains, split not "
         "stated, E5 size not stated (ours is E5-small). Ours: dev. No SemEval submission was made.}\\label{tab:compare}",
         "\\end{table}"]
    write("tab_compare", L)


def coef_table():
    from src.drift import FEATURES
    ws = [json.loads((ROOT / "checkpoints" / "S7_drift_pr" / f"seed{s}.json").read_text(encoding="utf-8")) for s in (13, 42, 2026)]
    w4 = [json.loads((ROOT / "checkpoints" / "S4_classical_lr" / f"seed{s}.json").read_text(encoding="utf-8")) for s in (13, 42, 2026)]
    W = np.array([m["weights"] for m in ws])
    W4 = np.array([m["weights"][:12] for m in w4])
    order = np.argsort(-np.abs(W.mean(0)))
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lcc}\\toprule",
         "Feature & \\sys{} & Classical LR\\\\\\midrule"]
    for i in order:
        f = FEATURES[i]
        lr = f"{W4.mean(0)[i]:+.3f}" if i < 12 else "--"
        L.append(f"\\texttt{{{f.replace('_', chr(92) + '_')}}} & {W.mean(0)[i]:+.3f} $\\pm$ {W.std(0, ddof=1)[i]:.3f} & {lr}\\\\")
        put(f"coef.{f.replace('_', '')}", f"{W.mean(0)[i]:+.3f}")
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Standardised coefficients of \\sys{} (mean $\\pm$ SD over three seeds) and of the classical LR (mean; "
          "pointwise, so its scale differs). Positive values push a passage up.}\\label{tab:coef}", "\\end{table}"]
    write("tab_coef", L)


def cost_table():
    c = J("cost.json")
    g = J("gpu/modal_steps.json")
    lat = c["latency"]
    put("cost.index", f"{c['cpu']['index_seconds_total']:.0f}")
    put("cost.feat", f"{c['cpu']['feature_seconds_total']:.0f}")
    put("cost.fit", f"{c['fit_seconds_per_head']['S7_drift_pr']['median']:.1f}")
    put("cost.latmed", f"{lat['drift_pr_total']['median_ms']:.0f}")
    put("cost.latp95", f"{lat['drift_pr_total']['p95_ms']:.0f}")
    put("cost.bm25med", f"{lat['bm25_history']['median_ms']:.0f}")
    put("cost.bm25p95", f"{lat['bm25_history']['p95_ms']:.0f}")
    put("cost.ram", f"{max(c['cpu']['peak_rss_gb_candidate_build'], lat['peak_rss_gb']):.1f}")
    st = g["steps_seconds"]
    secs = sum(st.values())
    put("cost.gpuh", f"{secs / 3600:.2f}")
    put("cost.usd", f"{secs / 3600 * g['price_per_container_hour_usd']['total']:.2f}")
    dense = J("gpu/dense_e5_frozen.json")
    sel, fin = J("gpu/finetune_select.json"), J("gpu/finetune_final.json")
    put("cost.gpumem", f"{max(sel['peak_gpu_memory_gb'], fin['peak_gpu_memory_gb'], dense.get('peak_gpu_memory_gb', 0)):.1f}")
    put("ft.epochs", str(sel["chosen_epochs"]))
    put("ft.examples", num(fin["train_examples"]))
    for e in sel["epochs"]:
        put(f"ft.fold0e{e['epoch']}", f3(e["fold0_macro_ndcg10"]))
    put("cpu.desc", c["hardware_local"]["processor"].split(" Family")[0] if c["hardware_local"].get("processor") else "laptop CPU")
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lr}\\toprule",
         "Step & Cost\\\\\\midrule", "\\multicolumn{2}{l}{\\emph{CPU (laptop, Python)}}\\\\",
         f"BM25 indexing, 11 corpora & {c['cpu']['index_seconds_total']:.0f} s\\\\",
         f"Candidates and features, all turns & {c['cpu']['feature_seconds_total']:.0f} s\\\\",
         f"Fit one \\sys{{}} head (L-BFGS-B) & {c['fit_seconds_per_head']['S7_drift_pr']['median']:.1f} s\\\\",
         f"\\sys{{}} per turn (median / p95) & {lat['drift_pr_total']['median_ms']:.0f} / {lat['drift_pr_total']['p95_ms']:.0f} ms\\\\",
         f"BM25 + history per turn (median / p95) & {lat['bm25_history']['median_ms']:.0f} / {lat['bm25_history']['p95_ms']:.0f} ms\\\\",
         f"Peak resident memory & {max(c['cpu']['peak_rss_gb_candidate_build'], lat['peak_rss_gb']):.1f} GB\\\\",
         "\\midrule\\multicolumn{2}{l}{\\emph{GPU (one NVIDIA L4, Modal)}}\\\\"]
    lab = {k: v for k, v in zip(st, ["S8--S10 (train and dev)", "S11 epoch selection", "S11 cancelled run (redone)",
                                     "S11 final training and retrieval"])}
    L += [f"{lab[k]} & {v / 60:.0f} min\\\\" for k, v in st.items()]
    L += [f"Total GPU container time & {secs / 3600:.2f} h (\\${secs / 3600 * g['price_per_container_hour_usd']['total']:.2f})\\\\",
          "\\bottomrule\\end{tabular}",
          "\\caption{Computational cost. Latency excludes the offline index build. GPU cost uses Modal's list prices for an "
          "L4 container with 8 cores and 32 GiB.}\\label{tab:cost}", "\\end{table}"]
    write("tab_cost", L)


def gap_table():
    gp = J("stats/split_gap.json")["systems"]
    tr = {n: json.loads(p.read_text(encoding="utf-8")) for n, p in
          ((p.stem, p) for p in (R / "train" / "systems").glob("*.json"))}
    mt = J("dev/main_table.json")
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lccccc}\\toprule",
         "Frozen system & Train & Dev & Gap & $p$ & Dom.\\ $+$\\\\\\midrule"]
    for n in ("S1_bm25_current", "S2_bm25_history", "S3_bm25_prev_questions", "S8_e5_current", "S8_e5_history",
              "S9_rrf_bm25_e5", "S10_ce_minilm"):
        g = gp[n]
        L.append(f"{SYS[n]} & {f3(tr[n]['macro_ndcg10_mean'])} & {f3(mt[n]['ndcg10']['mean'])} & {sg(g['gap_train_minus_dev'])} & "
                 f"{pval(g['perm_p_two_sided'])} & {g['domains_positive']}/11\\\\")
    g8 = gp["S8_e5_history"]
    put("gap.S8h", sg(g8["gap_train_minus_dev"]))
    put("gap.S8hp", pval(g8["perm_p_two_sided"]))
    put("gap.S8hdom", str(g8["domains_positive"]))
    put("gap.S2", sg(gp["S2_bm25_history"]["gap_train_minus_dev"]))
    put("gap.S2p", pval(gp["S2_bm25_history"]["perm_p_two_sided"]))
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Train minus dev nDCG@10 for systems that never saw either split, with our first assignment's conversation-level "
          "permutation test (1{,}000 permutations within domains, seed 13). Dom.\\ $+$: domains with a positive gap.}"
          "\\label{tab:gap}", "\\end{table}"]
    write("tab_gap", L)


def reproduction_macros():
    b = J("bm25_config_train.json")["macro_ndcg10"]
    put("bm25cfg.a1", f"{b['a1']['S2_history']:.4f}")
    put("bm25cfg.a2", f"{b['a2']['S2_history']:.4f}")
    a1 = J("a1_reproduction/bm25_check.json")["macro_ndcg10"]
    put("repro.cur", f"{a1['dev/bm25_cur']['new']:.4f}")
    put("repro.hist", f"{a1['dev/bm25_hist']['new']:.4f}")
    put("repro.prevq", f"{a1['dev/bm25_prevq']['new']:.4f}")
    t = J("a1_reproduction/s2_tiebreak.json")   # scripts/check_s2_ties.py
    if not t["explains_difference"]:
        raise SystemExit("s2_tiebreak.json no longer explains the S2 / A1 difference: rerun scripts/check_s2_ties.py")
    put("repro.histrun", f"{t['macro_ndcg10']['run_order']:.4f}")
    put("repro.tieturns", str(sum(v["turns_changed"] for v in t["per_domain"].values())))
    put("repro.tieconvs", str(len({(d, g["qid"].split("_turn_")[0]) for d, v in t["per_domain"].items()
                                   for g in v["changed_turns"]})))
    put("repro.tiedoms", " and ".join(DOM[d].lower() for d in t["domains_changed"]))
    lt = J("a1_reproduction/ltr_check.json")
    put("repro.ltr", f3(lt["dev_macro_ndcg10"]))
    put("repro.ltrC", str(lt["fit"]["C"]))
    pil = J("pilot/reproduction_diff.json")
    put("pilot.trec", str(pil["trec_files"]["rankings_identical"]))
    put("pilot.bytes", str(pil["trec_files"]["bytes_identical"]))
    put("pilot.compared", str(pil["trec_files"]["compared"]))
    ids = re.findall(r"^### (D\d+)\.", (ROOT / "DEVIATIONS.md").read_text(encoding="utf-8"), re.M)
    words = {6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten"}
    put("dev.n", str(len(ids)))
    put("dev.nword", words.get(len(ids), str(len(ids))))
    put("dev.last", ids[-1])
    put("pilot.drift", f"{pil['table6']['proposed']['new_mean']:.4f}")


def appendix_tables():
    """Appendix: the exact error rules (from the rubric fixed before any failure was read), the settings needed to
    reproduce the runs (from configs/ and results/env.json), and two facts the review asked to see."""
    rows = [l for l in (ROOT / "analysis" / "error_rubric.md").read_text(encoding="utf-8").splitlines()
            if re.match(r"^\| E\d \|", l)]
    L = ["\\begin{table*}[t]\\centering\\small",
         "\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}p{11.6cm}}\\toprule",
         "Code & Category & Rule\\\\\\midrule"]
    for l in rows:
        code, cat, rule = [c.strip() for c in l.strip().strip("|").split("|")]
        rule = rule.replace("`", "").replace("(A1 analyser)", "(the first assignment's analyser)")
        rule = tex(rule.replace("·", "XMULTX").replace("C_t", "XCTX"))
        rule = rule.replace("XMULTX", "$\\cdot$").replace("XCTX", "$C_t$")
        L.append(f"{code} & {tex(cat)} & {rule}\\\\")
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Error categories, as fixed in \\texttt{analysis/error\\_rubric.md} before any failure was read. They "
          "are applied to the failing dev turns of \\sys{} (seed 42). E1--E7 are error codes, unrelated to the E5 "
          "encoder.}\\label{tab:rules}", "\\end{table*}"]
    write("tab_rules", L)

    cfg, dense, ft = C("configs/main.json"), C("configs/dense.json"), C("configs/finetune.json")
    env = J("env.json")
    hw, pk = env["local_cpu_runs"]["hardware"], env["local_cpu_runs"]["packages"]
    gpu = env["modal_gpu_runs"]
    pins = dict(p.split("==") for p in gpu["pinned_requirements"] if "==" in p)
    epochs = J("gpu/finetune_select.json")["chosen_epochs"]
    import inspect
    from src.retrieval import BM25Index
    sig = inspect.signature(BM25Index.__init__).parameters
    k1, b = sig["k1"].default, sig["b"].default
    items = [
        ("BM25", f"$k_1={k1}$, $b={b}$ with our first assignment's analyser: lower-casing, "
                 "stop-word removal and Porter stemming, with Lucene-style query term weighting. Exact score ties keep "
                 "corpus order."),
        ("Candidates", f"Union of the BM25 current-question and BM25 + history top {cfg['candidate_k']} (Eq.~1)."),
        ("Linear heads", f"L-BFGS-B, at most {cfg['max_iterations']} iterations; $\\lambda$ from "
                         f"\\{{{', '.join(str(x) for x in cfg['lambda_grid'])}\\}} chosen on the training folds; seeds "
                         f"{', '.join(str(x) for x in cfg['seeds'])}; per gold passage {cfg['hard_negatives']} hard and "
                         f"{cfg['random_negatives']} random negatives."),
        ("Dense (S8)", f"\\texttt{{{gpu['models']['dense']['model']}}} at revision "
                       f"\\texttt{{{gpu['models']['dense']['revision'][:8]}}}; prefixes ``query: '' and ``passage: ''; at "
                       f"most {dense['max_seq_len']} tokens; S8h's query is the current question plus the newest history "
                       "that fits."),
        ("Fusion (S9)", f"Reciprocal rank fusion of S2 and S8h, $k={dense['rrf_k']}$, depth {dense['rrf_depth']}."),
        ("Cross-encoder (S10)", f"\\texttt{{{gpu['models']['ce']['model']}}} at revision "
                                f"\\texttt{{{gpu['models']['ce']['revision'][:8]}}}; re-ranks the S9 top {dense['ce_k']} "
                                f"with the current question plus the newest history within {dense['ce_query_tokens']} "
                                "tokens; lower S9 ranks follow."),
        ("Fine-tuning (S11)", f"InfoNCE with scale {ft['scale']:g}, AdamW, learning rate {ft['lr']:g}, batch "
                              f"{ft['batch_size']}, weight decay {ft['weight_decay']:g}, warm-up "
                              f"{int(100 * ft['warmup_fraction'])}\\%, at most {ft['max_epochs']} epochs"
                              + (f" ({epochs} chosen on training fold 0)" if epochs else "") +
                              f", seed {ft['ft_seed']}, one training run; one hard negative per example from the top "
                              f"{ft['hard_negatives_from']['S2_bm25_history']} of S2 and of S8h, plus in-batch "
                              "negatives; gold passages and their duplicates are never negatives."),
        ("Hardware", f"CPU steps on a Windows laptop ({tex(hw['processor'])}, {hw['logical_cpus']} logical CPUs, "
                     f"{hw['ram_gb']:g} GB RAM); GPU steps on one {gpu['gpu']} on Modal ({gpu['container']})."),
        ("Software", f"Python {hw['python']}; numpy {pk['numpy']}, scipy {pk['scipy']}, scikit-learn {pk['scikit-learn']}, "
                     f"nltk {pk['nltk']}, pytrec-eval {pk['pytrec-eval-terrier']}; torch {pins.get('torch', '?')}, "
                     f"sentence-transformers {pins.get('sentence-transformers', '?')} (\\texttt{{requirements.txt}})."),
        ("Code", "\\url{https://github.com/Ali-Sherazii/reteco_2a}, branch \\texttt{a3-final}, tag \\texttt{a3-submission}."),
    ]
    L = ["\\begin{table*}[t]\\centering\\small",
         "\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{13.6cm}}\\toprule", "Component & Setting\\\\\\midrule"]
    L += [f"{a} & {b}\\\\" for a, b in items]
    L += ["\\bottomrule\\end{tabular}",
          "\\caption{Settings needed to reproduce the runs, read from \\texttt{configs/} and \\texttt{results/env.json}.}"
          "\\label{tab:settings}", "\\end{table*}"]
    write("tab_settings", L)

    fv = J("stats/fold_variation.json")["systems"]
    lo = min(cfg["lambda_grid"])
    put("lam.min", str(lo))
    put("lam.nmin", str(sum(v["lambda"] == lo for v in fv.values())))
    put("lam.n", str(len(fv)))
    wl = J("errors/win_loss.json")["by_novelty"]
    names = {"[0,0.25)": "[0, 0.25)", "[0.25,0.5)": "[0.25, 0.5)", "[0.5,0.75)": "[0.5, 0.75)", "[0.75,1]": "[0.75, 1]"}
    put("wl.bins", "; ".join(f"{v['better']} better and {v['worse']} worse turns in {names[k]}" for k, v in wl.items()))


def slide_macros():
    """Numbers the slides need beyond the paper's."""
    from src.drift import BASE_FEATURES, FEATURES
    put("feat.hist", str(len(FEATURES) - len(BASE_FEATURES)))
    ab = J("stats/ablations.json")["results"]
    hist = [abs(r["delta_a_minus_b"]) for k, r in ab.items() if k.split("_")[0] in ("A1", "A2", "A3", "A4")]
    put("abl.histmax", f4(max(hist)))
    rob = J("robustness.json")["comparisons"]
    put("rob.seedspread", f4(max(max(v["delta"] for v in rob[p]["seed"].values())
                                 - min(v["delta"] for v in rob[p]["seed"].values()) for p in ("P1", "P2", "P3"))))
    mt = J("dev/main_table.json")
    for s, key in (("BRIGHT", "bright"), ("StackExchange", "se")):
        put(f"S7.{key}", f3(mt["S7_drift_pr"]["by_source_ndcg10"][s]))
    for k, e in J("errors/examples.json")["examples"].items():
        put(f"ex.{k}.turn", str(e["turn"]))
        put(f"ex.{k}.rank", str(e["shown_system"]["rank"]))
        put(f"ex.{k}.dom", DOM[e["domain"]])
        put(f"ex.{k}.domshort", {"medicalsciences": "Medical", "sustainable_living": "Sust.\\ living",
                                 "earth_science": "Earth sci."}.get(e["domain"], DOM[e["domain"]]))
        put(f"ex.{k}.ndcg", f3(e["ndcg10"]["S7_drift_pr_seed42"]))
    ov = J("history_overlap.json")
    put("data.ovq", f"{ov['question_only']:.1f}")
    put("data.ovqh", f"{ov['question_plus_history']:.1f}")


def unsigned_macros():
    """Prose states a direction in words ("falls by 0.142"), so signed differences get two companions:
    KEY.abs, the magnitude, and KEY.plain, the value without a leading plus (intervals too).
    Signed values stay in tables and figures, where the sign convention is defined."""
    num_re = re.compile(r"[+-]\d+(\.\d+)?")
    ci_re = re.compile(r"\[([+-]\d+(?:\.\d+)?), ([+-]\d+(?:\.\d+)?)\]")
    for k, v in list(MAC.items()):
        if num_re.fullmatch(v):
            put(f"{k}.abs", v[1:])
            put(f"{k}.plain", v.lstrip("+"))
        elif ci_re.fullmatch(v):
            a, b = ci_re.fullmatch(v).groups()
            put(f"{k}.plain", f"[{a.lstrip('+')}, {b.lstrip('+')}]")


def main():
    config_macros()
    data_tables()
    main_tables()
    stats_tables()
    ablation_table()
    error_tables()
    examples_table()
    comparison_table()
    coef_table()
    cost_table()
    gap_table()
    reproduction_macros()
    appendix_tables()
    slide_macros()
    unsigned_macros()
    lines = ["% Generated by scripts/make_tables.py from results/ -- do not edit by hand.",
             "\\makeatletter",
             "\\providecommand{\\R}[1]{\\@ifundefined{res@#1}{\\textbf{??#1}\\PackageWarning{results}{Undefined result #1}}"
             "{\\@nameuse{res@#1}}}"]
    for k in sorted(MAC):
        lines.append(f"\\@namedef{{res@{k}}}{{{MAC[k]}}}")
    lines.append("\\makeatother")
    text = "\n".join(lines) + "\n"
    for d in ("paper", "slides"):
        (ROOT / d).mkdir(exist_ok=True)
        (ROOT / d / "macros.tex").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(MAC)} macros; tables: {sorted(p.name for p in T.glob('*.tex'))}")


if __name__ == "__main__":
    main()
