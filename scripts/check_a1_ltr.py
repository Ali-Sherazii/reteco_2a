"""Check A1's LR re-ranker as re-run through the merged code against the A1 report.

    python -m src.run_baselines --data work/reteco_data --out work/a1_repro --tracks 2 --systems ltr --top-k 100
    python scripts/check_a1_ltr.py --runs work/a1_repro

The reference values are transcribed from the A1 report (docs/A1_report.pdf: Table 3 for the
coefficients, Table 4 for the macro score, Table 7 for the domains; three decimals as printed).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import domain_dir, list_domains, load_corpus, load_topics, read_run, restrict_gold_to_corpus  # noqa: E402
from src.metrics import mean, pytrec_ndcg10  # noqa: E402

A1_REPORTED = {
    "source": "A1 report, Tables 3, 4 and 7 (three decimals as printed)",
    "C": 0.01, "cv_ndcg10": 0.503, "dev_macro_ndcg10": 0.457, "train_macro_ndcg10": 0.466,
    "coef": {"bm25_norm": 0.729, "bm25": 0.661, "hist_match_log": -0.311, "recip_rank": 0.172, "ana_x_cur": 0.145,
             "idf_cov": 0.142, "bm25_cur_norm": 0.096, "ana_x_hist": -0.067, "bm25_prevq_norm": -0.063,
             "doc_len_log": 0.061, "depth_x_cur": 0.054, "term_cov": -0.046},
    "dev_per_domain": {"biology": 0.623, "earth_science": 0.646, "economics": 0.541, "psychology": 0.596,
                       "robotics": 0.518, "sustainable_living": 0.553, "drones": 0.298, "hardware": 0.364,
                       "law": 0.349, "medicalsciences": 0.159, "politics": 0.374},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="work/a1_repro")
    ap.add_argument("--data", default="work/reteco_data")
    ap.add_argument("--out", default="results/a1_reproduction/ltr_check.json")
    a = ap.parse_args()
    data, runs = str(ROOT / a.data), ROOT / a.runs
    fit = json.loads((runs / "ltr" / "ltr_t2.json").read_text(encoding="utf-8"))
    out = {"reference": A1_REPORTED, "fit": {"C": fit["C"], "cv_ndcg10": fit["cv_ndcg10"], "coef": fit["coef_standardised"]}}
    for split in ("train", "dev"):
        per = {}
        for dom in list_domains(data, 2):
            ids, _ = load_corpus(domain_dir(data, 2, dom))
            topics = restrict_gold_to_corpus(load_topics(data, 2, dom, split), set(ids))
            run = read_run(str(runs / "runs" / "t2" / "ltr_lr" / f"{dom}_{split}.trec"))
            per[dom] = mean(pytrec_ndcg10(run, {t.qid: dict(t.gold) for t in topics}).values())
        out[f"{split}_per_domain"] = per
        out[f"{split}_macro_ndcg10"] = mean(per.values())
    r = A1_REPORTED
    out["matches_report_at_3_decimals"] = {
        "C": fit["C"] == r["C"], "cv": round(fit["cv_ndcg10"], 3) == r["cv_ndcg10"],
        "coefficients": all(round(fit["coef_standardised"][k], 3) == v for k, v in r["coef"].items()),
        "dev_macro": round(out["dev_macro_ndcg10"], 3) == r["dev_macro_ndcg10"],
        "train_macro": round(out["train_macro_ndcg10"], 3) == r["train_macro_ndcg10"],
        "dev_per_domain": {d: round(out["dev_per_domain"][d], 3) == v for d, v in r["dev_per_domain"].items()}}
    m = out["matches_report_at_3_decimals"]
    out["reproduced"] = all(v if isinstance(v, bool) else all(v.values()) for v in m.values())
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("reproduced", "matches_report_at_3_decimals", "dev_macro_ndcg10", "train_macro_ndcg10")}, indent=1))


if __name__ == "__main__":
    main()
