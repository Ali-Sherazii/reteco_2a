"""Why S2 (BM25 + history) differs from the first assignment's reproduced BM25 + history score.

    python scripts/check_s2_ties.py

S2's run is the cached full-history BM25 list in the order our ranking code returns it. The A1
check (scripts/check_a1_bm25.py) scores the same BM25 scores with pytrec_eval, which orders exact
score ties by document identifier (the trec_eval convention, used by A1). This script scores each
dev turn's cached top 100 both ways from the same raw scores (the "bm25" feature of the candidate
cache) and reports where the two orders differ, whether the tied passages repeat each other's
text, and in what order our code leaves tied passages.

Writes results/a1_reproduction/s2_tiebreak.json.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import domain_dir, load_corpus  # noqa: E402
from src.drift import FEATURES  # noqa: E402
from src.experiment import Data  # noqa: E402
from src.metrics import mean, ndcg_at_k, pytrec_ndcg10  # noqa: E402

DATA = "work/reteco_data"
OUT = ROOT / "results" / "a1_reproduction" / "s2_tiebreak.json"
BM25 = FEATURES.index("bm25")


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def main():
    data = Data(DATA, splits=("dev",))
    report, tie_pairs = {}, Counter()
    all_recs = data.records("dev")
    for dom in data.domains:
        recs = [r for r in all_recs if r["row"]["domain"] == dom]
        ids = data.ids[dom]
        run_order, docid_order, changed, groups = {}, {}, [], []
        for r in recs:
            q = r["row"]["qid"]
            score = dict(zip(r["cand_rows"].tolist(), r["x"][:, BM25].tolist()))
            top = r["hist_rows"][:100].tolist()
            run_order[q] = ndcg_at_k([ids[i] for i in top], r["qrels"])
            run = {q: {ids[i]: score[i] for i in top}}
            docid_order[q] = pytrec_ndcg10(run, {q: r["qrels"]})[q]
            for a, b in zip(top, top[1:]):
                if score[a] == score[b]:
                    tie_pairs["ascending_row" if a < b else "descending_row"] += 1
            if run_order[q] != docid_order[q]:
                ten = top[:10]
                tied = sorted({i for i in top for j in ten if i != j and score[i] == score[j]})
                changed.append(q)
                groups.append({"qid": r["row"]["raw_qid"], "ndcg10_run_order": run_order[q],
                               "ndcg10_docid_ties": docid_order[q], "tied_rows": tied,
                               "gold_among_tied": sum(ids[i] in r["qrels"] for i in tied)})
        if groups:   # check whether the tied passages repeat each other's text
            _, texts = load_corpus(domain_dir(str(ROOT / DATA), 2, dom))
            for g in groups:
                by_score = Counter()
                for i in g["tied_rows"]:
                    by_score[norm(texts[i])] += 1
                g["tied_passages_with_same_text_as_another"] = sum(c for c in by_score.values() if c > 1)
                g["tied_passages"] = len(g["tied_rows"])
                del g["tied_rows"]
            del texts
        report[dom] = {"turns": len(recs), "ndcg10_run_order": mean(run_order.values()),
                       "ndcg10_docid_ties": mean(docid_order.values()), "turns_changed": len(changed),
                       "changed_turns": groups}
        print(f"{dom:20s} run order {report[dom]['ndcg10_run_order']:.4f}  docid ties "
              f"{report[dom]['ndcg10_docid_ties']:.4f}  turns changed {len(changed)}")
    a1 = json.loads((ROOT / "results" / "a1_reproduction" / "bm25_check.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "results" / "dev" / "systems" / "S2_bm25_history.json").read_text(encoding="utf-8"))
    out = {
        "question": "S2 (BM25 + history, dev) is 0.4552 in Table 2 while the A1 reproduction reports 0.4543.",
        "method": "Score each dev turn's cached full-history top 100 twice from the same raw BM25 scores: in "
                  "the order of our run (S2) and with pytrec_eval, which orders exact ties by document "
                  "identifier as trec_eval and A1 do.",
        "macro_ndcg10": {"run_order": mean(v["ndcg10_run_order"] for v in report.values()),
                         "docid_ties": mean(v["ndcg10_docid_ties"] for v in report.values()),
                         "s2_reported": s2["macro_ndcg10_mean"],
                         "a1_reproduction_reported": a1["macro_ndcg10"]["dev/bm25_hist"]["new"]},
        "domains_changed": sorted(d for d, v in report.items() if v["turns_changed"]),
        "tie_order_in_our_runs": dict(tie_pairs),
        "per_domain": report,
    }
    m = out["macro_ndcg10"]
    out["explains_difference"] = (abs(m["run_order"] - m["s2_reported"]) < 1e-12
                                  and abs(m["docid_ties"] - m["a1_reproduction_reported"]) < 1e-12)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("macro_ndcg10", "domains_changed", "tie_order_in_our_runs",
                                          "explains_difference")}, indent=1))


if __name__ == "__main__":
    main()
