"""Audit all Track 2 domains -> results/data_audit.json.

    python scripts/audit_data.py [--data work/reteco_data]

Counts passages, duplicate texts (lower-cased, whitespace-normalised, as in A1), missing gold
IDs (official qrels and benchmark gold_doc_ids, separately), empty questions, turns per split,
turns left without gold, history length by turn depth, gold-set overlap between consecutive
turns, gold passages that have a duplicate under another ID, and passages that are gold in both
train and dev conversations. Labels are only counted here; nothing is selected with them.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import list_domains, load_documents, load_turns  # noqa: E402

BRIGHT = {"biology", "earth_science", "economics", "psychology", "robotics", "sustainable_living"}
WORDS_PER_512_TOKENS = 380   # A1's conversion (about 1.35 WordPiece tokens per word)


def depth(t):
    return str(t) if t < 5 else "5+"


def quantiles(xs):
    if not xs:
        return None
    a = np.asarray(xs, dtype=float)
    return {"n": int(a.size), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "share_over_512_tokens": float(np.mean(a > WORDS_PER_512_TOKENS))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work/reteco_data")
    ap.add_argument("--out", default="results/data_audit.json")
    a = ap.parse_args()
    data = str(ROOT / a.data)
    domains, totals = {}, Counter()
    hist_by_depth = {sp: defaultdict(list) for sp in ("train", "dev")}
    jacc_all = {sp: [] for sp in ("train", "dev")}
    for dom in list_domains(data, 2):
        docs, dup = load_documents(Path(data) / "track2_recor" / dom / "documents.jsonl")
        sig = Counter(hashlib.sha256(t.lower().encode()).hexdigest() for t in docs.values())
        has_dup = {d for d, t in docs.items() if sig[hashlib.sha256(t.lower().encode()).hexdigest()] > 1}
        words = [len(t.split()) for t in docs.values()]
        rec = {"source": "BRIGHT" if dom in BRIGHT else "StackExchange", "passages": len(docs),
               "duplicate_texts": dup, "duplicate_share": dup / len(docs),
               "empty_passages": sum(1 for t in docs.values() if not t.strip()),
               "passage_words_median": float(np.median(words)), "splits": {}}
        gold_by_split = {}
        for sp in ("train", "dev"):
            rows, qrels = load_turns(data, dom, sp)
            qrels_file_ids = {d for g in qrels.values() for d in g}
            missing_qrels = sorted(d for d in qrels_file_ids if d not in docs)
            missing_bench = sorted({g for r in rows for g in r["gold_ids"] if g not in docs})
            remaining = {q: {d for d in g if d in docs} for q, g in qrels.items()}
            scored = [r for r in rows if remaining.get(r["qid"])]
            mismatch = sum(1 for r in rows if {g for g in r["gold_ids"] if g in docs} != remaining.get(r["qid"], set()))
            gold = set().union(*remaining.values()) if remaining else set()
            gold_by_split[sp] = gold
            jacc, ident, disj = [], 0, 0
            by_conv = defaultdict(list)
            for r in rows:
                by_conv[r["conv_id"]].append(r)
            for turns in by_conv.values():
                turns.sort(key=lambda r: r["turn_id"])
                for p, c in zip(turns, turns[1:]):
                    gp, gc = remaining.get(p["qid"], set()), remaining.get(c["qid"], set())
                    if gp and gc:
                        j = len(gp & gc) / len(gp | gc)
                        jacc.append(j)
                        ident += j == 1
                        disj += j == 0
            jacc_all[sp] += jacc
            for r in rows:
                if r["turn_id"] > 1 and remaining.get(r["qid"]):
                    hist_by_depth[sp][depth(r["turn_id"])].append(len(r["history"].split()))
            rec["splits"][sp] = {
                "conversations": len(by_conv), "turns": len(rows), "scored_turns": len(scored),
                "turns_without_remaining_gold": len(rows) - len(scored),
                "empty_questions": sum(1 for r in rows if not r["query"].strip()),
                "missing_gold_ids_in_qrels": missing_qrels, "missing_gold_ids_in_benchmark": missing_bench,
                "missing_gold_occurrences_in_benchmark": sum(1 for r in rows for g in r["gold_ids"] if g not in docs),
                "turns_where_qrels_differ_from_benchmark_gold_after_corpus_filter": mismatch,
                "gold_per_scored_turn_mean": float(np.mean([len(remaining[r["qid"]]) for r in scored])) if scored else 0.0,
                "distinct_gold_passages": len(gold),
                "gold_passages_with_duplicate_text": len(gold & has_dup),
                "scored_turns_with_a_duplicated_gold": sum(1 for r in scored if remaining[r["qid"]] & has_dup),
                "consecutive_gold_jaccard": {"pairs": len(jacc), "mean": float(np.mean(jacc)) if jacc else None,
                                             "identical_share": ident / len(jacc) if jacc else None,
                                             "disjoint_share": disj / len(jacc) if jacc else None},
            }
            for k in ("conversations", "turns", "scored_turns", "turns_without_remaining_gold", "empty_questions"):
                totals[f"{sp}_{k}"] += rec["splits"][sp][k]
            totals[f"{sp}_missing_gold_ids_in_qrels"] += len(missing_qrels)
            totals[f"{sp}_missing_gold_ids_in_benchmark"] += len(missing_bench)
            totals[f"{sp}_missing_gold_occurrences_in_benchmark"] += rec["splits"][sp]["missing_gold_occurrences_in_benchmark"]
        rec["gold_in_both_train_and_dev"] = len(gold_by_split["train"] & gold_by_split["dev"])
        totals["passages"] += len(docs)
        totals["duplicate_texts"] += dup
        totals["gold_in_both_train_and_dev"] += rec["gold_in_both_train_and_dev"]
        domains[dom] = rec
        print(dom, len(docs), dup, flush=True)
    out = {"definition_duplicate": "passage whose lower-cased, whitespace-normalised text repeats an earlier passage",
           "history_words_per_512_tokens": WORDS_PER_512_TOKENS,
           "totals": dict(totals), "duplicate_share_total": totals["duplicate_texts"] / totals["passages"],
           "history_words_by_depth": {sp: {k: quantiles(v) for k, v in sorted(d.items())} for sp, d in hist_by_depth.items()},
           "consecutive_gold_jaccard_all": {sp: {"pairs": len(v), "mean": float(np.mean(v)),
                                                 "identical_share": float(np.mean(np.asarray(v) == 1)),
                                                 "disjoint_share": float(np.mean(np.asarray(v) == 0))}
                                            for sp, v in jacc_all.items()},
           "domains": domains}
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("totals", "duplicate_share_total", "consecutive_gold_jaccard_all")}, indent=1))


if __name__ == "__main__":
    main()
