"""Representative examples for the paper (Table 6) and the demo -> results/errors/examples.json.

    python scripts/select_examples.py

Success: among Drones or Politics dev turns (turn > 1) where seed-42 Drift-PR reaches
nDCG@10 >= 0.8, the one with the largest gain over BM25 + history (ties by turn id).

Failures: the first picks came from the drafted manual sample (analysis/manual_sample.csv). Each
pick is checked against its category's rule with analysis/check_table6.py. A pick that fails is
replaced by the first failing turn, in sorted turn-id order, whose primary automatic category is
that code and that meets the rule. The demo's history-drift case is drawn the same way from the
Drones and Politics turns. The plausible-unjudged case (E6) has no automatic rule: it stays a
draft reading by the coding assistant, checked only for the necessary conditions.

The passages shown are fixed by rule: for E2 the highest-ranked duplicate and its gold twin, for
E3 the highest-ranked top-3 passage that is gold for an earlier turn, otherwise the highest-ranked
non-gold passage; the gold passage shown is the twin (E2) or the first gold passage by id.
"""
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ranking import dump  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_table6", ROOT / "analysis" / "check_table6.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)

FIRST_PICKS = {"duplicate_text_miss": 7, "vocabulary_gap": 54, "plausible_unjudged": 42}
FIRST_DEMO_DRIFT = "drones|ex_2662_turn_4"


def snip(t, n=320):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


def shown(x, code):
    """(rank, system passage, gold passage) shown for a turn, by the rules in the docstring."""
    if code == "E2":
        return ct.e2_pairs(x)[0]
    if code == "E3":
        r, d = ct.e3_passages(x)[0]
        return r, d, sorted(x["gold"])[0]
    if code is None:
        return 1, x["top10"][0], x["top10"][0]
    r = next(i for i, d in enumerate(x["top10"], 1) if d not in x["gold"])
    return r, x["top10"][r - 1], sorted(x["gold"])[0]


def build(T, key, qid, how):
    x = T.turn(qid)
    code = ct.CODE[key]
    try:
        r, d, g = shown(x, code)
    except (IndexError, StopIteration):
        return None
    row, docs, gold = x["row"], x["docs"], x["gold"]
    h = row["history"] if row["turn_id"] > 1 else ""
    s7, s2 = T.s7[qid], T.s2[qid]
    return {"qid": qid, "how": how, "domain": x["domain"], "raw_qid": x["raw"], "turn": row["turn_id"],
            "question": row["query"],
            "history_tail": snip(h[-500:], 500) if h and not h.startswith("No previous") else "",
            "novelty": s7["novelty"], "ndcg10": {"S7_drift_pr_seed42": s7["ndcg10"], "S2_bm25_history": s2["ndcg10"]},
            "category": code, "automatic_primary": (T.failures.get(qid) or {}).get("primary"),
            "shown_system": {"id": d, "rank": r, "gold": d in gold, "text": snip(docs[d])},
            "shown_gold": {"id": g, "text": snip(docs[g])},
            "gold": [{"id": gg, "text": snip(docs[gg])} for gg in sorted(gold)],
            "drift_pr_top3": [{"id": dd, "gold": dd in gold, "text": snip(docs[dd])} for dd in x["top10"][:3]],
            "drift_pr_first_gold_rank": next((i for i, dd in enumerate(x["top10"], 1) if dd in gold), None),
            **({"e5_overlap": ct.e5_overlap(x), "e5_threshold": T.e5_threshold} if code == "E5" else {}),
            **({"earlier_turns_with_shown_passage": sorted(t for t, g in x["earlier"].items() if d in g)}
               if code == "E3" else {})}


def pick(T, key, first, pool, what):
    """Keep `first` if it meets the rule, else the first turn of `pool` (sorted ids) that does."""
    e = build(T, key, first, what)
    bad = ct.check(T, key, e) if e else ["no passage meets the rule"]
    if not bad or ct.CODE[key] == "E6":
        return e
    for q in sorted(pool):
        e2 = build(T, key, q, f"replaces {first} ({'; '.join(bad)}): first turn in sorted id order "
                              f"with primary category {ct.CODE[key]} that meets the rule")
        if e2 and not ct.check(T, key, e2):
            return e2
    raise SystemExit(f"no turn meets the rule for {key}")


def main():
    T = ct.Turns()
    cands = [q for q, m in T.s7.items() if m["domain"] in ct.DEMO_DOMAINS and m["turn"] > 1 and m["ndcg10"] >= 0.8]
    best = max(cands, key=lambda q: (T.s7[q]["ndcg10"] - T.s2[q]["ndcg10"], q))
    sample = {int(r["sample_id"]): r for r in csv.DictReader(open(ROOT / "analysis" / "manual_sample.csv", encoding="utf-8"))}
    ex = {"success": build(T, "success", best, "Drones/Politics, turn > 1, Drift-PR nDCG@10 >= 0.8, "
                                               "largest gain over BM25+history")}
    for key, sid in FIRST_PICKS.items():
        r = sample[sid]
        code = ct.CODE[key]
        what = (f"manual sample #{sid}; draft reading by the coding assistant, not checked by the team"
                if code == "E6" else f"manual sample #{sid}; meets the {code} rule")
        pool = [q for q, f in T.failures.items() if f["primary"] == code]
        ex[key] = pick(T, key, f"{r['domain']}|{r['qid']}", pool, what)
        if code == "E6":
            ex[key]["draft_label"], ex[key]["draft_reason"] = r["draft_label"], r["draft_reason"]
    pool = [q for q, f in T.failures.items() if f["primary"] == "E3" and f["domain"] in ct.DEMO_DOMAINS]
    ex["history_drift_demo"] = pick(T, "history_drift_demo", FIRST_DEMO_DRIFT, pool, "meets the E3 rule")
    # one history-drift case everywhere: the paper's row is the demo's case
    ex["history_drift"] = {**ex["history_drift_demo"],
                           "how": "same turn as the demo's history-drift case: " + ex["history_drift_demo"]["how"]}
    out = {"note": "E2, E3 and E5 rows meet their automatic rules (analysis/check_table6.py). The plausible-"
                   "unjudged row is a draft reading by the coding assistant, not checked by a team member.",
           "examples": ex}
    dump(ROOT / "results" / "errors" / "examples.json", out)
    for k, e in ex.items():
        print(f"{k:20s} {e['qid']:34s} S7 {e['ndcg10']['S7_drift_pr_seed42']:.3f}  shown rank {e['shown_system']['rank']}"
              f"  | {e['how'][:100]}")


if __name__ == "__main__":
    main()
