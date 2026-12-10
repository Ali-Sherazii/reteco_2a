"""Check every Table 6 row and demo case against its category's rule (analysis/error_rubric.md).

    python analysis/check_table6.py        # exit status 1 if any row fails

Each example in results/errors/examples.json names the passage shown for the system
(`shown_system`: id and rank in Drift-PR's seed-42 ranking) and the gold passage shown
(`shown_gold`). A row passes when its turn meets the category's rule, the failure tag computed by
scripts/error_analysis3.py has that category as its primary code, and the two shown passages
themselves exhibit the rule:

  E2 duplicate-text miss: the shown passage is in the top 10, is not gold, and has the same
     normalised text (lower-cased, whitespace-normalised) as the shown gold passage.
  E3 history drift: not a first turn; the turn's gold set is disjoint from the previous turn's;
     the shown passage is in the top 3, is not gold, and is gold for an earlier turn.
  E5 vocabulary gap: the largest number of distinct analysed terms that a gold passage shares
     with the question plus history is below the training 25th percentile; the shown gold
     passage is gold and the shown system passage is not.
  E6 plausible unjudged (manual only, no automatic rule): the turn fails and the shown passage is
     a non-gold top-3 passage; whether it answers the turn is a reader's judgement.
  Success: Drones or Politics, turn > 1, nDCG@10 >= 0.8, the largest gain over BM25 + history
     (ties by turn id), and the shown passage is the gold rank-1 passage.
All failure rows also need Drift-PR nDCG@10 below 0.5.
"""
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_documents, load_turns  # noqa: E402
from src.text_utils import analyze  # noqa: E402

DATA = ROOT / "work" / "reteco_data"
FAIL = 0.5
CODE = {"success": None, "history_drift": "E3", "history_drift_demo": "E3", "duplicate_text_miss": "E2",
        "vocabulary_gap": "E5", "plausible_unjudged": "E6", "demo_vocab_gap": "E5h"}   # E5h: E5 by human label


def human_labels():
    """The team's final label per labelled turn (agreed, or adjudicated where the labellers differed)."""
    import csv
    p = ROOT / "analysis" / "human_labels_30.csv"
    if not p.exists():
        return {}
    sample = {r["sample_id"]: r for r in csv.DictReader(open(ROOT / "analysis" / "manual_sample.csv", encoding="utf-8"))}
    adj_p = ROOT / "analysis" / "adjudication.csv"
    adj = {r["id"]: r["agreed_label"] for r in csv.DictReader(open(adj_p, encoding="utf-8"))} if adj_p.exists() else {}
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if not (r["labeller_1"] and r["labeller_2"]):
            continue
        final = r["labeller_1"] if r["labeller_1"] == r["labeller_2"] else adj.get(r["id"], "")
        s = sample[r["id"]]
        out[f"{s['domain']}|{s['qid']}"] = {"label": final, "sample_id": r["id"],
                                            "reasons": {1: (r["labeller_1"], r["reason_1"]), 2: (r["labeller_2"], r["reason_2"])}}
    return out
DEMO_DOMAINS = ("drones", "politics")


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def history(row):
    h = row["history"] if row["turn_id"] > 1 else ""
    return "" if h.strip().lower() in {"none", "no previous conversation."} else h


def per_turn(name, seed):
    s = json.loads((ROOT / "results" / "dev" / "systems" / f"{name}.json").read_text(encoding="utf-8"))
    return {m["qid"]: m for m in next(r for r in s["per_seed"] if r["seed"] == seed)["per_turn"]}


class Turns:
    """Dev turns, qrels, documents and the seed-42 Drift-PR ranking, loaded per domain."""

    def __init__(self):
        self.cache = {}
        self.s7, self.s2 = per_turn("S7_drift_pr", 42), per_turn("S2_bm25_history", 0)
        self.failures = {f["domain"] + "|" + f["raw_qid"]: f
                         for f in json.loads((ROOT / "results" / "errors" / "failures.json").read_text(encoding="utf-8"))}
        self.e5_threshold = json.loads((ROOT / "results" / "errors" / "summary.json").read_text(
            encoding="utf-8"))["e5_threshold_terms_train_p25"]
        self.human = human_labels()

    def domain(self, dom):
        if dom not in self.cache:
            docs = load_documents(DATA / "track2_recor" / dom / "documents.jsonl")[0]
            rows, qrels = load_turns(str(DATA), dom, "dev")
            run = {}
            for line in gzip.open(ROOT / "runs" / "dev" / "S7_drift_pr" / "seed42" / f"{dom}.trec.gz", "rt", encoding="utf-8"):
                q, _, d, r, _, _ = line.split()
                if int(r) <= 10:
                    run.setdefault(q, []).append((int(r), d))
            self.cache[dom] = (docs, {r["qid"]: r for r in rows}, qrels,
                               {q: [d for _, d in sorted(v)] for q, v in run.items()})
        return self.cache[dom]

    def turn(self, qid):
        dom, raw = qid.split("|", 1)
        docs, rows, qrels, run = self.domain(dom)
        row, gold = rows[qid], set(qrels[qid])
        conv, t = raw.rsplit("_turn_", 1)[0], row["turn_id"]
        earlier = {r["turn_id"]: set(qrels.get(k, {})) for k, r in rows.items()
                   if k.split("|", 1)[1].rsplit("_turn_", 1)[0] == conv and r["turn_id"] < t}
        return {"qid": qid, "domain": dom, "raw": raw, "row": row, "turn": t, "gold": gold, "earlier": earlier,
                "top10": run[raw], "docs": docs}


def e2_pairs(x):
    g = {norm(x["docs"][d]): d for d in x["gold"]}
    return [(r, d, g[norm(x["docs"][d])]) for r, d in enumerate(x["top10"], 1)
            if d not in x["gold"] and norm(x["docs"][d]) in g]


def e3_passages(x):
    prev = x["earlier"].get(x["turn"] - 1)
    if x["turn"] <= 1 or prev is None or (x["gold"] & prev):
        return []
    old = set().union(*x["earlier"].values()) if x["earlier"] else set()
    return [(r, d) for r, d in enumerate(x["top10"][:3], 1) if d not in x["gold"] and d in old]


def e5_overlap(x):
    qh = set(analyze(x["row"]["query"] + " " + history(x["row"])))
    return max(len(qh & set(analyze(x["docs"][g]))) for g in x["gold"])


def check(T, key, e):
    """Problems with one example (empty list = pass)."""
    code, qid = CODE[key], e["domain"] + "|" + e["raw_qid"]
    x = T.turn(qid)
    sys_id, rank, gold_id = e["shown_system"]["id"], e["shown_system"]["rank"], e["shown_gold"]["id"]
    bad = []
    if rank < 1 or rank > 10 or x["top10"][rank - 1] != sys_id:
        bad.append(f"shown passage {sys_id} is not at rank {rank}")
    if gold_id not in x["gold"]:
        bad.append(f"shown gold {gold_id} is not gold for the turn")
    nd = T.s7[qid]["ndcg10"]
    if code is None:
        cands = [q for q, m in T.s7.items() if m["domain"] in DEMO_DOMAINS and m["turn"] > 1 and m["ndcg10"] >= 0.8]
        best = max(cands, key=lambda q: (T.s7[q]["ndcg10"] - T.s2[q]["ndcg10"], q))
        if qid != best:
            bad.append(f"success rule picks {best}, not {qid}")
        if rank != 1 or sys_id not in x["gold"]:
            bad.append("success row should show the gold rank-1 passage")
        return bad
    if nd >= FAIL:
        bad.append(f"nDCG@10 {nd:.3f} is not a failure")
    if code not in ("E6", "E5h"):
        f = T.failures.get(qid)
        if f is None or f["primary"] != code:
            bad.append(f"primary automatic category is {f and f['primary']}, not {code}")
    if code in ("E6", "E5h"):
        want = code[:2]
        h = T.human.get(qid)
        if T.human and (h is None or h["label"] != want):
            bad.append(f"the team's label is {h and h['label']}, not {want}")
    if sys_id in x["gold"]:
        bad.append("shown system passage is gold")
    if code == "E2":
        if (rank, sys_id, gold_id) not in e2_pairs(x):
            bad.append("shown passage is not a non-gold top-10 duplicate of the shown gold passage")
    elif code == "E3":
        if (rank, sys_id) not in e3_passages(x):
            bad.append("shown passage is not a non-gold top-3 passage that is gold for an earlier turn, "
                       "or the gold set is not disjoint from the previous turn's")
    elif code == "E5":
        o = e5_overlap(x)
        if not o < T.e5_threshold:
            bad.append(f"gold overlap {o} is not below the threshold {T.e5_threshold}")
    elif code == "E6":
        if rank > 3:
            bad.append("shown passage is not in the top 3")
    return bad


def main():
    ex = json.loads((ROOT / "results" / "errors" / "examples.json").read_text(encoding="utf-8"))["examples"]
    T = Turns()
    failed = 0
    for key, e in ex.items():
        bad = check(T, key, e)
        failed += bool(bad)
        note = (" (manual category: checked against the team's label and the necessary conditions)"
                if CODE[key] in ("E6", "E5h") else "")
        print(f"{'FAIL' if bad else 'pass'}  {key:20s} {e['domain']}|{e['raw_qid']}{note}")
        for b in bad:
            print(f"      - {b}")
    print(f"{len(ex) - failed} of {len(ex)} rows pass")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
