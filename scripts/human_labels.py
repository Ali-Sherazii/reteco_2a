"""Human labels for 30 failing turns of the manual error sample (rubric: analysis/error_rubric.md;
instructions: analysis/LABELLING_INSTRUCTIONS.md; protocol: DEVIATIONS.md D7).

  sheets   draw 30 of the 60 sampled failures, stratified by source x primary automatic category
           (src/sampling.py, seed 13), and write analysis/human_labels_30.csv and .xlsx. The
           assistant's draft labels and the automatic tags are left out, so the labellers are not
           anchored by them.
  import   copy one labeller's labels from a filled workbook into the csv:
             python scripts/human_labels.py import --labeller 1 analysis/human_labels_30_ayesha.xlsx
  score    Cohen's kappa between the labellers (bootstrap interval over turns), each labeller's
           agreement with the drafts, and the precision of each automatic tag (E1-E5) against the
           human labels -> results/errors/human_agreement.json. Disagreements are listed in
           analysis/adjudication.md and analysis/adjudication.csv, whose agreed_label column the
           team fills in; agreed labels are never chosen by a script.

`sheets` and `import` need openpyxl; `score` needs only numpy.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sampling import stratified_subset  # noqa: E402

SAMPLE = ROOT / "analysis" / "manual_sample.csv"
CSV = ROOT / "analysis" / "human_labels_30.csv"
XLSX = ROOT / "analysis" / "human_labels_30.xlsx"
ADJ_MD = ROOT / "analysis" / "adjudication.md"
ADJ_CSV = ROOT / "analysis" / "adjudication.csv"
IMPORT_LOG = ROOT / "analysis" / "human_labels_import_log.json"
FAILURES = ROOT / "results" / "errors" / "failures.json"
OUT = ROOT / "results" / "errors" / "human_agreement.json"
DATA = ROOT / "work" / "reteco_data"

N, SEED = 30, 13
DRAWS, LEVEL = 10_000, 0.95
CODES = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
AUTO = ["E1", "E2", "E3", "E4", "E5"]
NAMES = {"E1": "Retrieval miss", "E2": "Duplicate-text miss", "E3": "History drift",
         "E4": "Prior over-persistence", "E5": "Vocabulary or reasoning gap",
         "E6": "Plausible unjudged", "E7": "Other"}
COLS = ["id", "domain", "turn", "question", "history_snippet", "gold_passages", "top3_predictions",
        "gold_in_candidates", "best_gold_rank", "labeller_1", "reason_1", "labeller_2", "reason_2"]
LABEL_COLS = ["labeller_1", "reason_1", "labeller_2", "reason_2"]


# ----------------------------------------------------------------------------- helpers

def read_csv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        return list(rd), rd.fieldnames


def write_csv(path, rows, cols):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def snip(t, n=400):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


def subset_ids(sample_rows):
    keys = [(r["source"], r["auto_primary"]) for r in sample_rows]
    return [sample_rows[i]["sample_id"] for i in stratified_subset(keys, N, SEED)]


def fingerprint():
    rows, _ = read_csv(CSV)
    adj = read_csv(ADJ_CSV)[0] if ADJ_CSV.exists() else []
    key = [[r["id"], r["labeller_1"], r["labeller_2"]] for r in rows] + [[a["id"], a["agreed_label"]] for a in adj]
    return hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / n ** 2
    return None if pe >= 1 else (po - pe) / (1 - pe)


def pair(a, b):
    """Agreement, kappa and a percentile bootstrap interval over turns (seed 13, 10,000 draws)."""
    k = kappa(a, b)
    out = {"n": len(a), "agree": sum(x == y for x, y in zip(a, b)), "kappa": None if k is None else round(k, 4)}
    if k is not None:
        cats = {c: i for i, c in enumerate(CODES)}
        A, B = np.array([cats[x] for x in a]), np.array([cats[x] for x in b])
        idx = np.random.default_rng(SEED).integers(0, len(a), size=(DRAWS, len(a)))
        Ad, Bd = A[idx], B[idx]
        po = (Ad == Bd).mean(1)
        pe = sum((Ad == c).mean(1) * (Bd == c).mean(1) for c in range(len(CODES)))
        ok = pe < 1
        ks = (po[ok] - pe[ok]) / (1 - pe[ok])
        lo, hi = np.percentile(ks, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
        out["bootstrap"] = {"ci": [round(float(lo), 4), round(float(hi), 4)], "draws": DRAWS, "seed": SEED,
                            "undefined_draws": int((~ok).sum())}
    out["confusion"] = {x: dict(sorted(Counter(y for xx, y in zip(a, b) if xx == x).items())) for x in sorted(set(a))}
    return out


def tag_precision(tags, ref):
    """For each automatic primary tag, the share of its turns whose human label is the same code."""
    per = {}
    for k in AUTO:
        sel = [r for t, r in zip(tags, ref) if t == k and r]
        if sel:
            per[k] = {"tagged": len(sel), "correct": sum(r == k for r in sel)}
    return {"per_tag": per, "tagged": sum(v["tagged"] for v in per.values()),
            "correct": sum(v["correct"] for v in per.values())}


# ----------------------------------------------------------------------------- sheets

def build_rows():
    sample, cols = read_csv(SAMPLE)
    chosen = set(subset_ids(sample))
    cols = [c for c in cols if not c.startswith("human")]   # human labels live in human_labels_30.csv
    for r in sample:   # keep the sample's marker in step with the draw
        r["in_human_subset"] = int(r["sample_id"] in chosen)
        for c in [c for c in r if c.startswith("human")]:
            del r[c]
    write_csv(SAMPLE, sample, cols)
    fails = {(f["domain"], f["raw_qid"]): f for f in json.load(open(FAILURES, encoding="utf-8"))}
    picked = [r for r in sample if r["sample_id"] in chosen]
    need = {}
    for r in picked:
        f = fails[(r["domain"], r["qid"])]
        need.setdefault(r["domain"], set()).update(f["gold"] + f["top10"][:3])
    texts = {}
    from src.data import domain_dir, load_corpus
    for dom, ids in need.items():
        doc_ids, doc_texts = load_corpus(domain_dir(str(DATA), 2, dom))
        texts[dom] = {d: t for d, t in zip(doc_ids, doc_texts) if d in ids}
    out = []
    for r in picked:
        f, tx = fails[(r["domain"], r["qid"])], texts[r["domain"]]
        in_cand = f["miss_type"] == "ranking"
        rank = f["first_gold_rank"]
        out.append({
            "id": r["sample_id"], "domain": r["domain"], "turn": r["turn"], "question": r["question"],
            "history_snippet": r["history_tail"],
            "gold_passages": " || ".join(f"[{g}] {snip(tx[g])}" for g in f["gold"]),
            "top3_predictions": " || ".join(f"{i}. [{d}]{' (GOLD)' if d in f['gold'] else ''} {snip(tx[d])}"
                                            for i, d in enumerate(f["top10"][:3], 1)),
            "gold_in_candidates": "yes" if in_cand else "no",
            "best_gold_rank": (str(rank) if rank > 0 else "below 100") if in_cand else "none",
            **{c: "" for c in LABEL_COLS}})
    random.Random(SEED).shuffle(out)   # hide the stratum order of the sample
    return out


def write_xlsx(rows):
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    arial, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    grey, yellow = (PatternFill("solid", start_color=c, end_color=c) for c in ("D9D9D9", "FFF2CC"))
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="top")
    widths = {"id": 6, "domain": 14, "turn": 5, "question": 36, "history_snippet": 46, "gold_passages": 58,
              "top3_predictions": 66, "gold_in_candidates": 10, "best_gold_rank": 9, "labeller_1": 10,
              "reason_1": 40, "labeller_2": 10, "reason_2": 40}
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    ws = wb.create_sheet("Labels")
    for j, c in enumerate(COLS, 1):
        cell = ws.cell(row=1, column=j, value=c)
        cell.font, cell.border, cell.fill = bold, box, yellow if c in LABEL_COLS else grey
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = widths[c]
    ws.row_dimensions[1].height = 28
    for i, r in enumerate(rows, 2):
        lines = 1
        for j, c in enumerate(COLS, 1):
            v = r[c]
            if c in ("gold_passages", "top3_predictions"):
                v = v.replace(" || ", "\n\n")
            if c in ("id", "turn"):
                v = int(v)
            cell = ws.cell(row=i, column=j, value=v if v != "" else None)
            cell.font, cell.border, cell.alignment = arial, box, wrap
            if c in LABEL_COLS:
                cell.fill = yellow
            if isinstance(v, str):
                lines = max(lines, sum(max(1, -(-len(p) // int(widths[c] * 1.15))) for p in v.split("\n")))
        ws.row_dimensions[i].height = min(409, 13 * lines + 6)
    last = len(rows) + 1
    dv = DataValidation(type="list", formula1='"' + ",".join(CODES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Label", error="Choose one of E1 to E7.")
    ws.add_data_validation(dv)
    for c in ("labeller_1", "labeller_2"):
        col = get_column_letter(COLS.index(c) + 1)
        dv.add(f"{col}2:{col}{last}")
        ws[f"{col}1"].comment = Comment("\n".join(f"{k} {NAMES[k]}" for k in CODES), "human_labels.py",
                                        width=220, height=140)
    ws.freeze_panes = "B2"

    ins.column_dimensions["A"].width = 8
    ins.column_dimensions["B"].width = 28
    ins.column_dimensions["C"].width = 100
    ins["A1"] = "Error labels for 30 failing turns"
    ins["A1"].font = Font(name="Arial", size=13, bold=True)
    paras = [
        "Read analysis/LABELLING_INSTRUCTIONS.md first: it has the codes, one example per code and the rules.",
        "Each labeller works on their own copy of this file (for example human_labels_30_<name>.xlsx) and "
        "fills only their own columns: labeller 1 fills labeller_1 and reason_1, labeller 2 fills "
        "labeller_2 and reason_2. Do not open the other person's copy or discuss the turns until both are done.",
        "Edit only the yellow cells. Choose the label from the drop-down list (E1 to E7) and write a "
        "one-sentence reason that names the passage rank you mean.",
        "Columns: gold_in_candidates says whether any gold passage was among the (up to 200) candidates "
        "that Drift-PR re-ranked; best_gold_rank is the rank of the first gold passage in the final "
        "ranking (1 is the top; 'below 100' if none is in the top 100; 'none' if no gold passage was a "
        "candidate). Gold passages in top3_predictions are marked (GOLD). Texts are cut to 400 characters.",
        "Example of the expected format (invented): label E3, reason 'The question moves on to watering "
        "frequency, but ranks 1 to 3 answer the previous turn about soil type; the gold passage ranks 18th.'",
        "When done, save and send the file back, or run: python scripts/human_labels.py import --labeller 1 <file>",
    ]
    for k, p in enumerate(paras, 3):
        ins.merge_cells(start_row=k, start_column=1, end_row=k, end_column=3)
        cell = ins.cell(row=k, column=1, value=p)
        cell.font, cell.alignment = arial, wrap
        ins.row_dimensions[k].height = 13 * (len(p) // 130 + 1) + 6
    r0 = len(paras) + 4
    for j, h in enumerate(("Code", "Category"), 1):
        c = ins.cell(row=r0, column=j, value=h)
        c.font, c.fill, c.border = bold, grey, box
    for k, code in enumerate(CODES, r0 + 1):
        for j, v in enumerate((code, NAMES[code]), 1):
            c = ins.cell(row=k, column=j, value=v)
            c.font, c.border = arial, box
    ins.cell(row=r0 + 9, column=1).fill = yellow
    ins.cell(row=r0 + 9, column=2, value="Yellow: cells to fill in. Grey headers: facts about the turn.").font = arial
    wb.active = 0
    wb.save(XLSX)


def cmd_sheets(args):
    if CSV.exists() and any(r[c] for r in read_csv(CSV)[0] for c in LABEL_COLS) and not args.force:
        sys.exit(f"{CSV.name} already holds labels; use --force to rebuild it")
    rows = build_rows()
    write_csv(CSV, rows, COLS)
    write_xlsx(rows)
    print(f"wrote {CSV.name} and {XLSX.name} ({len(rows)} turns)")


# ----------------------------------------------------------------------------- import

def cmd_import(args):
    k, path = args.labeller, Path(args.path).resolve()
    if path.suffix.lower() == ".csv":   # a filled copy of analysis/human_labels_30.csv
        with open(path, encoding="utf-8-sig", newline="") as fh:
            it = iter(list(csv.reader(fh)))
    else:
        from openpyxl import load_workbook
        it = load_workbook(path, read_only=True, data_only=True)["Labels"].iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(it)]
    lab_col, why_col = f"labeller_{k}", f"reason_{k}"
    for c in ("id", lab_col, why_col):
        if c not in header:
            sys.exit(f"column {c} missing from the Labels tab")
    got, problems = {}, []
    for row in it:
        rid = row[header.index("id")]
        if rid is None or str(rid).strip() == "":
            continue
        rid = str(int(float(rid)))
        lab = str(row[header.index(lab_col)] or "").strip().upper()
        why = " ".join(str(row[header.index(why_col)] or "").split())
        if rid in got:
            problems.append(f"id {rid} appears twice")
        if lab not in CODES:
            problems.append(f"id {rid}: label '{lab}' is not one of E1-E7")
        got[rid] = (lab, why)
    rows, cols = read_csv(CSV)
    want = {r["id"] for r in rows}
    problems += [f"id {i} missing" for i in sorted(want - set(got), key=int)]
    problems += [f"id {i} is not in the sheet" for i in sorted(set(got) - want, key=int)]
    if problems:
        sys.exit("not imported:\n  " + "\n  ".join(problems))
    for r in rows:
        r[lab_col], r[why_col] = got[r["id"]]
    write_csv(CSV, rows, cols)
    log = json.loads(IMPORT_LOG.read_text(encoding="utf-8")) if IMPORT_LOG.exists() else {}
    log[f"labeller_{k}"] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "imported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "rows": len(got), "empty_reasons": sum(1 for _, w in got.values() if not w)}
    IMPORT_LOG.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"imported {len(got)} labels for labeller {k}")


# ----------------------------------------------------------------------------- score

def write_adjudication(rows):
    old = {a["id"]: a for a in read_csv(ADJ_CSV)[0]} if ADJ_CSV.exists() else {}
    dis = [r for r in rows if r["labeller_1"] != r["labeller_2"]]
    adj = [{"id": r["id"], "labeller_1": r["labeller_1"], "labeller_2": r["labeller_2"],
            "agreed_label": old.get(r["id"], {}).get("agreed_label", ""), "note": old.get(r["id"], {}).get("note", "")}
           for r in sorted(dis, key=lambda r: int(r["id"]))]
    write_csv(ADJ_CSV, adj, ["id", "labeller_1", "labeller_2", "agreed_label", "note"])
    L = ["# Adjudication of the human error labels", "",
         f"The two labellers disagree on {len(dis)} of {len(rows)} turns. For each, the team decides the agreed",
         "label after discussing it and writes it in `analysis/adjudication.csv` (column `agreed_label`).",
         "No script or assistant chooses these labels. Then run `python scripts/human_labels.py score`.", ""]
    for r in sorted(dis, key=lambda r: int(r["id"])):
        L += [f"## Turn {r['id']} ({r['domain']}, turn {r['turn']})", "", f"**Question.** {r['question']}", "",
              f"- Labeller 1: **{r['labeller_1']}** ({NAMES[r['labeller_1']]}). {r['reason_1']}",
              f"- Labeller 2: **{r['labeller_2']}** ({NAMES[r['labeller_2']]}). {r['reason_2']}",
              f"- Agreed label: {old.get(r['id'], {}).get('agreed_label', '') or '(to be decided by the team)'}", ""]
    ADJ_MD.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return adj


def cmd_score(args):
    rows, _ = read_csv(CSV)
    sample = {r["sample_id"]: r for r in read_csv(SAMPLE)[0]}
    draft = [sample[r["id"]]["draft_label"] for r in rows]
    tags = [sample[r["id"]]["auto_primary"] for r in rows]
    have = {}
    for k in (1, 2):
        filled = [bool(r[f"labeller_{k}"]) for r in rows]
        if any(filled) and not all(filled):
            sys.exit(f"labeller_{k} is only partly filled; re-import that labeller's sheet")
        have[k] = all(filled)
    lab = {k: [r[f"labeller_{k}"] for r in rows] for k in (1, 2) if have[k]}
    state = {(False, False): "none", (True, False): "one", (False, True): "one", (True, True): "both"}[(have[1], have[2])]
    out = {"state": state, "n": len(rows), "ci_level": LEVEL, "fingerprint": None,
           "protocol": "two team members label the same 30 turns independently, without the assistant's drafts "
                       "or the automatic tags; disagreements are adjudicated by the team (DEVIATIONS.md D7)",
           "counts": {"draft": dict(sorted(Counter(draft).items()))}}
    for k, L in lab.items():
        out["counts"][f"labeller_{k}"] = dict(sorted(Counter(L).items()))
        out[f"draft_vs_labeller_{k}"] = pair(draft, L)
        out.setdefault("tag_precision", {})[f"labeller_{k}"] = tag_precision(tags, L)
    if state == "both":
        out["labeller_1_vs_labeller_2"] = pair(lab[1], lab[2])
        adj = write_adjudication(rows)
        agreed = {a["id"]: a["agreed_label"] for a in adj}
        final = [r["labeller_1"] if r["labeller_1"] == r["labeller_2"] else agreed.get(r["id"], "") for r in rows]
        bad = [x for x in final if x and x not in CODES]
        if bad:
            sys.exit(f"agreed labels must be E1-E7, found {bad}")
        out["adjudication"] = {"disagreements": len(adj), "decided": sum(1 for a in adj if a["agreed_label"]),
                               "complete": all(final)}
        if all(final):
            out["counts"]["agreed"] = dict(sorted(Counter(final).items()))
            out["tag_precision"]["agreed"] = tag_precision(tags, final)
            out["draft_vs_agreed"] = pair(draft, final)
    out["fingerprint"] = fingerprint()
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"state {state}; wrote {OUT.name}")
    for key in ("labeller_1_vs_labeller_2", "draft_vs_labeller_1", "draft_vs_labeller_2", "draft_vs_agreed"):
        if key in out:
            p = out[key]
            print(f"  {key}: agree {p['agree']}/{p['n']}, kappa {p['kappa']}, CI {p.get('bootstrap', {}).get('ci')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sheets")
    s.add_argument("--force", action="store_true")
    i = sp.add_parser("import")
    i.add_argument("--labeller", type=int, choices=(1, 2), required=True)
    i.add_argument("path")
    sp.add_parser("score")
    a = ap.parse_args()
    {"sheets": cmd_sheets, "import": cmd_import, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
