"""Human error labels for the marked subset of analysis/manual_sample.csv (see DEVIATIONS.md D7).

  sheets  write two Excel workbooks to analysis/review/:
            member1_review.xlsx  Claude Code's draft labels pre-filled, for one member to correct;
            member2_blind.xlsx   the same turns without drafts or automatic tags, for a second
                                 member to label blind.
  import  read a filled workbook into the human1_* (member 1) or human2_* (member 2) columns.
  score   changes to the drafts, Cohen's kappa with a bootstrap interval, and the precision of
          the primary automatic tag -> results/errors/manual_agreement.json (read by make_tables).

Usage:
  python scripts/manual_review.py sheets
  python scripts/manual_review.py import --member 1 analysis/review/member1_review.xlsx
  python scripts/manual_review.py import --member 2 analysis/review/member2_blind.xlsx
  python scripts/manual_review.py score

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
SAMPLE = ROOT / "analysis" / "manual_sample.csv"
REVIEW = ROOT / "analysis" / "review"
NOTES = REVIEW / "claude_second_look.csv"
IMPORT_LOG = REVIEW / "import_log.json"
FAILURES = ROOT / "results" / "errors" / "failures.json"
OUT = ROOT / "results" / "errors" / "manual_agreement.json"
SHEET = {1: REVIEW / "member1_review.xlsx", 2: REVIEW / "member2_blind.xlsx"}

CODES = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
AUTO = ["E1", "E2", "E3", "E4", "E5"]   # codes with an automatic rule
NAMES = {"E1": "Retrieval miss", "E2": "Duplicate-text miss", "E3": "History drift",
         "E4": "Prior over-persistence", "E5": "Vocabulary or reasoning gap",
         "E6": "Plausible unjudged", "E7": "Other"}
# Reader-facing descriptions. The exact automatic rules are in analysis/error_rubric.md.
GUIDE = {
    "E1": "No gold passage reached the candidates (column 'Gold in candidates' says no).",
    "E2": "A top-10 passage has the same text as a gold passage but a different identifier.",
    "E3": "The question moves to a new sub-topic, and the top passages still serve an earlier turn.",
    "E4": "The question stays on the earlier topic, but passages carried over from the previous "
          "turn's ranking sit above the gold.",
    "E5": "The gold passage answers in different words, or only through a reasoning step the "
          "question does not state, so word matching cannot find it.",
    "E6": "A top-3 passage that is not marked gold answers the question about as well as the gold.",
    "E7": "None of the above. Say what happened in the reason.",
}
SEED, DRAWS, LEVEL = 13, 10_000, 0.95
SHUFFLE_SEED = 13   # sheet row order; the sample itself is ordered by stratum


# ----------------------------------------------------------------------------- shared helpers

def load_sample():
    with open(SAMPLE, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        return list(rd), rd.fieldnames


def save_sample(rows, cols):
    with open(SAMPLE, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def subset(rows):
    return [r for r in rows if r["in_human_subset"] == "1"]


def fingerprint(rows):
    """Hash of the label columns of the subset; make_tables checks the scores are current."""
    key = [[r["sample_id"], r["draft_label"], r["human1_label"], r["human2_label"]] for r in subset(rows)]
    return hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()


def kappa(a, b):
    """Cohen's kappa for two equal-length label lists; None when chance agreement is 1."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / n ** 2
    return None if pe >= 1 else (po - pe) / (1 - pe)


def kappa_boot(a, b):
    """Percentile bootstrap interval for kappa, resampling turns (seed 13, 10,000 draws)."""
    cats = {c: i for i, c in enumerate(CODES)}
    A, B = np.array([cats[x] for x in a]), np.array([cats[x] for x in b])
    idx = np.random.default_rng(SEED).integers(0, len(a), size=(DRAWS, len(a)))
    Ad, Bd = A[idx], B[idx]
    po = (Ad == Bd).mean(1)
    pe = sum((Ad == c).mean(1) * (Bd == c).mean(1) for c in range(len(CODES)))
    ok = pe < 1
    k = (po[ok] - pe[ok]) / (1 - pe[ok])
    lo, hi = np.percentile(k, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
    return {"ci": [round(float(lo), 4), round(float(hi), 4)], "draws": DRAWS, "seed": SEED,
            "undefined_draws": int((~ok).sum())}


def pair(a, b):
    k = kappa(a, b)
    out = {"n": len(a), "agree": sum(x == y for x, y in zip(a, b)),
           "kappa": None if k is None else round(k, 4)}
    if k is not None:
        out["bootstrap"] = kappa_boot(a, b)
    out["confusion"] = {x: dict(sorted(Counter(y for xx, y in zip(a, b) if xx == x).items()))
                        for x in sorted(set(a))}
    return out


def tag_precision(tags, ref, keep=None):
    """Precision of the primary automatic tag (E1-E5) against reference labels."""
    keep = keep or [True] * len(tags)
    per = {}
    for k in AUTO:
        sel = [r for t, r, m in zip(tags, ref, keep) if m and t == k]
        if sel:
            per[k] = {"tagged": len(sel), "correct": sum(r == k for r in sel)}
    return {"per_tag": per, "tagged": sum(v["tagged"] for v in per.values()),
            "correct": sum(v["correct"] for v in per.values())}


# ----------------------------------------------------------------------------- sheets

def cell_text(s):
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    return ILLEGAL_CHARACTERS_RE.sub("", s)


def sheet_rows():
    rows, _ = load_sample()
    sub = {r["sample_id"]: r for r in subset(rows)}
    fails = {(f["domain"], f["raw_qid"]): f for f in json.load(open(FAILURES, encoding="utf-8"))}
    notes = {}
    if NOTES.exists():
        notes = {r["sample_id"]: r["note"] for r in csv.DictReader(open(NOTES, encoding="utf-8"))}
    order = sorted(sub, key=int)
    random.Random(SHUFFLE_SEED).shuffle(order)
    out = []
    for sid in order:
        r = sub[sid]
        f = fails[(r["domain"], r["qid"])]
        in_cand = f["miss_type"] == "ranking"
        rank = f["first_gold_rank"]
        hist = r["history_tail"]
        if hist and not hist.startswith("Q:"):
            hist = "... " + hist
        top = r["top3_predictions"].split(" || ")
        out.append({
            "Sample ID": int(sid), "Domain": r["domain"], "Turn": int(r["turn"]),
            "Question": r["question"], "Conversation so far (end)": hist or "(first turn: no history)",
            "Gold passages": "\n\n".join(r["gold_passages"].split(" || ")),
            "System top 3 (gold marked)": "\n\n".join(f"{i}. {t}" for i, t in enumerate(top, 1)),
            "Gold in candidates": "yes" if in_cand else "no",
            "Best gold rank": (str(rank) if rank > 0 else "below 100") if in_cand else "none",
            "nDCG@10": float(r["ndcg10"]),
            "Claude draft label": r["draft_label"], "Claude draft reason": r["draft_reason"],
            "Claude second look": notes.get(sid, ""),
        })
    return out


INFO_COLS = [("Sample ID", 8), ("Domain", 14), ("Turn", 6), ("Question", 38),
             ("Conversation so far (end)", 46), ("Gold passages", 58), ("System top 3 (gold marked)", 66),
             ("Gold in candidates", 11), ("Best gold rank", 10), ("nDCG@10", 8)]
CLAUDE_COLS = [("Claude draft label", 10), ("Claude draft reason", 36), ("Claude second look", 36)]
EDIT_COLS = [("Your label", 10), ("Your reason", 44)]


def lines(text, width):
    n = 0
    for para in str(text).split("\n"):
        n += max(1, -(-len(para) // max(1, int(width * 1.15))))
    return n


def write_book(member, rows):
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    arial, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    title_font = Font(name="Arial", size=13, bold=True)
    fill = {k: PatternFill("solid", start_color=c, end_color=c) for k, c in
            {"head": "D9D9D9", "edit": "FFF2CC", "claude": "DDEBF7", "changed": "F8CBAD"}.items()}
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="top")

    review = member == 1
    cols = INFO_COLS + (CLAUDE_COLS if review else []) + EDIT_COLS
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lab = wb.create_sheet("Labels")

    # Labels tab
    for j, (name, width) in enumerate(cols, 1):
        c = lab.cell(row=1, column=j, value=name)
        c.font, c.border, c.alignment = bold, box, Alignment(wrap_text=True, vertical="center")
        c.fill = fill["edit"] if name in dict(EDIT_COLS) else fill["claude"] if name in dict(CLAUDE_COLS) else fill["head"]
        lab.column_dimensions[get_column_letter(j)].width = width
    lab.row_dimensions[1].height = 30
    for i, r in enumerate(rows, 2):
        vals = dict(r)
        vals["Your label"] = r["Claude draft label"] if review else None
        vals["Your reason"] = r["Claude draft reason"] if review else None
        height = 1
        for j, (name, width) in enumerate(cols, 1):
            v = vals[name]
            c = lab.cell(row=i, column=j, value=cell_text(v) if isinstance(v, str) else v)
            c.font, c.border, c.alignment = arial, box, wrap
            if name in dict(EDIT_COLS):
                c.fill = fill["edit"]
            elif name in dict(CLAUDE_COLS):
                c.fill = fill["claude"]
            if name == "nDCG@10":
                c.number_format = "0.000"
            height = max(height, lines(v or "", width))
        lab.row_dimensions[i].height = min(409, 13 * height + 6)
    last = len(rows) + 1
    colx = {name: get_column_letter(j) for j, (name, _) in enumerate(cols, 1)}
    lc = colx["Your label"]
    dv = DataValidation(type="list", formula1='"' + ",".join(CODES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Label", error="Choose one of E1 to E7.")
    lab.add_data_validation(dv)
    dv.add(f"{lc}2:{lc}{last}")
    lab[f"{lc}1"].comment = Comment("\n".join(f"{k} {NAMES[k]}" for k in CODES), "manual_review.py",
                                    width=220, height=140)
    if review:
        dc = colx["Claude draft label"]
        lab.conditional_formatting.add(f"{lc}2:{lc}{last}",
                                       FormulaRule(formula=[f"${lc}2<>${dc}2"], fill=fill["changed"]))
    lab.freeze_panes = "B2"

    # Instructions tab
    for col, width in zip("ABC", (8, 28, 100)):
        ins.column_dimensions[col].width = width
    title = "Error labels: reviewer sheet (member 1)" if review else "Error labels: blind sheet (member 2)"
    paras = [
        f"Each row of the Labels tab is one of {len(rows)} development turns where Drift-PR scored "
        "nDCG@10 below 0.5. Decide why the turn failed, choose one code from the table below and "
        "give a one-sentence reason.",
    ]
    if review:
        paras.append("Claude Code has filled in a draft label and reason for every row, in the yellow "
                     "columns 'Your label' and 'Your reason'. Change whatever you disagree with and leave "
                     "the rest. The blue columns keep Claude's original draft and a note from its second "
                     "reading, so the changes can be counted. A changed label turns orange.")
    else:
        paras.append("Label every row yourself. Until you have finished, please do not open the reviewer "
                     "sheet, analysis/manual_sample.csv, analysis/review/claude_second_look.csv or the "
                     "error section of the paper, so that your labels stay independent of Claude Code's "
                     "drafts and of the other member.")
    paras += [
        "Edit only the yellow cells. Choose the label from the drop-down list (E1 to E7).",
        "If two codes apply, choose the one that explains more of the failure and name the other in "
        "the reason. Refer to passages by their rank in 'System top 3', where gold passages are "
        "marked (GOLD).",
        "Column guide. 'Gold in candidates': whether any gold passage was among the (up to 200) "
        "candidates that Drift-PR re-ranked. 'Best gold rank': rank of the first gold passage in the "
        "final ranking, where 1 is the top ('below 100' if none is in the top 100, 'none' if no gold "
        "passage was a candidate). Passage texts are cut to their first few hundred characters.",
        "When you have finished, save the file under the same name and tell Claude Code, or run: "
        f"python scripts/manual_review.py import --member {member} analysis/review/{SHEET[member].name}",
    ]
    ins["A1"] = title
    ins["A1"].font = title_font
    r = 3
    for p in paras:
        ins.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3)
        c = ins.cell(row=r, column=1, value=p)
        c.font, c.alignment = arial, wrap
        ins.row_dimensions[r].height = 13 * lines(p, 136) + 6
        r += 1
    r += 1
    for j, h in enumerate(("Code", "Category", "How to recognise it"), 1):
        c = ins.cell(row=r, column=j, value=h)
        c.font, c.fill, c.border = bold, fill["head"], box
    for k in CODES:
        r += 1
        for j, v in enumerate((k, NAMES[k], GUIDE[k]), 1):
            c = ins.cell(row=r, column=j, value=v)
            c.font, c.border, c.alignment = arial, box, wrap
        ins.row_dimensions[r].height = 13 * lines(GUIDE[k], 100) + 6
    r += 2
    ins.cell(row=r, column=1, value="Example of the expected format (invented, not one of these turns)").font = bold
    for j, h in enumerate(("Your label", "", "Your reason"), 1):
        c = ins.cell(row=r + 1, column=j, value=h or None)
        c.font, c.fill = bold, fill["head"]
    ex = ("The question moves on to watering frequency, but ranks 1 to 3 are the previous turn's "
          "passages on soil type; the gold passage ranks 18th.")
    for j, v in ((1, "E3"), (3, ex)):
        c = ins.cell(row=r + 2, column=j, value=v)
        c.font, c.fill, c.alignment = arial, fill["edit"], wrap
    ins.row_dimensions[r + 2].height = 13 * lines(ex, 100) + 6
    r += 4
    legend = [("head", "Grey: facts about the turn (do not edit)."),
              ("edit", "Yellow: your label and reason (edit these).")]
    if review:
        legend.append(("claude", "Blue: Claude Code's original draft and second-reading note (kept for counting changes)."))
    for key, text in legend:
        ins.cell(row=r, column=1).fill = fill[key]
        ins.cell(row=r, column=2, value=text).font = arial
        r += 1
    wb.active = 0
    REVIEW.mkdir(parents=True, exist_ok=True)
    wb.save(SHEET[member])


def cmd_sheets(args):
    rows = sheet_rows()
    for m in (1, 2):
        if SHEET[m].exists() and not args.force:
            sys.exit(f"{SHEET[m].relative_to(ROOT)} exists; it may hold labels. Use --force to overwrite.")
    for m in (1, 2):
        write_book(m, rows)
        print(f"wrote {SHEET[m].relative_to(ROOT)} ({len(rows)} rows)")


# ----------------------------------------------------------------------------- import

def cmd_import(args):
    from openpyxl import load_workbook

    m, path = args.member, Path(args.path).resolve()
    wb = load_workbook(path, read_only=True, data_only=True)
    if "Labels" not in wb.sheetnames:
        sys.exit("no 'Labels' tab in the workbook")
    it = wb["Labels"].iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(it)]
    for need in ("Sample ID", "Your label", "Your reason"):
        if need not in header:
            sys.exit(f"column '{need}' missing from the Labels tab")
    shows_drafts = "Claude draft label" in header
    if m == 1 and not shows_drafts:
        sys.exit("member 1 imports the reviewer sheet (member1_review.xlsx)")
    if m == 2 and shows_drafts:
        sys.exit("this sheet shows Claude's drafts; member 2 must label the blind sheet (member2_blind.xlsx)")
    ix = {h: header.index(h) for h in ("Sample ID", "Your label", "Your reason")}
    got, problems = {}, []
    for row in it:
        sid = row[ix["Sample ID"]]
        if sid is None or str(sid).strip() == "":
            continue
        sid = str(int(float(sid)))
        lab = str(row[ix["Your label"]] or "").strip().upper()
        why = " ".join(str(row[ix["Your reason"]] or "").split())
        if sid in got:
            problems.append(f"sample {sid} appears twice")
        if lab not in CODES:
            problems.append(f"sample {sid}: label '{lab}' is not one of E1-E7")
        got[sid] = (lab, why)
    rows, cols = load_sample()
    want = {r["sample_id"] for r in subset(rows)}
    problems += [f"sample {s} missing" for s in sorted(want - set(got), key=int)]
    problems += [f"sample {s} is not in the human subset" for s in sorted(set(got) - want, key=int)]
    if problems:
        sys.exit("not imported:\n  " + "\n  ".join(problems))
    empty = sorted((s for s, (_, w) in got.items() if not w), key=int)
    if empty:
        print(f"warning: {len(empty)} rows have no reason: {', '.join(empty)}")
    before = {r["sample_id"]: r[f"human{m}_label"] for r in rows}
    for r in rows:
        if r["sample_id"] in got:
            r[f"human{m}_label"], r[f"human{m}_reason"] = got[r["sample_id"]]
    save_sample(rows, cols)
    redone = sum(1 for s in got if before[s] and before[s] != got[s][0])
    log = json.load(open(IMPORT_LOG, encoding="utf-8")) if IMPORT_LOG.exists() else {}
    log[f"member{m}"] = {"file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "imported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "rows": len(got), "sheet_showed_drafts": shows_drafts}
    with open(IMPORT_LOG, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(log, fh, indent=1)
        fh.write("\n")
    msg = f"imported {len(got)} labels into human{m}_* of {SAMPLE.relative_to(ROOT)}"
    if m == 1:
        sub = {r["sample_id"]: r for r in subset(rows)}
        msg += f"; {sum(sub[s]['draft_label'] != got[s][0] for s in got)} differ from Claude's drafts"
    if redone:
        msg += f"; {redone} labels changed since the previous import"
    print(msg)


# ----------------------------------------------------------------------------- score

def cmd_score(args):
    rows, _ = load_sample()
    sub = subset(rows)
    draft = [r["draft_label"] for r in sub]
    tags = [r["auto_primary"] for r in sub]
    have = {}
    for m in (1, 2):
        filled = [bool(r[f"human{m}_label"]) for r in sub]
        if any(filled) and not all(filled):
            sys.exit(f"human{m}_label is only partly filled; re-import the member {m} sheet")
        have[m] = all(filled)
    lab = {m: [r[f"human{m}_label"] for r in sub] for m in (1, 2) if have[m]}
    state = {(False, False): "none", (True, False): "member1", (False, True): "member2",
             (True, True): "both"}[(have[1], have[2])]
    out = {"state": state, "subset_n": len(sub), "ci_level": LEVEL, "fingerprint": fingerprint(rows),
           "protocol": "member 1 reviews Claude Code's pre-filled drafts; member 2 labels blind "
                       "(no drafts, no automatic tags). See DEVIATIONS.md D7.",
           "counts": {"draft": dict(sorted(Counter(draft).items()))}}
    for m, L in lab.items():
        out["counts"][f"member{m}"] = dict(sorted(Counter(L).items()))
    if 1 in lab:
        ch = [{"sample_id": int(r["sample_id"]), "draft": d, "member1": h}
              for r, d, h in zip(sub, draft, lab[1]) if d != h]
        out["member1_changes"] = {"changed": len(ch), "rows": ch}
        out["draft_vs_member1"] = pair(draft, lab[1])        # anchored: an upper bound
    if 2 in lab:
        out["draft_vs_member2"] = pair(draft, lab[2])        # Claude against a blind reader
    if state == "both":
        out["member1_vs_member2"] = pair(lab[1], lab[2])
    ref = 2 if 2 in lab else 1 if 1 in lab else None
    prec = {"reference": None if ref is None else f"member{ref}"}
    for m, L in lab.items():
        prec[f"member{m}"] = tag_precision(tags, L)
    if state == "both":
        agree = [a == b for a, b in zip(lab[1], lab[2])]
        prec["agreed"] = {**tag_precision(tags, lab[1], agree), "rows": sum(agree)}
    out["tag_precision"] = prec
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(f"state {state}; wrote {OUT.relative_to(ROOT)}")
    for key in ("draft_vs_member1", "draft_vs_member2", "member1_vs_member2"):
        if key in out:
            p = out[key]
            print(f"  {key}: agree {p['agree']}/{p['n']}, kappa {p['kappa']}, CI {p.get('bootstrap', {}).get('ci')}")
    if ref is not None:
        t = prec[f"member{ref}"]
        print(f"  automatic tag precision vs member{ref}: {t['correct']}/{t['tagged']} {t['per_tag']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sheets")
    s.add_argument("--force", action="store_true", help="overwrite existing sheets")
    i = sp.add_parser("import")
    i.add_argument("--member", type=int, choices=(1, 2), required=True)
    i.add_argument("path")
    sp.add_parser("score")
    args = ap.parse_args()
    {"sheets": cmd_sheets, "import": cmd_import, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
