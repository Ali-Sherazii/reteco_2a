"""Build submission/ (git-ignored): the files to hand in, from the current commit.

    python scripts/make_submission.py --checklist   # refresh SUBMISSION_CHECKLIST.md (then commit)
    python scripts/make_submission.py               # build submission/ from a clean working tree

Run after the LaTeX builds (paper/main.pdf, slides/*.pdf), scripts/make_overleaf.py and the demo
screenshots. Page and slide numbers in the checklist are read from the built PDFs.
"""
import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
REPO_URL = "https://github.com/Ali-Sherazii/reteco_2a"
P = "RETECO2a_A3_"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def pages(pdf):
    return [" ".join(p.get_text().split()) for p in pymupdf.open(pdf)]


def find(texts, pattern, after=0):
    rx = re.compile(pattern)
    for i, t in enumerate(texts[after:], after + 1):
        if rx.search(t):
            return i
    raise SystemExit(f"not found in PDF: {pattern}")


def checklist():
    pp, sp = pages(ROOT / "paper" / "main.pdf"), pages(ROOT / "slides" / "slides_handout.pdf")
    if "Instructor:" in pp[0] and "Abstract" not in pp[0]:
        pp = pp[1:]   # unnumbered cover page: page numbers below are the printed ones
    ref_start = find(pp, r"References")
    cap = lambda kind, n: find(pp, rf"{kind} {n}:")  # noqa: E731
    sec = lambda title: find(pp, title)  # noqa: E731
    sl = lambda title: find(sp, re.escape(title))  # noqa: E731
    app = lambda letter, title: find(pp, rf"{letter} {title}", ref_start - 1)  # noqa: E731
    state = __import__("json").loads((ROOT / "results" / "errors" / "human_agreement.json").read_text(encoding="utf-8"))["state"]
    labels = {"none": "**Open:** the two team members' labels (analysis/human_labels_30.xlsx) are not in yet, "
                      "so the paper reports no agreement figure and treats the drafts as unverified.",
              "one": "**Open:** only one labeller's labels are in; the second is missing.",
              "both": "Human labels from two members, labelled independently and adjudicated by the team, with "
                      "Cohen's kappa (agreement in Table 16, p. " + str(cap('Table', 16)) + ")."}[state]
    rows = [
        ("Completed primary experiments",
         f"Paper Section 5 (p. {sec(r'5 Experimental Setup')}) and Table 2 (p. {cap('Table', 2)}): systems S1-S11, "
         "each scored on the development split once (`results/dev/scoring_log.json`); "
         f"slide {sl('Learned re-rankers land just above')}."),
        ("All comparison systems reported",
         f"Table 2 (p. {cap('Table', 2)}), per domain in Table 11 (p. {cap('Table', 11)}); "
         f"slide {sl('Experimental design')} lists them."),
        ("Ablations completed and interpreted",
         f"Table 4 (hypothesis vs outcome, p. {cap('Table', 4)}), Figure 3 (p. {cap('Figure', 3)}), Section 7 "
         f"(p. {sec(r'7 Ablation and Error Analysis')}); slide {sl('Ablations: only the answers')}."),
        ("Quantitative error analysis with representative examples",
         f"Categories fixed first (`analysis/error_rubric.md`); counts in Table 5 (p. {cap('Table', 5)}); "
         f"examples with question, prediction and gold in Table 6 (p. {cap('Table', 6)}), each row checked against "
         f"its rule (`analysis/check_table6.py`); slides {sl('Most failures are ranking errors')}-"
         f"{sl('What successes and failures look like')}. " + labels),
        ("Comparison with baselines and relevant work",
         f"Section 8 and Table 7 with direct / approximate / not comparable labels (p. {cap('Table', 7)}); "
         f"slide {sl('Comparison with published results')}."),
        ("Official and secondary metrics reported consistently",
         f"nDCG@10 (official) with Recall@10, Recall@100 and MRR@10 from one evaluator, which agrees with "
         f"pytrec_eval on every turn (Table 2, p. {cap('Table', 2)}; `results/verification.json`)."),
        ("Repeated-run or statistical reliability analysis where feasible",
         f"Three seeds with SD (Table 2), conversation bootstrap CIs (Table 3, p. {cap('Table', 3)}), Holm-corrected "
         f"ablation tests (Table 4), fold variation (Table 12, p. {cap('Table', 12)}), robustness by seed, source, turn, "
         f"novelty and metric (Figure 4, p. {cap('Figure', 4)}); slides {sl('A consistent but negligible gain')} and "
         f"{sl('P1 holds in every slice')}."),
        ("Clear findings, limitations, and threats to validity",
         f"Section 9 (p. {sec(r'9 Discussion and Limitations')}); slide {sl('Findings, limitations and next steps')}."),
        ("Paper-style LaTeX/Overleaf report",
         f"`{P}Paper.pdf` (cover page and {len(pp)} numbered pages, 8 of main text, sections as in the brief); `{P}Paper_Overleaf.zip` "
         "compiles as uploaded (tested by unzipping into an empty folder and building)."),
        ("Reproducibility package with code, configurations, and results",
         f"`{P}Code.zip` (README with execution order and runtimes, configs, splits, runs, linear checkpoints, "
         f"logs, scripts); Appendix B (p. {app('B', 'Reproducibility')}). Tested from a fresh clone: "
         "`scripts/verify.py` 8 of 8, generated macros and tables byte-identical."),
        ("Presentation slides",
         f"`{P}Slides.pdf` (handout, {len(sp)} slides), `{P}Slides_Presenting.pdf` (with builds), "
         f"`{P}Slides_Source.zip` (with speaker notes, PRESENTER_SCRIPT.md and QA_PREP.md)."),
        ("Working demo or recorded fallback",
         f"`demo/` in the code zip (saved checkpoint, CPU, no network: `demo/fallback/offline_check.json`); "
         f"screenshots in `{P}Demo_Fallback.zip`; slide {sl('Demo: from a conversation turn')}. **Open:** the screen "
         "recording, to be made by a team member (`demo/RECORDING.md`)."),
        ("Consistent references, tables, figures, and cross-references",
         "`scripts/check_paper.py` (`results/paper_check.json`): no undefined references or citations, no overfull "
         "box over 1 pt, every number a macro, every slide chart number re-read from `results/`, consistent terms."),
    ]
    L = ["# Assignment 3 submission checklist", "",
         "Each item of the brief's checklist with the file and page or slide that satisfies it. Page numbers are",
         f"the printed ones in `{P}Paper.pdf` (after its unnumbered cover page), slide numbers to `{P}Slides.pdf`. Generated by `scripts/make_submission.py`.", "",
         "| Brief's checklist item | Where | Status |", "|---|---|---|"]
    for item, where in rows:
        L.append(f"| {item} | {where} | {'open item' if '**Open:**' in where else 'done'} |")
    todo = ([] if state == "both" else
            ["Two team members label the 30 turns in `analysis/human_labels_30.xlsx` (about an hour each, "
             "`analysis/LABELLING_INSTRUCTIONS.md`); Claude Code then imports them, computes kappa and rewrites "
             "the affected sentences."])
    todo += ["A team member records the 90-second demo video (`demo/RECORDING.md`).",
             "The team rehearses with `slides/PRESENTER_SCRIPT.md` and `slides/QA_PREP.md`.",
             "Approve pushing branch `a3-final` and the tag `a3-submission` to GitHub."]
    L += ["", "## Still needs a person", ""] + [f"{i}. {t}" for i, t in enumerate(todo, 1)] + [""]
    text = "\n".join(L)
    (ROOT / "SUBMISSION_CHECKLIST.md").write_text(text, encoding="utf-8", newline="\n")
    return text


def zip_files(target, files, prefix):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f"{prefix}/{f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checklist", action="store_true", help="only refresh SUBMISSION_CHECKLIST.md")
    a = ap.parse_args()
    if a.checklist:
        checklist()
        print("wrote SUBMISSION_CHECKLIST.md")
        return
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("commit first: the hand-in files must match a commit")
    text = checklist()
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("SUBMISSION_CHECKLIST.md changed: commit it, then run again")
    commit, branch = git("rev-parse", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
    if SUB.exists():
        shutil.rmtree(SUB)
    SUB.mkdir()
    shutil.copy(ROOT / "paper" / "main.pdf", SUB / f"{P}Paper.pdf")
    shutil.copy(ROOT / "dist" / "paper_overleaf.zip", SUB / f"{P}Paper_Overleaf.zip")
    shutil.copy(ROOT / "slides" / "slides_handout.pdf", SUB / f"{P}Slides.pdf")
    shutil.copy(ROOT / "slides" / "slides.pdf", SUB / f"{P}Slides_Presenting.pdf")
    slide_files = [f for f in git("ls-files", "slides").splitlines()
                   if not re.fullmatch(r"slides/slides(_handout|_notes)?\.pdf", f)]
    zip_files(SUB / f"{P}Slides_Source.zip", slide_files, "RETECO2a_A3_Slides_Source")
    subprocess.run(["git", "archive", "--format=zip", "--prefix=reteco_2a/", "-o", str(SUB / f"{P}Code.zip"), "HEAD"],
                   cwd=ROOT, check=True)
    demo = [f for f in git("ls-files", "demo/fallback").splitlines()] + ["demo/README.md", "demo/RECORDING.md"]
    rec = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "demo" / "fallback").glob("*.mp4"))
    zip_files(SUB / f"{P}Demo_Fallback.zip", demo + rec, "RETECO2a_A3_Demo_Fallback")
    (SUB / "SUBMISSION_CHECKLIST.md").write_text(text, encoding="utf-8", newline="\n")
    recording = ("It also holds the screen recording." if rec else
                 "The screen recording is not in it yet: a team member records it with demo/RECORDING.md and adds "
                 "it as demo/fallback/demo_recording.mp4, then reruns scripts/make_submission.py.")
    readme = f"""RETECO sub-track 2a, Assignment 3: "Answers, Not Gates"
Ayesha Tariq (456571), Roshan Jalil (459766), Syed Ali Hassan Jaffri (463673), Muaz Waseem (475468)
NUST SEECS, LLMs course, instructor Dr. Mehwish Fatima.

Code: {REPO_URL}, branch {branch} (tag a3-submission once pushed), commit {commit}.
Every file below was built from that commit.

{P}Paper.pdf
The research paper (ACL format): 8 pages of main text, then references and appendices A-D.

{P}Paper_Overleaf.zip
The paper's LaTeX source with the generated tables, figures and macros. Upload it to Overleaf as a
new project and compile with pdfLaTeX; it builds as uploaded.

{P}Slides.pdf
The slides, one page per slide with everything visible (handout version, the one to read).

{P}Slides_Presenting.pdf
The same slides with click-by-click builds, for the talk itself (full-screen PDF viewer).

{P}Slides_Source.zip
The slides' Beamer source (compile with XeLaTeX; Fira Sans is bundled), the chart script, the
speaker notes, the presenter script and the Q&A preparation. The chart script reads results/
from the code zip.

{P}Code.zip
The reproducibility package: the repository at the commit above (code, configurations, fold
definitions, runs, per-turn metrics, linear checkpoints, logs and README with the execution order).
The RETECO data is not included; scripts/download_data.py fetches it at the pinned revision.

{P}Demo_Fallback.zip
Screenshots of the demo's three preloaded cases, the offline check and the recording script.
{recording}

SUBMISSION_CHECKLIST.md
Every item of the brief's checklist with the file and page or slide that satisfies it.
"""
    (SUB / "README.txt").write_text(readme, encoding="utf-8", newline="\r\n")
    total = 0
    for f in sorted(SUB.iterdir()):
        total += f.stat().st_size
        print(f"{f.stat().st_size / 1048576:8.2f} MB  {f.name}")
    print(f"{total / 1048576:8.2f} MB  total, commit {commit[:10]}")


if __name__ == "__main__":
    main()
