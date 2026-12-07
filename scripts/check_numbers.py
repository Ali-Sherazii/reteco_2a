"""Final consistency pass: find digits in the paper and slide sources that do not come from a macro.

    python scripts/check_numbers.py

Strips \\R{...} calls, labels, references, citations, file names, system/ablation/category IDs,
metric names and LaTeX lengths, then lists every remaining digit with its line. Each one must be
a structural token (an equation constant, a task name), never a result. Writes
results/number_audit.json.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "paper" / "main.tex", ROOT / "slides" / "content.tex"]
STRIP = [
    r"\\R\{[^}]*\}", r"\\(label|ref|eqref|cite|citep|citet|input|includegraphics|graphicspath|usepackage|documentclass|setlength|usetikzlibrary)(\[[^\]]*\])?\{[^}]*\}",
    r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", r"%.*$",
    r"\b(S1[01]?|S[1-9]b?|S8[ch]|S11[ch]|A10|A[1-9]|P[1-3]|E[1-7]|RQ[1-3])\b", r"nDCG@10|R@10|R@100|Recall@10|Recall@100|MRR@10",
    r"SemEval-2027|Task~?1|sub-track 2a|v1\.1|E5(-small(-v2)?)?|L-BFGS-B|SHA-256|InfoNCE|\bMiniLM(-L6)?\b|Assignment~?[123]",
    r"text width=[0-9.]+cm|[0-9.]+(mm|cm|pt|em|ex)\b|height=0\.[0-9]+\\textheight|width=0\.[0-9]+\\textwidth|0\.[0-9]+\\textwidth",
    r"aspectratio=169|11pt|Top-?\$?k", r"\\(setbeameroption|setbeamertemplate)\{[^}]*\}(\[[^\]]*\])?",
    r"\$[^$]*\$",   # inline math: equation constants such as 1 in max(1, |T|) or k_1
]


def main():
    report = {}
    for f in FILES:
        hits = []
        text = f.read_text(encoding="utf-8")
        in_eq = False
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(r"\\begin\{(equation|align)", line):
                in_eq = True
            if in_eq:
                if re.search(r"\\end\{(equation|align)", line):
                    in_eq = False
                continue
            s = line
            for pat in STRIP:
                s = re.sub(pat, " ", s)
            if re.search(r"\d", s):
                hits.append({"line": i, "remaining": re.findall(r"\S*\d\S*", s), "text": line.strip()[:160]})
        report[str(f.relative_to(ROOT)).replace("\\", "/")] = hits
    (ROOT / "results" / "number_audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    for f, hits in report.items():
        print(f"{f}: {len(hits)} lines with digits left")
        for h in hits:
            print(f"  {h['line']:4d} {h['remaining']}  | {h['text'][:110]}")


if __name__ == "__main__":
    main()
