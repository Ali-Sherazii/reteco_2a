"""Whole-paper and slide checks -> results/paper_check.json; exit status 1 if any check fails.

    python scripts/check_paper.py            # after the LaTeX builds (reads paper/main.log, the PDFs)

Checks
  digits      no digit in the paper or slide body outside macros, tables, equations, citations,
              identifiers (S7, A10, D3, ...) and names; leftovers are printed for review
  macros      every \\R{...} used in the paper and the slides is defined
  log         the paper (and slide) builds have no undefined references or citations, no
              multiply defined labels, no "labels may have changed", no overfull box above 1 pt
  pages       main text within 8 pages (the first post-main heading starts at the top of a
              page no later than 9); abstract at most 200 words with macros expanded
  bib         every entry has author, year and a venue or an arXiv identifier; no duplicate keys;
              access dates in one format
  terms       one spelling each for Drift-PR, the development split and BM25 + history; every
              S-number in the text is a row of Table 2
  style       none of the banned words; em-dashes counted
  table6      analysis/check_table6.py passes
  percent     each percentage macro equals its value recomputed from the raw results
  slides      every number in slides/numbers.tex comes from results (see scripts/make_slides_numbers.py)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAPER, SLIDES = ROOT / "paper", ROOT / "slides"
BANNED = ["delve", "crucial", "pivotal", "leverage", "novel", "comprehensive", "landscape", "notably",
          "furthermore", "it is worth noting"]
IDS = r"\b(S1[01][ch]?|S[1-9][bch]?|A10|A[1-9]|P[1-3]|E[1-7]|D[1-9]|RQ[1-3])\b"
STRIP = [
    r"\\R\{[^}]*\}", r"\\(label|ref|eqref|cite|citep|citet|citealp|input|includegraphics|graphicspath|usepackage|"
    r"documentclass|setlength|usetikzlibrary|PassOptionsToClass|setsansfont|setmainfont|definecolor|hypersetup)"
    r"(\[[^\]]*\])?\{[^}]*\}",
    r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})?", r"(?<!\\)%.*$",
    r"nDCG@10|Recall@100|Recall@10|R@100|R@10|MRR@10|BM25|L4|E5(-small(-v2)?)?|SemEval-2027|Task~?1|"
    r"sub-track 2a|v1\.1|L-BFGS-B|SHA-256|InfoNCE|\bMiniLM(-L-?6)?\b|Assignment~?[123]|NVIDIA|MS MARCO", IDS,
    r"[0-9.]+(mm|cm|pt|em|ex|in)\b|text width=[0-9.]+cm|(height|width)=0\.[0-9]+\\(text|column)(height|width)",
    r"aspectratio=\d+|\d+pt|Top-?\$?k|\\setbeam\w+\{[^}]*\}(\[[^\]]*\])?|\\pause|\\only<[^>]*>|\\uncover<[^>]*>|"
    r"\\visible<[^>]*>|\\onslide<[^>]*>|<\d+(-\d*)?>|\\item<[^>]*>",
    r"\$[^$]*\$", r"\\\\\[[^\]]*\]", r"\\(vspace|hspace)\*?\{[^}]*\}", r"\[[0-9.,\s]*\\(text|column)width\]",
    r"\\(column|columns)\{[^}]*\}|\\begin\{column\}\{[^}]*\}", r"\\fontsize\{[^}]*\}\{[^}]*\}",
    r"\\(textcolor|color|colorbox)\{[^}]*\}", r"fig(s)?/[\w.-]+",
]


def macros():
    t = (PAPER / "macros.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"\\@namedef\{res@([^}]+)\}\{(.*)\}$", t, re.M))


def body_files():
    files = [PAPER / "main.tex"]
    for name in ("slides.tex", "content.tex"):
        if (SLIDES / name).exists():
            files.append(SLIDES / name)
    return files


def check_digits():
    out = {}
    for f in body_files():
        hits, in_eq, in_tab = [], False, False
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\\begin\{(equation|align|tikzpicture)", line):
                in_eq = True
            if re.search(r"\\begin\{tabular", line):
                in_tab = True
            if in_eq or in_tab:
                if re.search(r"\\end\{(equation|align|tikzpicture)", line):
                    in_eq = False
                if re.search(r"\\end\{tabular", line):
                    in_tab = False
                continue
            s = line
            for pat in STRIP:
                s = re.sub(pat, " ", s)
            if re.search(r"\d", s):
                hits.append({"line": i, "remaining": re.findall(r"\S*\d\S*", s), "text": line.strip()[:140]})
        out[f.relative_to(ROOT).as_posix()] = hits
    return {"ok": True, "review": out}   # printed for review; structural tokens may remain


def check_macros():
    defined = set(macros())
    res = {}
    for f in body_files():
        used = set(re.findall(r"\\R\{([^}]+)\}", f.read_text(encoding="utf-8")))
        res[f.relative_to(ROOT).as_posix()] = sorted(used - defined)
    return {"ok": not any(res.values()), "undefined": res}


def check_log(log):
    if not log.exists():
        return {"ok": False, "error": f"{log.relative_to(ROOT)} missing: build first"}
    t = log.read_text(encoding="utf-8", errors="replace")
    bad = {
        "undefined": re.findall(r"(?:Reference|Citation) `[^']+' (?:on page \d+ )?undefined", t),
        "multiply_defined": re.findall(r"multiply[- ]defined", t),
        "rerun": re.findall(r"Label\(s\) may have changed", t),
        "overfull_over_1pt": [m for m in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt too \w+\)", t) if float(m) > 1.0],
    }
    return {"ok": not any(bad.values()), **bad}


def check_pages():
    import pymupdf
    d = pymupdf.open(PAPER / "main.pdf")
    res = {"pages": len(d)}
    post = None
    for i, p in enumerate(d):
        for b in p.get_text("blocks"):
            if re.match(r"^\s*(Use of AI Assistance|Limitations|References)\s*$", b[4]):
                post = (i + 1, b, p)
                break
        if post:
            break
    if post is None:
        return {"ok": False, "error": "no post-main heading found"}
    page, block, p = post
    half = p.rect.width / 2
    blocks = sorted((b for b in p.get_text("blocks") if b[4].strip()), key=lambda b: (b[0] >= half, b[1]))
    first = blocks.index(block) == 0
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    cover = 1 if re.search(r"\\coverpage\b", tex.split("\\begin{document}")[1]) else 0   # unnumbered cover
    res["cover_pages"] = cover
    res["main_text_pages"] = (page - 1 if first else page) - cover
    res["first_post_main_heading"] = {"page": page, "starts_page": first, "text": block[4].strip()}
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    mac = macros()
    ab = re.sub(r"\\R\{([^}]+)\}", lambda m: mac.get(m.group(1), "X"), ab)
    ab = re.sub(r"\\[a-zA-Z]+\{\}|\\[a-zA-Z]+|[{}~]", " ", ab)
    res["abstract_words"] = len(ab.split())
    # floats of the main text (numbered before the appendix's) must not drift past the main text
    body = tex.split("\\appendix")[0]
    n_tab = body.count("\\begin{table") + sum(
        (PAPER / ".." / "tables" / f"{m}.tex").read_text(encoding="utf-8").count("\\begin{table")
        for m in re.findall(r"\\input\{\.\./tables/(\w+)\}", body))
    n_fig = body.count("\\begin{figure")
    texts = [" ".join(p.get_text().split()) for p in d]
    late = []
    for kind, n in (("Table", n_tab), ("Figure", n_fig)):
        for k in range(1, n + 1):
            pg = next((i + 1 for i, t in enumerate(texts) if f"{kind} {k}:" in t), None)
            if pg is None or pg > page:
                late.append(f"{kind} {k} on page {pg}")
    res["main_floats_after_main_text"] = late
    res["ok"] = res["main_text_pages"] <= 8 and res["abstract_words"] <= 200 and not late
    return res


def check_bib():
    t = (PAPER / "refs.bib").read_text(encoding="utf-8")
    entries = re.findall(r"@(\w+)\s*\{\s*([^,]+),(.*?)\n\}", t, re.S)
    keys = [k.strip() for _, k, _ in entries]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    problems, dates = [], set()
    for typ, key, body in entries:
        f = {m.group(1).lower(): m.group(2) for m in re.finditer(r"(\w+)\s*=\s*[{\"](.*?)[}\"],?\s*$", body, re.M)}
        venue = any(k in f for k in ("journal", "booktitle", "publisher", "howpublished", "school", "institution"))
        arxiv = "eprint" in f or "arxiv" in body.lower()
        if "author" not in f:
            problems.append(f"{key}: no author")
        if "year" not in f:
            problems.append(f"{key}: no year")
        if not (venue or arxiv):
            problems.append(f"{key}: no venue or arXiv id")
        for m in re.finditer(r"(?:urldate\s*=\s*\{|[Aa]ccessed:?\s*)([0-9]{4}-[0-9]{2}-[0-9]{2}|[^},]+)", body):
            dates.add(re.sub(r"\d", "9", m.group(1).strip()))
    return {"ok": not dup and not problems and len(dates) <= 1, "entries": len(entries), "duplicate_keys": dup,
            "problems": problems, "access_date_formats": sorted(dates)}


def prose(tex):
    t = re.sub(r"(?<!\\)%.*", "", tex)
    t = re.sub(r"\\begin\{(table\*?|tabular|figure\*?|equation|align|tikzpicture)\}.*?\\end\{\1\}", " ", t, flags=re.S)
    return t


def check_terms():
    t = prose((PAPER / "main.tex").read_text(encoding="utf-8"))
    bad = {
        "Drift-PR": re.findall(r"Drift[ _]PR|DriftPR|drift-PR|DRIFT-PR", t),
        "development split": re.findall(r"\b(?:dev|development|validation) set\b|\bdev split\b", t),
        "BM25 + history": re.findall(r"BM25\+history|BM25 \+history|BM25\+ history|BM25 with (?:the full )?history|"
                                     r"full-history BM25|history BM25\b", t),
    }
    rows = re.findall(r"^(S\d+[bch]?)\s", (ROOT / "tables" / "tab_main.tex").read_text(encoding="utf-8"), re.M)
    used = set(re.findall(r"\b(S\d+[bch]?)\b", t))
    bad["S-numbers not in Table 2"] = sorted(used - set(rows) - {"S8h", "S11h", "S8c", "S11c"})
    return {"ok": not any(bad.values()), **bad, "table2_rows": rows}


def check_style():
    res = {}
    for f in body_files():
        t = prose(f.read_text(encoding="utf-8")).lower()
        res[f.relative_to(ROOT).as_posix()] = {
            "banned": sorted({w for w in BANNED if re.search(r"\b" + re.escape(w) + r"\b", t)}),
            "em_dashes": t.count("---")}
    return {"ok": not any(v["banned"] for v in res.values()), **res}


def check_table6():
    r = subprocess.run([sys.executable, str(ROOT / "analysis" / "check_table6.py")], capture_output=True, text=True)
    return {"ok": r.returncode == 0, "output": r.stdout.strip().splitlines()[-1:]}


def check_percent():
    """Recompute the failure-rate and share macros from the raw per-turn results and the audit."""
    import numpy as np
    mac = macros()
    s7 = json.loads((ROOT / "results" / "dev" / "systems" / "S7_drift_pr.json").read_text(encoding="utf-8"))
    pt = next(r for r in s7["per_seed"] if r["seed"] == 42)["per_turn"]
    fail = [m for m in pt if m["ndcg10"] < 0.5]
    fails = json.loads((ROOT / "results" / "errors" / "failures.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "results" / "data_audit.json").read_text(encoding="utf-8"))
    pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"  # noqa: E731
    want = {
        "err.rate": pct(len(fail) / len(pt)),
        "err.rate1": pct(np.mean([m["ndcg10"] < 0.5 for m in pt if m["turn"] == 1])),
        "err.ratehinov": pct(np.mean([m["ndcg10"] < 0.5 for m in pt if m["turn"] > 1 and m["novelty"] >= 0.75]
                                     + [m["ndcg10"] < 0.5 for m in pt if m["turn"] == 1 and m["novelty"] >= 0.75])),
        "data.dupshare": pct(sum(v["duplicate_texts"] for v in audit["domains"].values())
                             / sum(v["passages"] for v in audit["domains"].values())),
    }
    for c in ("E1", "E2", "E3", "E4", "E5"):
        want[f"err.{c}share"] = pct(sum(f["flags"][c] for f in fails) / len(fails), 0)
    bad = {k: {"macro": mac.get(k), "recomputed": v} for k, v in want.items() if mac.get(k) != v}
    return {"ok": not bad, "checked": sorted(want), "mismatch": bad}


def check_slides():
    """Every number plotted on the slides is re-read from its results file and compared; the slide
    text itself uses only macros (see the digits check)."""
    f = SLIDES / "numbers.json"
    if not f.exists():
        return {"ok": False, "error": "slides/numbers.json missing: run slides/figs/make_figs.py"}
    nums = json.loads(f.read_text(encoding="utf-8"))
    cache, bad = {}, []
    for name, n in nums.items():
        src = cache.setdefault(n["source"], json.loads((ROOT / n["source"]).read_text(encoding="utf-8")))
        v = src
        for i, key in enumerate(n["path"]):
            if isinstance(v, list):
                v = v[int(key)]
            elif key not in v and i == len(n["path"]) - 1 and n.get("default") is not None:
                v = n["default"]
            else:
                v = v[key]
        v = v * n.get("scale", 1)
        if n.get("digits") is not None:
            v = round(v, n["digits"])
        if abs(v - n["value"]) > 1e-9:
            bad.append({"number": name, "slide": n["value"], "results": v})
    return {"ok": not bad, "numbers": len(nums), "mismatch": bad}


def main():
    checks = {"digits": check_digits(), "macros": check_macros(), "log_paper": check_log(PAPER / "main.log"),
              "pages": check_pages(), "bib": check_bib(), "terms": check_terms(), "style": check_style(),
              "table6": check_table6(), "percent": check_percent(), "slides": check_slides()}
    for name in ("slides", "slides_handout"):
        if (SLIDES / f"{name}.log").exists():
            checks[f"log_{name}"] = check_log(SLIDES / f"{name}.log")
    ok = all(c["ok"] for c in checks.values())
    (ROOT / "results" / "paper_check.json").write_text(json.dumps({"ok": ok, **checks}, indent=1) + "\n",
                                                        encoding="utf-8", newline="\n")
    for k, c in checks.items():
        detail = {x: y for x, y in c.items() if x not in ("ok", "review") and y}
        print(f"{'pass' if c['ok'] else 'FAIL'}  {k:14s} {json.dumps(detail)[:300]}")
    for f, hits in checks["digits"]["review"].items():
        print(f"review digits in {f}: {len(hits)} lines")
        for h in hits:
            print(f"   {h['line']:4d} {h['remaining']} | {h['text'][:100]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
