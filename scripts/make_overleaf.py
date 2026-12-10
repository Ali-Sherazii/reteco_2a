"""Overleaf-ready zip of the paper -> dist/paper_overleaf.zip.

    python scripts/make_overleaf.py

Flattens the layout: main.tex at the root, tables/ and figures/ beside it (the repository keeps
them one level up and shares them with the slides). Upload the zip to Overleaf, keep main.tex as
the main document and compile with pdfLaTeX.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "dist" / "paper_overleaf.zip"
    out.parent.mkdir(exist_ok=True)
    main_tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    main_tex = main_tex.replace("\\input{../tables/", "\\input{tables/").replace("\\graphicspath{{../figures/}}", "\\graphicspath{{figures/}}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", main_tex)
        for f in ("macros.tex", "refs.bib", "acl.sty", "acl_natbib.bst"):
            z.write(ROOT / "paper" / f, f)
        for p in sorted((ROOT / "tables").glob("*.tex")):
            z.write(p, f"tables/{p.name}")
        for p in sorted((ROOT / "figures").glob("*.pdf")) + [ROOT / "figures" / "nust_logo.png"]:
            z.write(p, f"figures/{p.name}")
    print(out.relative_to(ROOT), out.stat().st_size, "bytes;", len(zipfile.ZipFile(out).namelist()), "files")


if __name__ == "__main__":
    main()
