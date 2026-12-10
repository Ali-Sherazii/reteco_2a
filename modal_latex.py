"""Compile the paper and the slides with TeX Live on Modal (no local TeX needed).

    modal run modal_latex.py                 # paper, slides (presenting), handout and notes
    modal run modal_latex.py --target paper

The project folders are sent as a tarball; PDFs and logs come back to the same folders.
latexmk runs pdflatex (paper) or xelatex (slides, Fira Sans from slides/fonts/) until references
are stable.
"""
import io
import os
import tarfile

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = modal.Image.debian_slim(python_version="3.11").apt_install(
    "latexmk", "texlive-latex-recommended", "texlive-latex-extra", "texlive-fonts-recommended",
    "texlive-science", "texlive-pictures", "texlive-xetex", "lmodern", "cm-super")
app = modal.App("reteco-2a-latex", image=image)
FOLDERS = ["paper", "slides", "tables", "figures"]
TARGETS = {"paper": ("paper", "main.tex"), "slides": ("slides", "slides.tex"),
           "handout": ("slides", "slides_handout.tex"), "notes": ("slides", "slides_notes.tex")}


@app.function(cpu=2, memory=4096, timeout=900)
def build(tarball: bytes, targets: list) -> dict:
    import subprocess
    import tempfile
    root = tempfile.mkdtemp()
    tarfile.open(fileobj=io.BytesIO(tarball)).extractall(root)
    out = {}
    for t in targets:
        d, main = TARGETS[t]
        cwd = os.path.join(root, d)
        if not os.path.exists(os.path.join(cwd, main)):
            continue
        engine = "-xelatex" if d == "slides" else "-pdf"
        r = subprocess.run(["latexmk", engine, "-interaction=nonstopmode", "-halt-on-error", main],
                           cwd=cwd, capture_output=True, text=True)
        stem = main[:-4]
        log = open(os.path.join(cwd, stem + ".log"), encoding="latin-1").read() if os.path.exists(os.path.join(cwd, stem + ".log")) else r.stdout
        blg = os.path.join(cwd, stem + ".blg")
        pdf = os.path.join(cwd, stem + ".pdf")
        out[t] = {"returncode": r.returncode, "log": log, "stdout": r.stdout[-4000:],
                  "blg": open(blg, encoding="latin-1").read() if os.path.exists(blg) else "",
                  "pdf": open(pdf, "rb").read() if os.path.exists(pdf) and r.returncode == 0 else None}
    return out


@app.function(cpu=2, memory=4096, timeout=900)
def build_zip(zipbytes: bytes) -> dict:
    """Compile an Overleaf zip exactly as uploaded (main.tex at its root)."""
    import subprocess
    import tempfile
    import zipfile
    root = tempfile.mkdtemp()
    zipfile.ZipFile(io.BytesIO(zipbytes)).extractall(root)
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=root, capture_output=True, text=True)
    log = open(os.path.join(root, "main.log"), encoding="latin-1").read()
    return {"returncode": r.returncode, "warnings": [l for l in log.splitlines() if "Warning" in l or "Overfull" in l],
            "pages": log.count("[") and None}


def keep(ti):
    """Send sources, figure PDFs and fonts; leave out build outputs (top-level PDFs, aux, logs)."""
    parts = ti.name.split("/")
    if ti.name.endswith((".aux", ".log", ".nav", ".snm", ".toc", ".out", ".vrb", ".fls", ".fdb_latexmk", ".xdv")):
        return None
    if ti.name.endswith(".pdf") and len(parts) == 2 and parts[0] in ("paper", "slides"):
        return None
    return ti


@app.local_entrypoint()
def main(target: str = "paper,slides,handout,notes", zip: str = ""):
    if zip:
        r = build_zip.remote(open(zip, "rb").read())
        print(f"{zip}: returncode {r['returncode']}, {len(r['warnings'])} warning lines")
        for l in r["warnings"][:20]:
            print("   ", l[:160])
        return
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in FOLDERS:
            p = os.path.join(HERE, f)
            if os.path.isdir(p):
                tf.add(p, arcname=f, filter=keep)
    res = build.remote(buf.getvalue(), target.split(","))
    for t, r in res.items():
        d, mainf = TARGETS[t]
        stem = mainf[:-4]
        with open(os.path.join(HERE, d, stem + ".log"), "w", encoding="utf-8") as fh:
            fh.write(r["log"])
        if r["pdf"]:
            with open(os.path.join(HERE, d, stem + ".pdf"), "wb") as fh:
                fh.write(r["pdf"])
        warn = [l for l in r["log"].splitlines() if "Warning" in l or "undefined" in l.lower() or "Overfull" in l]
        print(f"{t}: returncode {r['returncode']}, pdf {'written' if r['pdf'] else 'MISSING'}, {len(warn)} warning lines")
        for l in warn[:25]:
            print("   ", l[:160])
        if r["returncode"] != 0:
            print(r["stdout"][-2500:])
