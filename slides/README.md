# Slides (with builds)

    python slides/figs/make_figs.py        # chart PDFs (build steps _1, _2, _3) and slides/numbers.json
    python scripts/make_tables.py          # slides/macros.tex: every number in the slide text
    latexmk -xelatex slides.tex            # presenting version: content appears click by click
    latexmk -xelatex slides_handout.tex    # handout: one page per slide, everything visible
    latexmk -xelatex slides_notes.tex      # handout with the speaker notes after each slide

Without a local TeX installation: `modal run modal_latex.py --target slides,handout,notes`.

**Numbers.** The slide text takes every number from `macros.tex`, generated from `results/` by
`scripts/make_tables.py` (the same macros as the paper). The charts read `results/*.json`
directly, and `make_figs.py` records each plotted number with its source in `numbers.json`;
`scripts/check_paper.py` re-reads every one of them against the results.

**Fonts.** Fira Sans is bundled in `fonts/` (SIL Open Font License 1.1, `fonts/OFL.txt`), so no
system installation is needed. On Overleaf, set the compiler to XeLaTeX.

**Builds.** They work in any PDF viewer in full-screen mode. The fade needs a viewer that supports
PDF transitions (Adobe Acrobat/Reader, Okular, pdfpc); browsers and macOS Preview just switch pages.
The click points are listed in `PRESENTER_SCRIPT.md`; likely questions are in `QA_PREP.md`.
