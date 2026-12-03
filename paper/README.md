# Paper source

Camera-ready AAAI 2027 version of “Semantic Trajectory Spectra for AI-Generated
Text Detection”.

```
paper/
├── AnonymousSubmission2027.tex   # main paper (8 pages inc. references)
├── SupplementaryMaterial.tex     # supplement, not submitted to AAAI
├── aaai2027.sty / .bst / .bib
├── Figures/                      # final figures at native print size
└── tables/                       # generated LaTeX table fragments
```

The supplement is provided for reference only and is **not** part of the AAAI
submission.

Build:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error SupplementaryMaterial.tex
```

The main text is 7 body pages plus references; the acknowledgments begin page 8.
Figures 3–5 are drawn at their printed width by `replot_final_figures.py`.
