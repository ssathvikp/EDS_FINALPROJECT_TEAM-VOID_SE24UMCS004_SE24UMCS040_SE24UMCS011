Mapping Misinformation in India: What Gets Faked, and Is AI Making It Worse?
CS5113 final report - LaTeX source

Build (needs XeLaTeX, because of the Devanagari text):
    xelatex paper.tex
    xelatex paper.tex        (second run resolves references)
Output: paper.pdf, 10 pages (A4, two-column).

Fonts: TeX Gyre Termes (main text) and FreeSerif (Devanagari text).
On Overleaf, set Menu -> Compiler -> XeLaTeX.

Contents:
  paper.tex          the paper
  fig/               all figures (PDF charts made by make_figures.py; PNG
                     figures cropped from the notebook outputs; the Colab
                     screenshot of the demo is fig/demo_search_original.png)
  data/              results files the charts are drawn from
  make_figures.py    regenerates the fig_*.pdf charts from data/
                     (python3 make_figures.py; needs matplotlib, pandas, numpy)
