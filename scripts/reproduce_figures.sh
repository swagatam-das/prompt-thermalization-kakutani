#!/usr/bin/env bash
# Rebuilds every figure of the paper from the saved results in results/ (no experiments are rerun).
set -euo pipefail
cd "$(dirname "$0")/.."
python theory/figures.py            # Figs. 1 and 3 (also an outdated fig_kakutani.pdf, replaced below)
python theory/analyze_rev.py        # Figs. 2 and 4, results/theory/rev_summary.json
python theory/field_fig.py          # Fig. 7, results/theory/field_summary.json
python trained/intervention.py plot # Fig. 8
python trained/analyze.py           # Figs. 9 and 10, results/trained/summary.json
python pretrained/analyze_hf.py     # Fig. 5 (and an older window figure, replaced below)
python theory/analyze_fss.py        # Fig. 6, results/theory/fss_summary.json
echo "Figures written to figures/"
