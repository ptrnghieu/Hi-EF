#!/bin/sh
# Rebuild every figure of the report. Usage: sh build_figures.sh DATA_DIR
# DATA_DIR: folder with the prediction archives listed in make_figures.py.
set -e
cd "$(dirname "$0")"
python3 make_figures.py "$1" ..
xelatex -interaction=nonstopmode diagrams.tex > /dev/null
i=1
for n in diag_motivation diag_framework diag_architecture diag_grouping diag_protocol; do
  pdfseparate -f $i -l $i diagrams.pdf ../$n.pdf; i=$((i + 1))
done
rm -f diagrams.aux diagrams.log diagrams.pdf
