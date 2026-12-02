#!/bin/sh
# Copy the figures next to the report and print it to PDF with Edge (headless).
#   sh scripts/report/build_pdf.sh
set -e
cd "$(dirname "$0")/../.."
mkdir -p docs/report/figs
cp out/report/figs/*.png docs/report/figs/
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
OUT="$(pwd -W)/docs/report/NeuBacH_report_20261124g.pdf"
"$EDGE" --headless --disable-gpu --no-pdf-header-footer --print-to-pdf-no-header --print-to-pdf="$OUT" "file:///$(pwd -W)/docs/report/report.html"
ls -la docs/report/*.pdf
