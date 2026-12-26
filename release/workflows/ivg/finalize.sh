#!/usr/bin/env bash
set -euo pipefail
out=output/ER_Mimic_IVG_20261217
mkdir -p "$out/results" tmp/pdfs/ivg
.venv/bin/python tools/z01_compare/ivg_verify.py --method B --schedule tmp/ivg/transfer/schedule | tee "$out/results/verification.txt"
.venv/bin/python tools/z01_compare/ivg_report.py --out "$out/results"
.venv/bin/python tools/z01_compare/ivg_section.py "$out/results" "$out/manuscript"
python3 tmp/ivg/deliver.py
tectonic -X compile --untrusted "$out/manuscript/manuscript_en.tex" >tmp/ivg/compile_final.log 2>&1
cp "$out/manuscript/manuscript_en.pdf" output/pdf/ER_Mimic_IVG_B_20261217.pdf
/usr/bin/pdftotext -layout output/pdf/ER_Mimic_IVG_B_20261217.pdf tmp/ivg/finalpaper.txt
/usr/bin/pdfinfo output/pdf/ER_Mimic_IVG_B_20261217.pdf |grep Pages
/usr/bin/pdftoppm -f 6 -scale-to 1100 -png output/pdf/ER_Mimic_IVG_B_20261217.pdf tmp/pdfs/ivg/p
/usr/bin/pdftoppm -scale-to 1150 -singlefile -png "$out/results/robustness.pdf" tmp/pdfs/ivg/main
/usr/bin/pdftoppm -scale-to 980 -singlefile -png "$out/results/push_high.pdf" tmp/pdfs/ivg/high
