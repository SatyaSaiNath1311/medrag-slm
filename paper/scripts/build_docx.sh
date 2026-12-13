#!/usr/bin/env bash
# Build paper/main.docx from main.tex. Run from paper/ after the PDF build (needs main.aux for numbering).
# Needs pandoc and python-docx. The Word file is single-column; main.pdf is the IEEE two-column version.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
python3 scripts/docx/prep.py main.tex main.aux "$tmp/paper_docx.tex"
pandoc "$tmp/paper_docx.tex" -f latex -t docx --metadata-file=scripts/docx/meta.yaml \
  --citeproc --bibliography=refs.bib --csl=scripts/docx/ieee.csl --resource-path=. -o "$tmp/raw.docx"
python3 scripts/docx/style.py "$tmp/raw.docx" main.docx
rm -rf "$tmp"
echo "wrote main.docx"
