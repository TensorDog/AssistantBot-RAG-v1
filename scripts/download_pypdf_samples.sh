#!/usr/bin/env bash
set -euo pipefail

# Downloads a few freely-licensed sample PDFs from:
# https://github.com/py-pdf/sample-files (CC-BY-SA-4.0)
#
# Usage:
#   ./scripts/download_pypdf_samples.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/data/pdfs/pypdf-samples"

mkdir -p "${OUT_DIR}"

curl -L -o "${OUT_DIR}/google-doc-document.pdf" \
  "https://raw.githubusercontent.com/py-pdf/sample-files/main/011-google-doc-document/google-doc-document.pdf"

curl -L -o "${OUT_DIR}/multicolumn.pdf" \
  "https://raw.githubusercontent.com/py-pdf/sample-files/main/026-latex-multicolumn/multicolumn.pdf"

curl -L -o "${OUT_DIR}/mistitled_outlines_example.pdf" \
  "https://raw.githubusercontent.com/py-pdf/sample-files/main/014-outlines/mistitled_outlines_example.pdf"

echo "Downloaded sample PDFs into: ${OUT_DIR}"

