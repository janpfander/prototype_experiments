#!/usr/bin/env bash
# Download the public reference data the persona pool is built from (GSS 2024, census files).
# Run from the pipeline folder:  bash tools/fetch_data.sh
# Then:                          python -I tools/build_persona_pool.py
#
# - GSS 2024 cross-section, Stata file (NORC), release 3a. Raw files are gitignored.
# - Census Bureau Vintage 2024 population estimates:
#   national household population by age, sex, race and Hispanic origin, 1 July 2024 (file10 =
#   Jul-Dec 2024; quota targets);
#   state totals 2024 (home state within GSS region, for the weather text).
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/gss/raw data/census
GSS_URL=https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2024_stata.zip
GSS_SHA=107c11ce811c004207844bd2d23265ec32370e27b72d965c630fe849fc971b6f   # downloaded 2026-12-04
curl -sSL -o data/gss/raw/2024_stata.zip "$GSS_URL"
echo "$GSS_SHA  data/gss/raw/2024_stata.zip" | shasum -a 256 -c -
unzip -o -q data/gss/raw/2024_stata.zip -d data/gss/raw

POP=https://www2.census.gov/programs-surveys/popest
curl -sSL -o data/census/nc-est2024-alldata-h-file10.csv "$POP/datasets/2020-2024/national/asrh/nc-est2024-alldata-h-file10.csv"
curl -sSL -o data/census/NST-EST2024-ALLDATA.csv "$POP/datasets/2020-2024/state/totals/NST-EST2024-ALLDATA.csv"
curl -sSL -o data/census/NC-EST2024-ALLDATA.pdf "$POP/technical-documentation/file-layouts/2020-2024/NC-EST2024-ALLDATA.pdf"
shasum -a 256 data/census/*.csv
