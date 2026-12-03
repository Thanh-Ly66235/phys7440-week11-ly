#!/usr/bin/env bash
# One command, no `make` needed: reproduce the key result of the AF-ΔΔG project from a fresh clone.
#   bash reproduce.sh
# Same as `make result`: creates .venv on first use (exact versions from requirements-lock.txt), then runs
# analysis_ly.py on the committed table. Writes results/key_result_ly.{png,csv,md,json},
# results/key_result_predictions_s669_ly.csv and the run log logs/key_result_ly.jsonl. Offline, about 30 s.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PYTHON:-python3}"
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ] || [ requirements-lock.txt -nt .venv/.installed ]; then
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt -c requirements-lock.txt
  touch .venv/.installed
fi
.venv/bin/python analysis_ly.py "$@"
