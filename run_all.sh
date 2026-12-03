#!/usr/bin/env bash
# End to end in one command, for machines without `make`:
#   environment -> offline tests -> pipeline -> verification -> key result -> reproducibility check -> notebook.
#   bash run_all.sh            # normal run (reuses the HTTP cache if it exists)
#   bash run_all.sh --fresh    # clear the cache first: what a reviewer does on a fresh clone
# Any extra arguments are passed to data_pipeline_ly.py. With `make` installed, `make all` does the same.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt -c requirements-lock.txt

echo "== 1/6 offline tests (failure modes, parsing, JSON logging, bug regressions, reproducibility; MCP-server tests run once its extras are installed)"
python -m pytest -q

echo "== 2/6 data pipeline (first run: about 5-10 min of API calls; later runs: seconds)"
python data_pipeline_ly.py "$@"

echo "== 3/6 check outputs against provenance_ly.json"
python data_pipeline_ly.py --verify

python - <<'PY'
import json, sys
p = json.load(open("provenance_ly.json", encoding="utf-8"))
failed = {d["name"]: d["failed_after_retries"] for d in p["datasets"] if d.get("failed_after_retries")}
if failed:
    print("WARNING: requests that failed after all retries:", failed)
    print("         run `bash run_all.sh` again later to fill in those fields (cached data is reused).")
if p["coverage"]["S669"]["with_alphafold_plddt"] == 0:
    sys.exit("STOP: no AlphaFold features were downloaded (AlphaFold DB unreachable?). "
             "Check the internet connection and run `bash run_all.sh` again.")
PY

echo "== 4/6 key result (results/key_result_ly.*, log logs/key_result_ly.jsonl)"
python analysis_ly.py

echo "== 5/6 reproducibility check (everything regenerated twice and compared)"
python repro_check_ly.py

echo "== 6/6 lab notebook (executed in place, outputs saved)"
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 lab_notebook_ly.ipynb

echo "== extra: Meeting 1 harness, tool mode, against the in-repo MCP server (offline replay)"
if python -m pip install --quiet -r mcp_server/requirements.txt -c requirements-lock.txt; then
  python eval_harness.py --mode tool --replay mcp_server/fixtures --out results/harness_tool_mode_ly.json
else
  echo "   skipped: could not install mcp_server/requirements.txt (the key result does not need it)"
fi

echo
echo "Done. Key result: results/key_result_ly.png (+ .csv/.md/.json), log: logs/key_result_ly.jsonl"
echo "Pipeline log: logs/pipeline_ly.jsonl   Reproducibility report: results/reproducibility_check_ly.json"
echo "Harness logs: logs/harness_ly.jsonl (client) and logs/mcp_server_ly.jsonl (server)"
