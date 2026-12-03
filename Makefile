# AF-ΔΔG (PHYS 7440, Thanh Ly) — one-command reproduction, Assignment 10.
#
#   make result        THE KEY RESULT: S669 RMSE of AF-ΔΔG vs the Week 8 baseline, with 95 % CIs
#                      -> results/key_result_ly.png/.csv/.md/.json + logs/key_result_ly.jsonl
#                      Offline, about 30 s. Works from a fresh clone: it creates .venv on first use.
#   make check-repro   regenerate the result (and, if data/cache exists, the data table) twice in scratch
#                      folders and compare with the committed files -> results/reproducibility_check_ly.json
#   make data          re-run the data pipeline (from the cache if present; otherwise ~850 API calls, ~10 min)
#   make test          offline tests (pytest: 45 project tests + 20 MCP-server tests if the MCP SDK is installed)
#   make notebook      execute lab_notebook_ly.ipynb in place
#   make harness       Meeting 1 harness in tool mode against the in-repo MCP server (offline replay mode)
#   make setup-mcp     install the MCP server / harness extras (mcp_server/requirements.txt)
#   make trace LOG=logs/key_result_ly.jsonl   print the call tree of a JSON log
#   make all           test + data + result + check-repro + notebook
#
# Without make, `bash reproduce.sh` does exactly what `make result` does.
# Use your own interpreter instead of .venv:  make result PY=python3

SHELL := /bin/bash
PYTHON ?= python3
VENV ?= .venv
PY ?= $(VENV)/bin/python
LOG ?= logs/key_result_ly.jsonl

# Sources of non-determinism that live outside the code (see REPRODUCIBILITY.md)
export PYTHONHASHSEED := 0
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

ifeq ($(PY),$(VENV)/bin/python)
DEPS := $(VENV)/.installed
else
DEPS :=
endif

.PHONY: all setup setup-mcp result data data-offline data-fresh verify check-repro test notebook harness trace clean-venv

all: test data result check-repro notebook

$(VENV)/.installed: requirements.txt requirements-lock.txt
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --quiet --upgrade pip
	$(VENV)/bin/python -m pip install --quiet -r requirements.txt -c requirements-lock.txt
	touch $@

setup: $(DEPS)

$(VENV)/.installed-mcp: $(DEPS) mcp_server/requirements.txt
	$(PY) -m pip install --quiet -r mcp_server/requirements.txt -c requirements-lock.txt
	touch $@

ifeq ($(PY),$(VENV)/bin/python)
MCP_DEPS := $(VENV)/.installed-mcp
else
MCP_DEPS :=
endif

setup-mcp: $(MCP_DEPS)

## The key result (Assignment 10, step 4): reads only committed files, needs no network.
result: $(DEPS)
	$(PY) analysis_ly.py

## Data pipeline: fetch -> normalise -> cache -> provenance_ly.json, then check the outputs against it.
data: $(DEPS)
	$(PY) data_pipeline_ly.py $(ARGS)
	$(PY) data_pipeline_ly.py --verify

data-offline: $(DEPS)
	$(PY) data_pipeline_ly.py --offline
	$(PY) data_pipeline_ly.py --verify

data-fresh: $(DEPS)
	$(PY) data_pipeline_ly.py --fresh
	$(PY) data_pipeline_ly.py --verify

verify: $(DEPS)
	$(PY) data_pipeline_ly.py --verify

check-repro: $(DEPS)
	$(PY) repro_check_ly.py

test: $(DEPS)
	$(PY) -m pytest -q

notebook: $(DEPS)
	$(PY) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 lab_notebook_ly.ipynb

## Meeting 1 harness, tool mode, offline: logs/harness_ly.jsonl (client side) + logs/mcp_server_ly.jsonl (server side)
harness: $(MCP_DEPS)
	$(PY) eval_harness.py --mode tool --replay mcp_server/fixtures --out results/harness_tool_mode_ly.json

trace: $(DEPS)
	$(PY) obs_ly.py tree $(LOG) --max 200

clean-venv:
	rm -rf $(VENV)
