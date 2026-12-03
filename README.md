# Assignment 11: AI Tools and Ethics Statement and Peer Review (AF-ΔΔG project)

**Thanh Ly**, PHYS 7440 GenAI in Physics Research · Week 11

This folder is the final Assignment 10 repository plus the Week 11 deliverables. No code, data or result has changed since Assignment 10, so `bash reproduce.sh` / `make result` still regenerate the same key result.

| Assignment 11 | Where |
|---|---|
| AI Tools and Ethics statement (300–500 words, for the final paper): tools and versions, what each was used for, how outputs were verified, limitations | **[ethics_statement_reviews.md](ethics_statement_reviews.md), Part 1** (480 words, with a table showing where each claim can be checked in this repository) |
| Written peer review of my partner's codebase (Andrea Aguilar-Mayorga, `atm_nu_double_ratio`, commit `da2c7bb`), following the course's Peer Code Review Rubric | **[ethics_statement_reviews.md](ethics_statement_reviews.md), Part 2**, and the same review on its own as **[peer_review_ly_reviews_aguilar_mayorga.md](peer_review_ly_reviews_aguilar_mayorga.md)**, the file name the rubric asks for. It has the rubric's summary template with 0–3 ratings for categories A–D, a list of key terms, and 17 inline comments at line numbers (A: 4, B: 4, C: 6, D: 3), each with a short title and starting with a rubric label. One `[blocking]` issue comes with code, a test and corrected numbers. |
| Checks behind the review | **[peer_review/](peer_review/)**: `check_binning_ly.py` re-implements her layer C from the committed data, reproduces her R values to 4 decimals and quantifies the blocking issue; `verify_claims_ly.py` holds the NumPy/Matplotlib checks. Their outputs are saved as `*_output_ly.txt`. Run `python peer_review/check_binning_ly.py <path to>/atm_nu_double_ratio/data` |
| Responses to Andrea's review of my code (Step 3) | Part 3 of the same file. **Andrea has not sent her review of my code (as of 3 December 2026)**, so there is nothing to respond to yet. Due before Week 13 Meeting 1; graded in Week 12. |
| How the submission meets the grading criteria (depth 40 %, tone 30 %, ethics statement 30 %) | Table near the top of [ethics_statement_reviews.md](ethics_statement_reviews.md) |

---

*The Assignment 10 README follows unchanged.*

# Assignment 10: Observability and Reproducibility for the AF-ΔΔG Pipeline

**Thanh Ly**, PHYS 7440 GenAI in Physics Research · Week 10

**Project.** I ask whether the AlphaFold structure of the wild-type protein tells me anything reliable about a missense variant. The AI component, **AF-ΔΔG**, predicts the folding free-energy change ΔΔG (kcal/mol) of a point mutation from AlphaFold DB features at the mutated residue. It is compared with my Week 8 sequence-only baseline, PhysChem-Ridge, on the frozen S669 test set, under the Assignment 8 evaluation protocol. This folder is the project repository from Assignment 9 with four additions:

- structured JSON logging of every tool call;
- documented and controlled randomness;
- five bugs found and fixed;
- the key result committed together with a one-command reproduction.

## Deliverables

| Assignment 10 step | Deliverable |
|---|---|
| 1. JSON logging of every tool call | `obs_ly.py`: `pythonjsonlogger` `JsonFormatter`, plus a `tool_call` context manager and a `@logged_tool` decorator. Every HTTP request and pipeline stage (`data_pipeline_ly.py`), every analysis step (`analysis_ly.py`), every MCP and LLM call of the harness (`eval_harness.py`), and every tool call and HTTP request inside the MCP server (`mcp_server/mcp_server_ly.py`, now part of this repository) writes one JSON record. Each record has timestamp, tool, sanitised arguments, output summary, elapsed ms and success/failure. Logs: `logs/*.jsonl`. |
| 2. Seeds and REPRODUCIBILITY.md | `random.seed(42)` and `numpy.random.seed(42)` at the top of every main script; `temperature=0` for LLM calls. **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** lists all 17 sources of randomness or non-determinism and how each is controlled. |
| 3. Bug found and fixed, BUG_LOG.md | **[BUG_LOG.md](BUG_LOG.md)**: 5 bugs, with line numbers before and after, taxonomy category and fix. BUG-001 (silent failure) put a training variant on the wrong residue. Regression tests use the real API responses that exposed each bug. |
| 4. Key result committed with its command and log | `results/key_result_ly.png` (figure) and `results/key_result_ly.csv` / `.md` (table), reproduced by **`bash reproduce.sh`** (or `make result`). The log of the run that produced them is `logs/key_result_ly.jsonl`. |

## Key result: AF-ΔΔG vs the Week 8 baseline on S669

![Key result: S669 RMSE of AF-ΔΔG vs the Week 8 baseline](results/key_result_ly.png)

| model | RMSE (kcal/mol) | 95 % CI | ΔRMSE vs baseline [95 % CI] | Pearson r | meets 1.36 |
|---|---|---|---|---|---|
| Null (S2648 mean) | **1.623** | 1.41–1.89 | +0.084 [-0.002, +0.165] | 0.00 | no |
| PhysChem-Ridge baseline (Week 8) | **1.538** | 1.27–1.87 | – | 0.32 | no |
| HGB, sequence only (control) | **1.559** | 1.28–1.89 | +0.021 [-0.020, +0.080] | 0.32 | no |
| AF-ΔΔG (sequence + AlphaFold) | **1.568** | 1.27–1.92 | +0.030 [-0.049, +0.093] | 0.34 | no |

This is the single most important number of the project so far.

- **The model.** AF-ΔΔG adds six AlphaFold DB features (pLDDT, local pLDDT, burial, relative position, AlphaMissense) to the ten Week 8 sequence descriptors. It is trained on S2648 only and scored once on all 669 S669 variants.
- **The result.** AF-ΔΔG does **not** beat the baseline: ΔRMSE = +0.030 kcal/mol, with a paired protein-bootstrap 95 % CI of [−0.049, +0.093].
- **The threshold.** Neither model reaches the success threshold of RT ln 10 = 1.36 kcal/mol.

The numbers changed slightly from Assignment 9 (AF-ΔΔG 1.5688 → 1.5677 kcal/mol) because BUG-001 was fixed; the conclusion did not. The table is generated as `results/key_result_ly.md`. Every number, input hash, seed and package version is in `results/key_result_ly.json`.

**Reproduce it (one command, offline, about 30 s, works from a fresh clone):**

```bash
bash reproduce.sh        # or, with GNU Make installed: make result
```

Both create `.venv` from `requirements.txt` with the exact versions in `requirements-lock.txt` on first use. They then run `python analysis_ly.py` on the committed table `data/processed/variants_ly.parquet` and write:

- `results/key_result_ly.png`, `.csv`, `.md` and `.json`;
- `results/key_result_predictions_s669_ly.csv`;
- the run log `logs/key_result_ly.jsonl`.

What `reproduce.sh` runs, step by step:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -c requirements-lock.txt && .venv/bin/python analysis_ly.py
```

On Fedora, `sudo dnf install make` provides `make`. To use an existing environment instead of `.venv`, run `make result PY=python3`, or `python analysis_ly.py` directly.

`make check-repro` proves the result is reproducible. It regenerates the result twice, and the data table twice, in scratch folders. Every file is byte-identical between the runs and to the committed one, and the two logs have the same trace. The report is `results/reproducibility_check_ly.json`.

## Structured JSON logging (`obs_ly.py`)

Every log is a **JSON Lines** file, one JSON object per line, written by `python-json-logger`'s `JsonFormatter`. A tool call writes exactly one record when it ends. This is record `c000285` of the committed `logs/pipeline_ly.jsonl`, wrapped for reading:

```json
{"level": "INFO", "logger": "af_ddg.tool", "event": "tool_call", "run_id": "pipeline-20261126T192936Z-daf6",
 "seq": 285, "call_id": "c000285", "parent_id": "c000284", "depth": 2,
 "tool": "http.get",
 "args": {"url": "https://alphafold.ebi.ac.uk/api/prediction/P04049", "source": "AlphaFold DB prediction API",
          "accept": "application/json", "use_cache": true, "offline": true},
 "output_summary": {"status": 200, "bytes": 5858, "sha256": "56667b7823156c3b", "from_cache": true, "attempts": 1,
                    "content_type": "application/json", "fetched_at": "2026-11-17T04:01:07+00:00",
                    "body_head": "[{\"toolUsed\":\"AlphaFold Monomer v2.0 pipeline\",\"providerId\":\"GDM\",\"ent…"},
 "elapsed_ms": 26.82, "status": "success", "timestamp": "2026-11-26T19:29:37.419253+00:00"}
```

| Required field | In the record |
|---|---|
| timestamp | `timestamp`, ISO-8601 in UTC |
| tool name | `tool`, e.g. `http.get`, `pipeline.fetch_prediction`, `analysis.fit`, `mcp.compare_sequence_to_alphafold` (harness side), `mcp_server.compare_sequence_to_alphafold` (server side), `mcp_server.http.get`, `llm.messages.create` |
| input arguments, sanitised | `args`. Keys such as `api_key`, `token`, `authorization` or `password`, values that look like keys (`sk-ant-…`, `ghp_…`, `Bearer …`, `?api_key=…`), and the value of any secret-named environment variable (e.g. `ANTHROPIC_API_KEY`) are replaced by `[REDACTED]`. A last filter applies the same rule to every message. |
| output summary | `output_summary`: a structured dict (status, size, SHA-256, metrics, …) or the first 200 characters |
| elapsed time | `elapsed_ms` |
| success / failure | `status`. A failure also has `error = {type, message}`. |

`call_id`, `parent_id` and `depth` turn the log into a **call tree**. One `pipeline.run` contains `pipeline.fetch_prediction` (one per protein), which contains its `http.get`. Every `retry` (tenacity backoff) and `missing_field` (sentinel substitution) event points to the call it happened in. Every run starts with `run_start` (argv, Python, packages, seeds, thread settings) and ends with `run_end` (calls per tool, failures, wall time).

**What counts as a tool call here**, and what one run logs:

| Log (committed) | Run | Tool calls |
|---|---|---|
| `logs/pipeline_ly.jsonl` | `make data` | 1201: **781 `http.get`** (every request to AlphaFold DB, PDBe SIFTS, UniProt, GitHub and the dataset files, cached or live), 209 `pipeline.fetch_prediction`, 182 `pipeline.fetch_structure_files`, 15 `pipeline.fetch_uniprot_sequence` and 14 stage calls. There are also 2796 `missing_field` events. |
| `logs/key_result_ly.jsonl` | `make result` | 45: load and hash check, featurise, 17 `cross_val_predict`, 3 `fit`, 3 `predict`, 4 `score`, 4 `bootstrap_ci`, 5 `paired_bootstrap_delta`, the Week 8 baseline check, and writing the figure, table and predictions |
| `logs/harness_ly.jsonl` | `make harness` | 15: the Meeting 1 harness in tool mode against the in-repo MCP server (replay mode). It logs every `mcp.*` call with its result envelope, plus every `llm.messages.create` call in LLM mode. |
| `logs/mcp_server_ly.jsonl` | `make harness` (the server's side of the same run) | 22: the 6 `mcp_server.<tool>` calls the server answered and the 16 `mcp_server.http.get` requests they made, each under its tool call. An error envelope (`ok: false`) is logged as a failure with its error code. |
| `logs/bug_evidence_ly.jsonl` | excerpt | the records of the run *before* the fixes that exposed BUG-001 and BUG-002 |

**Reading a log without running the code:**

```bash
python obs_ly.py tree logs/key_result_ly.jsonl            # call tree with arguments, outputs, times
python obs_ly.py tree logs/pipeline_ly.jsonl --failures   # only failed calls
python obs_ly.py tree logs/pipeline_ly.jsonl --tool pipeline.fetch_prediction --max 300
python obs_ly.py summary logs/pipeline_ly.jsonl           # counts per tool + run_end record
```

The two failed calls in the committed pipeline log are the two UniProt FASTA lookups that the BUG-002 fix newly needs. This run was made offline from the Assignment 9 cache. `make data` online fills them in without changing the table (BUG_LOG.md, BUG-002).

## Reproducibility and bugs

- **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** covers the seeds (global 42; protocol seed 7440 for the bootstrap and the boosting), single-threaded numerics, `PYTHONHASHSEED=0`, pinned packages, pinned and hashed data, deterministic model choice, `temperature=0`, and how all of it is verified.
- **[BUG_LOG.md](BUG_LOG.md)** documents five bugs:
  - **BUG-001 (silent failure).** Non-linear SIFTS segments let a coincidental wild-type match put γD-crystallin L145A on residue 146, with that residue's pLDDT, burial and AlphaMissense score.
  - **BUG-002 (silent failure / non-reproducibility).** The AlphaFold DB record choice fell back to an isoform (dystrophin) and depended on the API order (RSV Gag).
  - **BUG-003 (non-reproducibility).** LLM calls ran at temperature 1.0.
  - **BUG-004 (loop).** Hitting the tool-loop cap was scored as "no answer".
  - **BUG-005 (silent failure).** This week's first version of the harness logging read the MCP SDK v1 error flag (`isError`). Under SDK v2 a failed tool call would have been logged as a success.

## All commands (`Makefile`)

| Command | What it does |
|---|---|
| `make result` (= `bash reproduce.sh`) | **the key result** from the committed table (offline, about 30 s) |
| `make check-repro` | runs the result and (if `data/cache` exists) the pipeline twice and compares them with the committed files → `results/reproducibility_check_ly.json` |
| `make test` | 65 offline tests: 45 for the project (failure modes, parsing, JSON logging and redaction, bug regressions, harness) and 20 for the MCP server. The 5 harness tests and the 20 server tests need the MCP SDK (`make setup-mcp`); without it they are skipped and 40 run. 3 more MCP tests call the live APIs and skip themselves when offline. |
| `make data` | data pipeline (cache if present, otherwise about 850 API calls, about 10 min) + `--verify` |
| `make data-offline` / `make data-fresh` | from the cache only / after clearing the cache (what a fresh clone does) |
| `make notebook` | executes `lab_notebook_ly.ipynb` in place. Its cell 6c checks every number quoted in the text. |
| `make setup-mcp` | installs the MCP server and harness extras (`mcp_server/requirements.txt`) |
| `make harness` | Meeting 1 harness, tool mode, against the in-repo server `mcp_server/mcp_server_ly.py` in offline replay mode → `logs/harness_ly.jsonl` + `logs/mcp_server_ly.jsonl` |
| `make trace LOG=logs/…jsonl` | prints the call tree of a log |
| `make all` | test, data, result, check-repro, notebook. `bash run_all.sh` does the same without `make`. |

## Committing to GitHub

`.gitignore` keeps out the HTTP cache (`data/cache/`, about 14 MB, rebuilt by `make data`) and `.venv`. It keeps the five committed logs above. In this folder:

```bash
git init -b main                       # skip if the folder is already a clone of the course repository
git add -A
git commit -m "Assignment 10: JSON tool-call logging, REPRODUCIBILITY.md, BUG_LOG.md (BUG-001..005), key result + reproduce.sh / make result"
git remote add origin git@github.com:<your-account>/<project-repo>.git   # once
git push -u origin main
```

A fresh clone can then run `bash reproduce.sh` or `make result` (and `make test`, `make check-repro`) with no further set-up.

## The data pipeline (from Assignment 9, now instrumented)

```
S669 (GitHub, pinned commit) ──┐                       ┌─ AlphaFold DB /api/prediction/{acc}  (record, UniProt sequence)
                               ├─ normalise ─ numbering ┤  AlphaFold DB files v6: pLDDT JSON, PDB model, AlphaMissense CSV
S2648 (GitHub, pinned commit) ─┘   units      (SIFTS)   └─ UniProt REST FASTA (fallback sequence)
                                   IDs          │
                          PDBe SIFTS /mappings/uniprot/{pdb}
        -> features per variant -> data/processed/variants_ly.parquet (+ .csv) -> provenance_ly.json
                                                                        -> analysis_ly.py -> results/key_result_ly.*
```

- **Sources and pins.**
  - S669 (Pancotti et al. 2022, doi:10.1093/bib/bbab555), UniProt-mapped file from `compbiomed-unito/JanusDDG`: commit `7ef53fd`, SHA-256 `d6e82c53…`.
  - S2648 (Dehouck et al. 2009, doi:10.1093/bioinformatics/btp445): commit `72a5f30`, SHA-256 `e708b274…`.
  - Live services: PDBe SIFTS; AlphaFold DB, pinned to model files **v6** and, since BUG-002, to AlphaFold (GDM) records of the canonical accession; UniProt REST; GitHub commits API (provenance only).
- **Normalisation.**
  - UniProt numbering everywhere. S2648 PDB author numbers are mapped with SIFTS and checked against the UniProt sequence, with a chain-wide offset vote as fallback. Since BUG-001, ambiguous offsets in non-linear segments are rejected.
  - ΔΔG in kcal/mol, with ΔΔG < 0 meaning destabilising (checked); temperatures in K.
  - Features: pLDDT (site and ±5-residue mean), burial (Cβ neighbours within 10 Å), relative position, AlphaMissense.
- **Failure handling.**
  - (a) Every request goes through `tenacity`: 5 attempts with exponential backoff (1, 2, 4, 8 s; 5–40 s after HTTP 429), `Retry-After` honoured, per-host politeness and a circuit breaker. Every retry is a JSON `retry` event.
  - (b) A value that cannot be obtained becomes a documented sentinel: −1, `"MISSING"`, or NaN for ΔΔG. It is logged as a `missing_field` event with its source URL and listed in `data/processed/missing_fields_ly.csv`.
- **Caching and provenance.** Raw responses are cached in SQLite (`data/cache/`, zlib, SHA-256, original access time). The normalised table has a content hash; `provenance_ly.json` records sources, access times, versions, transformations, coverage and the table diff against the previous run.

| Path | Content |
|---|---|
| `data_pipeline_ly.py` | ingestion module (v1.1.0: JSON logging, BUG-001/002 fixed) |
| `obs_ly.py` | structured JSON logging, redaction, log reader (`check` / `tree` / `summary`) |
| `analysis_ly.py` | key result (figure, table, JSON) with a logged tool call per step |
| `repro_check_ly.py` | runs everything twice and compares (`make check-repro`) |
| `eval_harness.py` | Meeting 1 harness: MCP and LLM calls logged; BUG-003/004/005 fixed; defaults to the in-repo server |
| `mcp_server/` | the Assignment 7 MCP server (v1.1.0: every tool call and HTTP request JSON-logged), its 23 tests, replay fixtures and examples |
| `reproduce.sh` | one command for the key result without `make` |
| `features_ly.py`, `scoring_ly.py`, `ground_truth_ly.json` | Week 8 descriptors, metrics, ground truth (unchanged) |
| `lab_notebook_ly.ipynb` | Assignment 9 lab notebook, re-executed on the corrected table (46/46 quoted numbers re-checked) |
| `provenance_ly.json` | provenance record written by the pipeline |
| `data/raw/`, `data/processed/` | pinned dataset copies; normalised table (3317 rows), missing-field list |
| `baseline/` | frozen Week 8 baseline predictions and metrics |
| `results/` | key result (`key_result_*`), notebook outputs, harness results, reproducibility report |
| `logs/` | committed JSON logs (see the table above) |
| `tests/` | 45 offline project tests; `fixtures/afdb` (Assignment 7 recordings), `fixtures/bugs` (responses behind BUG-001/002) |
| `Makefile`, `run_all.sh`, `requirements.txt`, `requirements-lock.txt`, `mcp_server/requirements.txt` | how to run and what to install |

## Relation to Assignments 7–9

- **Assignment 7.** The MCP server now lives in this repository (`mcp_server/`), so a fresh clone can run the harness. Its tool logic is unchanged; only JSON logging was added. The pipeline calls the same AlphaFold DB endpoints and picks the AlphaFold record by the same rule, corrected by BUG-002.
- **Assignment 8.** The test set, metric, success threshold (RT ln 10 = 1.36 kcal/mol), folds, scoring code and harness all come from Assignment 8.
- **Assignment 9.** The pipeline and lab notebook come from Assignment 9. `analysis_ly.py` reproduces the Assignment 9 notebook's numbers to 3 × 10⁻¹⁶ on the Assignment 9 table, before the bug fixes, which was checked as a regression test before anything was changed.
