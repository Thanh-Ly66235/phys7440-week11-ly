# REPRODUCIBILITY — every source of randomness and non-determinism, and how it is controlled

**Thanh Ly** · PHYS 7440 · AF-ΔΔG project · Assignment 10

**Bottom line.**

- `make check-repro` regenerates the key result twice, and the data table twice, in scratch folders. Every output is **byte-identical** between the two runs and to the committed files, and the two JSON logs make the same tool calls in the same order.
- Across machines, the result computed on the Assignment 9 machine (Fedora 44, Python 3.14) and on a second machine (Linux, Python 3.13.18, same package versions) agree to **3.3 × 10⁻¹⁶** on every metric. The latest report is `results/reproducibility_check_ly.json`.

## Seeds at a glance

| Seed | Value | Where it is set | What it drives |
|---|---|---|---|
| Python `random` (global) | **42** | at the top of every main script, at module level right after the imports: `data_pipeline_ly.py` (line 111), `analysis_ly.py` (line 51, before any project import), `eval_harness.py` (line 80), `mcp_server/mcp_server_ly.py` (line 72) | nothing at present. It is a guard: no project code draws from it. |
| NumPy global RNG, `numpy.random.seed(42)` | **42** | the line after each of the above (112, 52, 81, 73) | nothing at present. A guard for library code that uses `np.random.*`. |
| Bootstrap generators, `numpy.random.default_rng(seed)` | **7440** | `scoring_ly.bootstrap_ci` and `scoring_ly.paired_bootstrap_delta` (`seed=PROTOCOL_SEED` in `analysis_ly.py`) | the 2000 protein-level resamples behind every 95 % CI and ΔRMSE CI |
| Gradient boosting `random_state` | **7440** | `analysis_ly.make_hgb` (and notebook cell 16) | AF-ΔΔG and the sequence-only control |
| 10-variant close-up sample | **7440** | notebook cell 21, `np.random.default_rng(SEED)` | which 8 extra variants panel (b) of the notebook figure shows |
| LLM temperature | **0** | `eval_harness.py`, `TEMPERATURE` (env `EVAL_TEMPERATURE`, default 0) | the Meeting 1 harness in LLM mode |

Why two seed values: **42** is the global seed the assignment asks for. **7440** was frozen in the Week 8 evaluation protocol for the explicit, local generators. Changing it would change the confidence intervals reported since Week 8 and break the comparison with the frozen baseline. Local generators with explicit seeds are used everywhere numbers are drawn, so the global seeds cannot interfere with them.

## Every source of randomness or non-determinism in the pipeline

| # | Source | Where | How it is controlled | Checked by |
|---|---|---|---|---|
| 1 | NumPy global RNG | any `np.random.*` call | `np.random.seed(42)` at the top of every main script. The project itself never calls the global RNG. | a search of the code finds no other use of the global RNG; the only draws come from `default_rng(7440)` |
| 2 | Python `random` | any `random.*` call | `random.seed(42)` at the top of every main script. The module is not otherwise used. | same search |
| 3 | Bootstrap resampling of proteins | `scoring_ly.py` | `np.random.default_rng(7440)`, 2000 resamples. The same seed for every model, so the ΔRMSE resamples are *paired*. | identical CIs in two runs (`make check-repro`) |
| 4 | HistGradientBoostingRegressor | `analysis_ly.py`, notebook | `random_state=7440`. With 2648 training rows, `early_stopping="auto"` stays off (it switches on above 10 000), so there is no random validation split. No feature or row subsampling is used. | identical predictions in two runs |
| 5 | Cross-validation folds | `analysis_ly.cluster_folds` | No shuffling: whole sequence clusters (CLID) go, largest first, into the lightest fold (`PredefinedSplit`). Ties are broken by `np.argmin`, i.e. the lowest fold index, after a stable sort. | fold sizes logged (`analysis.cluster_folds`) |
| 6 | Hyperparameter choice | `analysis_ly.run` | Fixed grid order; `idxmin` returns the first minimum. | every CV RMSE is logged (`analysis.cross_val_predict`) |
| 7 | Ridge baseline | `analysis_ly.make_ridge` | Closed-form solution, no randomness. Rebuilt every run and checked against the frozen Week 8 predictions (max \|Δ\| = 0 kcal/mol). | `analysis.check_week8_baseline` |
| 8 | Floating-point summation order (threads) | NumPy/BLAS, OpenMP in gradient boosting | `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1`. These are set at the top of `analysis_ly.py` before NumPy is imported, and exported by the Makefile and `run_all.sh`. | byte-identical JSON in two runs |
| 9 | Python hash randomisation | iteration over sets of strings | `PYTHONHASHSEED=0` (Makefile, `run_all.sh`). The pipeline also sorts every set before iterating, so its output does not depend on it. | table and key result byte-identical with and without it |
| 10 | Order of records in API responses | AlphaFold DB `/api/prediction` | **BUG-002 fix:** a total ranking order ending in the entry ID, so the chosen model no longer depends on the response order. All 120 orders of a real 5-record response give the same choice. | `test_bug002_choice_does_not_depend_on_api_order…` |
| 11 | LLM sampling | `eval_harness.py`, LLM mode only | **BUG-003 fix:** `temperature=0`, model pinned (`EVAL_MODEL`, default `claude-sonnet-5-5`), at most 8 tool rounds. Temperature 0 is the most deterministic setting but not bit-exact on a hosted model, so every LLM call is logged with model, temperature, stop reason, tokens and the first 200 characters of the answer. **The key result does not involve any LLM call.** | `test_llm_calls_use_temperature_zero…` |
| 12 | Upstream data that can change | dataset files, AlphaFold DB, SIFTS | S669 and S2648 are pinned to a Git commit in the URL and checked against SHA-256; a changed file stops the run. AlphaFold files are pinned to model v6. Every raw response is cached (SQLite) with its SHA-256 and access time. SIFTS is live, so each source is fingerprinted (`responses_sha256`), and `--fresh` reports which columns of the table changed if upstream data moved. | `provenance_ly.json → reproducibility` |
| 13 | Package versions | NumPy, pandas, scikit-learn, SciPy, matplotlib, … | `requirements-lock.txt` pins the numerical stack exactly and is applied as pip constraints by `make setup`. Versions are recorded in `provenance_ly.json → pipeline.packages` and `results/key_result_ly.json → versions`. | listed in every result file |
| 14 | Figure rendering | matplotlib → PNG | Agg backend, fixed size and dpi, `metadata={"Software": None}` (no version stamp). PNG compression can differ between zlib builds, so the check also compares the **decoded pixels** (`figure_pixels_sha256`). | `make check-repro` (bytes and pixels) |
| 15 | Float formatting | CSV/JSON outputs | CSVs use `float_format="%.10g"`; the key-result JSON rounds floats to 10 significant digits; the table is rounded to 4 decimals. Last-bit differences between BLAS builds therefore cannot change a file. | byte-identical files |
| 16 | Timestamps, run IDs, elapsed times | logs, provenance | These legitimately differ between runs. They are kept out of the content hash of the table and out of the trace fingerprint (`obs_ly.VOLATILE_FIELDS`). | `obs_ly.trace_fingerprint` |

| 17 | MCP server responses | `mcp_server/mcp_server_ly.py` | No randomness in the tools. The 1-hour in-memory response cache can only make a repeated live call skip the network, never change its answer. Tests and `make harness` use the recorded responses of offline replay mode (`mcp_server/fixtures`), so they are deterministic. | `mcp_server/test_mcp_server_ly.py` (20 offline tests) |

## What is *not* random

- The data pipeline (`data_pipeline_ly.py`) draws no random numbers at all. Its output is a deterministic function of the downloaded or cached responses: rows are written in a fixed order, and floats are rounded at the source precision.
- The normalised table has a content hash: SHA-256 of a canonical CSV serialisation, recorded in `provenance_ly.json`. Every later step checks it before doing anything. `analysis_ly.py` refuses to run if the Parquet file and the provenance record do not belong together.

## How to check it yourself

```bash
make check-repro     # regenerate result (and table, if data/cache exists) twice and compare -> REPRODUCIBLE
make result          # regenerate the committed result in place; `git status` then shows only the new log file
make data-fresh      # clear the HTTP cache, download everything again, compare the content hash (about 10 min)
```

Result of `make check-repro` for the committed state:

| Output | Run 1 = run 2 | = committed file |
|---|---|---|
| `results/key_result_ly.csv`, `.md`, `.json`, `key_result_predictions_s669_ly.csv` | yes (bytes) | yes (bytes) |
| `results/key_result_ly.png` | yes (bytes and pixels) | yes (bytes and pixels) |
| trace of `logs/key_result_ly.jsonl` (45 tool calls) | identical fingerprint | — |
| `data/processed/variants_ly.csv` and content hash `0216c325…` | yes | yes |
| trace of `logs/pipeline_ly.jsonl` (1201 tool calls) | identical fingerprint | — |

## How this maps onto the ML Reproducibility Checklist (Pineau et al. 2021, arXiv:2011.09961)

| Checklist item | Where this project answers it |
|---|---|
| Clear description of the model and algorithm | `analysis_ly.py` docstring; README, key-result section; notebook sections 5b–5c |
| Data: source, version, preprocessing, train/test split | `provenance_ly.json` (pinned commits, SHA-256, every transformation); S2648 is used only for training and S669 only for testing (Assignment 8 protocol) |
| Code for training and evaluation, with a one-command entry point | `analysis_ly.py`; `bash reproduce.sh` / `make result` |
| Exact hyperparameters and how they were chosen | grid and cluster-grouped CV in `analysis_ly.py`. Every CV score is logged (`analysis.cross_val_predict`); the chosen values are in `results/key_result_ly.json → hyperparameters`. |
| Number of runs, measure of variation, error bars | 2000 protein-level bootstrap resamples → 95 % CIs, and paired ΔRMSE CIs (table and figure) |
| Seeds and non-determinism | this file, items 1–17 |
| Computing environment and package versions | `requirements-lock.txt`; `results/key_result_ly.json → versions`; `run_start` record of every log |

**Mocking API calls in tests** (the role of `vcr.py` / `pytest-recording` in the brief) is done with recorded **real** responses served through `httpx.MockTransport` (`tests/fixtures/afdb`, `tests/fixtures/bugs`) and through the MCP server's replay mode (`mcp_server/fixtures`). The effect is the same as a VCR cassette: no test touches the network, and each test sees byte-for-byte what the API returned.

## Known limits

- **SIFTS and AlphaFold DB are live services.** A fresh download can legitimately differ, for example if EBI retires model v6 or remaps a PDB entry. That would change `responses_sha256`, and `--fresh` would report exactly which columns of how many rows changed, so an upstream change can be told apart from a bug.
- **The committed table was built offline from the Assignment 9 cache.** The BUG-002 fix needs two UniProt FASTA files that the old code never requested (P11532, P03322), so `provenance_ly.json` records two failed lookups. `make data` online fetches them. The content hash does not change (BUG_LOG.md, BUG-002).
- **LLM mode of the harness** is reproducible only up to the residual non-determinism of the hosted model (item 11). Exact replay would need recorded responses (`vcr.py` / `pytest-recording`), which is planned for the final codebase.
