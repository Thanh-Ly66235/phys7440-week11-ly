# Assignment 11: AI Tools and Ethics Statement, and Peer Review

**Thanh Ly** · PHYS 7440 GenAI in Physics Research · Week 11 · AF-ΔΔG project

| Part | Deliverable | Status |
|---|---|---|
| 1 | AI Tools and Ethics statement for the final paper | Done (480 words) |
| 2 | Written peer review of my partner's codebase, Andrea Aguilar-Mayorga's `atm_nu_double_ratio`, following the course's *Peer Code Review Rubric* | Done: summary template with 0–3 ratings, 17 inline comments (A: 4, B: 4, C: 6, D: 3), 1 `[blocking]` issue with a proposed fix, 3 `[praise]`. The same review is also saved on its own as `peer_review_ly_reviews_aguilar_mayorga.md`, the file name the rubric asks for. |
| 3 | My responses to Andrea's review of my code | **Not started: Andrea has not sent her review of my code (as of 3 December 2026).** Due before Week 13 Meeting 1; graded in Week 12, not Week 11. |

**Contents:** [Part 1. AI Tools and Ethics statement](#part-1-ai-tools-and-ethics-statement) · [Part 2. Peer review](#part-2-peer-review-of-atm_nu_double_ratio-author-andrea-aguilar-mayorga) · [Part 3. Responses to Andrea's review](#part-3-responses-to-andreas-review-of-my-code-step-3)

### How this submission meets the grading criteria

| Criterion (weight) | Requirement | Where it is met |
|---|---|---|
| Depth of technical feedback (40 %) | At least 5 inline comments at specific line numbers | 17 comments in Part 2, each with a title and its file and line numbers at commit `da2c7bb` (see the comment index) |
| | Covers all four rubric categories | A: 4, B: 4, C: 6, D: 3 |
| | The blocking issue includes a specific proposed fix | C1: a replacement function, a test that fails today, and the corrected values (0.5983, 0.6931) |
| Constructive tone (30 %) | Comments phrased as suggestions or questions, not criticism | Every comment starts with its rubric label, every fix is phrased as a suggestion or question, and there are 3 `[praise]` comments |
| | Explains why each issue matters for reproducibility or correctness | Every `[blocking]`, `[suggestion]` and `[question]` comment has a "Why it matters" paragraph |
| Ethics statement quality (30 %) | Names specific AI tools with versions | Claude Opus 5.5 (`claude-opus-5-5`); AlphaFold DB (AlphaFold Monomer v2.0, model files v6) and AlphaMissense; Claude Sonnet 5.5 (`claude-sonnet-5-5`) |
| | Describes their use in enough detail to assess the impact on the results | "Uses" and "Verification" paragraphs: which code Claude wrote, that no reported number was written by an LLM, and that AlphaFold DB supplies 6 of the 16 features |
| | Acknowledges at least one genuine limitation | Three: AI-written tests can share AI-written code's blind spots (BUG-005, BUG-001); AlphaFold structures are predictions; hosted models are retired |
| Step 3, author response (graded in Week 12) | Respond to the review of my code | Not possible yet: Andrea has not sent her review (Part 3) |

---

## Part 1. AI Tools and Ethics statement

*Paper-ready text, 480 words. It covers the whole AF-ΔΔG project as built in Weeks 7–11, including the Week 10 pipeline in this repository.*

### AI Tools and Ethics

**Tools.** I used three AI systems. Claude Opus 5.5 (Anthropic, model ID `claude-opus-5-5`) was my assistant from Week 7 to Week 11, through the Claude desktop and web app. AlphaFold DB (EMBL-EBI and Google DeepMind) supplied protein structures predicted by the AlphaFold Monomer v2.0 pipeline (model files version 6), and AlphaMissense scores (Cheng et al. 2023), for which no version number is published. Claude Sonnet 5.5 (`claude-sonnet-5-5`, Anthropic API, temperature 0) is set up for the evaluation harness's LLM mode, but no reported result uses it.

**Uses.** Claude Opus 5.5 wrote most of the project's 7,100 lines of Python: the data pipeline, the JSON-logging module, the MCP server, the analysis script and most tests. I also used it for debugging, for drafting the documentation, and for drafting this statement and my peer review. The research question was mine, as was every decision to accept, change or reject AI output. The datasets and the evaluation protocol, including the 1.36 kcal/mol success threshold, were developed with Claude's help. AlphaFold DB is different: it supplies physics inputs. Six of the sixteen AF-ΔΔG features come from it (pLDDT, windowed pLDDT, burial, relative position and two AlphaMissense scores), so it directly shapes the reported RMSE.

**Verification.** No reported number was written by an LLM. Every value is computed by committed code from data pinned by SHA-256 checksums, and reference values were extracted by script from the API records. Four checks back this up. The Week 8 ridge baseline is rebuilt on every run and matches the frozen Week 8 predictions exactly. `analysis_ly.py` reproduces the Assignment 9 notebook to 3 × 10⁻¹⁶. `make check-repro` gives byte-identical outputs in two runs. The notebook re-checks all 46 quoted numbers. AI-written code was also tested offline against recorded API responses. The JSON logs record every tool call, and querying them is how BUG-001 and BUG-002 were found.

**Limitations.** First, AI-written tests can share the blind spots of AI-written code. In BUG-005, a test's fake object repeated the code's own wrong assumption (an MCP SDK v1 field name), so the test passed while the logging was wrong. Only a check against the real SDK caught it. BUG-001, which gave one training variant the wrong residue's features, had passed every Assignment 9 check. BUG_LOG.md records both with their failure-mode category. Tests and logs only catch failures someone anticipated, so similar errors may remain. Second, the key result uses no LLM at run time: AF-ΔΔG does not beat the baseline (ΔRMSE = +0.030 kcal/mol, 95 % CI [−0.049, +0.093]). It does inherit AlphaFold's limits: the structures are predictions, not measurements, and 15 proteins have no usable model. Third, hosted models change and are retired, so the Claude outputs that shaped the code cannot be regenerated; the committed code, logs and tests are the record. As the Nature portfolio policy requires, Claude is not an author, and I take responsibility for all content.

### Where each statement can be checked

| Statement | Evidence in this repository |
|---|---|
| AlphaFold Monomer v2.0 pipeline | `toolUsed` field of the logged AlphaFold DB responses (`logs/mcp_server_ly.jsonl`, `logs/bug_evidence_ly.jsonl`; example in the README) |
| AlphaFold DB model files version 6 | README, "Sources and pins" ("pinned to model files **v6**"); `provenance_ly.json` ("AlphaFold DB v6 features") |
| AlphaMissense has no version number | `provenance_ly.json`: the source entry says "no version number exposed" |
| Claude Sonnet 5.5 at temperature 0, not used for any reported result | `eval_harness.py` lines 88–89; every committed harness run is `--mode tool` (`logs/harness_ly.jsonl`, `run_start`) |
| About 7,100 lines of Python | `find . -name "*.py" -not -path "./peer_review/*" \| xargs wc -l` gives 7,101 lines (the project code, without this week's review scripts) |
| Six of sixteen features from AlphaFold DB; the 1.36 kcal/mol threshold | `analysis_ly.py` line 74 (`AF_FEATURES`, 6) and `features_ly.py` (`FEATURES`, 10); threshold in `scoring_ly.py` (`SUCCESS_RMSE_KCAL`) |
| Reference values extracted by script | `ground_truth_ly.json`, field `_notes` |
| Baseline matches Week 8 exactly | REPRODUCIBILITY.md item 7 (max \|Δ\| = 0 kcal/mol; log step `analysis.check_week8_baseline`) |
| 3 × 10⁻¹⁶; byte-identical runs | README, "Relation to Assignments 7–9"; REPRODUCIBILITY.md; `results/reproducibility_check_ly.json` |
| 46 quoted numbers re-checked | README (`make notebook`, cell 6c) |
| BUG-001, BUG-002, BUG-005 (with failure-mode categories); the logs exposed BUG-001 and BUG-002; 15 proteins without a usable model | BUG_LOG.md |
| ΔRMSE = +0.030 [−0.049, +0.093] kcal/mol | `results/key_result_ly.md`, `results/key_result_ly.json` |

---

## Part 2. Peer review of `atm_nu_double_ratio` (author: Andrea Aguilar-Mayorga)

*Identical to `peer_review_ly_reviews_aguilar_mayorga.md`. Written to the course's Peer Code Review Rubric: categories A–D, labels `[blocking]` / `[suggestion]` / `[question]` / `[praise]`, and the rubric's summary template at the top.*

### Peer review summary

- **Reviewer:** Thanh Ly
- **Author / repository:** Andrea Aguilar-Mayorga / `github.com/Andrea-Mayorga/ai-physics-Aguilar-Mayorga-hwk1`, folder `atm_nu_double_ratio/`
- **Commit reviewed (SHA):** `da2c7bbd415ccb4820e1846decd491861c5a7a1d` ("Merge pull request #1", 26 Nov 2026)
- **Reproduction attempted:** yes, in part. Outcome:
  - **Install and tests:** on a fresh clone in a fresh virtual environment, `pip install -r requirements.txt` installed every pinned version without errors. I used Python 3.13.18; the README states 3.11. `make test` gave **28 passed** in 8.5 s.
  - **Main result:** `make reproduce` was not run in my review environment. Instead, an independent re-implementation of layer C, written from the README and the committed data (`peer_review/check_binning_ly.py`), reproduces all four committed R values to four decimals: 0.5952, 0.5718, 0.7012 and 0.6954.

| Category | Rating (0–3) | One-line justification |
|---|---|---|
| A. Reproducibility from README | 2 | One documented command, pinned requirements, committed data, runtime and API cost stated, and the tests pass in a fresh environment. Gaps: the SSH clone URL in the Quick start (A1), and committed outputs that come from a different environment than the pinned one (A2). |
| B. Seeds and API keys | 2 | Layer C draws no random numbers, and no secret is in the tree or the git history. `.env` is git-ignored and a missing key stops the run with a clear message. But there is no REPRODUCIBILITY.md (B2), the A₀ sampling settings are not explained (B1), and the committed figure changes on every run (B3). |
| C. Traceability of claims | 2 | `claim_trace.md` and the provenance record are exemplary. But the headline R_C depends at the 0.5–1.2 % level on how the prediction is averaged within each bin (C1), an effect larger than the quoted ±0.001 and a large part of the 2 % pass criterion. |
| D. AI tool documentation | 2 | The model under test is documented completely: ID, effort, SDK, prompts and answers (D2). The development-AI statement gives no model versions, no list of AI-generated files and no limitation, and there is no BUG_LOG.md (D1). |

#### Blocking issues

1. `src/atmflux/compare.py:18–23`. The bin average of the HKKM2014 prediction uses the grid points in the lower part of each Super-K bin. This shifts R_C by +0.5 % (sub-GeV) and −1.2 % (multi-GeV, 58 % of the 2 % window). Suggested fix: integrate the prediction over each clipped bin. Code, a test that fails today and the corrected values are in **C1**.

#### Top 3 findings (to discuss with the author)

1. **C1:** suggest settling the reference R_C before running the 45 agent requests, and stating its method systematic next to the 2 % tolerance.
2. **A2 + B4:** the committed results were produced with Python 3.12.2, NumPy 1.26.4 and Matplotlib 3.9.2, not the pinned stack, and no test compares a fresh run with the committed `R_values.json`. Suggest regenerating in the pinned environment and adding that test.
3. **D1 + B2:** suggest extending the AI use statement (model versions, which files are AI-generated, a limitation, BUG_LOG.md), and adding the REPRODUCIBILITY.md asked for in Week 10.

#### What works well

- **Experimental design.** The P / C / A layer separation, the rule that no tool computes R, and a pass criterion fixed in advance with a Wilson lower bound make a careful design for evaluating an agent.
- **Claim tracing.** `claim_trace.md` traces every quantitative claim to an output key and a test, lists the claims that are not yet traced, and corrects an earlier one (C2).
- **One-command reproduction.** `make reproduce` runs offline in under 2 s with no API key. Inputs are SHA-256-checked, and a run-time ν_e physics check catches unit and ν̄ mistakes (A4).
- **The model under test is fully recorded:** model ID, effort, SDK version, prompts, answers, thinking summaries and tokens. The results are interpreted with appropriate caution (D2).
- **Correct arithmetic.** An independent re-implementation reproduces the committed R values, so the unit conversions (m⁻² → cm⁻², Φ → E²Φ, ν + ν̄) and the bin-weight integrals are correct.

#### Key terms used in this review

- **R (double ratio):** (μ/e) measured ÷ (μ/e) predicted. It equals 1 if neutrinos do not oscillate.
- **Layers P, C and A:** P is the published R (Super-K 2005, Kamiokande 1994). C is Andrea's own code, which computes **R_C**, the reference ("truth"). A is the AI agent being evaluated, whose answer is **R_A**.
- **A₀:** the same AI model without tools, run as a baseline (15 answers).
- **Pass criterion:** a request passes if R_A is within 2 % of R_C, i.e. |R_A − R_C| / R_C ≤ 2 %.
- **Super-K spectra and HKKM2014 flux:** the measured neutrino spectra, and the predicted (Honda) flux they are compared with.
- **Sub-GeV and multi-GeV:** the two energy samples, 0.1–1.33 GeV and 1.33–30 GeV.
- **σ weighting:** the primary definition of R, which weights each neutrino by its energy as a stand-in for event counts.

---

### How this review was done

- **Code reviewed.** I read every file in `atm_nu_double_ratio/` at commit `da2c7bb`: the 10 modules in `src/atmflux/`, the 5 test files, `README.md`, `claim_trace.md`, `Makefile`, `requirements.txt`, `environment.yml`, `.gitignore`, `.env.example`, `data/provenance.json` and the committed `results/`.
- **Commands run.** I ran `make test` in a fresh pinned environment.
- **Secret check.** I searched the working tree and the full git history for `sk-`, `api_key`, `token`, `Bearer` and `ANTHROPIC_API_KEY=`.
- **Claims checked with my own scripts.** Every statement about run-time behaviour that `make test` does not cover was checked with a short independent script in `peer_review/`:
  - `check_binning_ly.py`: the layer-C re-implementation and the binning study behind C1;
  - `verify_claims_ly.py`: the NumPy and Matplotlib checks behind B3 and C3.

  Their outputs are saved next to them.
- **Permalinks.** All line numbers refer to commit `da2c7bb`. Permalink base: `https://github.com/Andrea-Mayorga/ai-physics-Aguilar-Mayorga-hwk1/blob/da2c7bbd415ccb4820e1846decd491861c5a7a1d/atm_nu_double_ratio/` followed by the path and `#L<start>-L<end>`.
- **AI disclosure:** this review was drafted with Claude Opus 5.5 (Anthropic), as allowed with disclosure. Every comment points to a specific line, and every number can be re-derived with the scripts in `peer_review/`.

**Labels** (from the rubric; every comment starts with one):

| Label | Meaning |
|---|---|
| `[blocking]` | A stranger cannot reproduce or trust the main result until this is fixed |
| `[suggestion]` | Would improve clarity, robustness or maintainability |
| `[question]` | I cannot tell whether this is a problem |
| `[praise]` | Something done well that others should copy |

---

### Inline comments

**Comment index.** Each comment starts with its rubric label, then gives what I observed, why it matters and a suggested fix.

| ID | Label | Location | What it is about |
|---|---|---|---|
| A1 | `[suggestion]` | `README.md` L33–34 | The clone command needs an SSH key and uses the old repository name |
| A2 | `[suggestion]` | `README.md` L59 | The committed results come from a different environment than the pinned one |
| A3 | `[suggestion]` | `src/atmflux/feasibility.py` L20–21 | Two scripts only work from one folder |
| A4 | `[praise]` | `src/atmflux/reproduce.py` L69–85 | Inputs are verified before anything is computed |
| B1 | `[question]` | `src/atmflux/baseline_a0.py` L90–96 | No temperature is set for the A₀ model calls |
| B2 | `[suggestion]` | `README.md` L155–159 | There is no REPRODUCIBILITY.md yet |
| B3 | `[suggestion]` | `src/atmflux/proposal_figure.py` L72 | The figure file changes on every run |
| B4 | `[suggestion]` | `tests/test_reproduce.py` L38–42 | No test compares a fresh run with the committed results |
| C1 | `[blocking]` | `src/atmflux/compare.py` L18–23 | The reference R_C depends on how the flux is averaged in each bin |
| C2 | `[praise]` | `claim_trace.md` L5–26 | Every claim is traced to its output and test |
| C3 | `[suggestion]` | `src/atmflux/reproduce.py` L99–101 | The ν_e sanity check lets NaN through |
| C4 | `[suggestion]` | `src/atmflux/reproduce.py` L116–138 | The R formula exists in two places |
| C5 | `[suggestion]` | `src/atmflux/data_pipeline_aguilar_mayorga.py` L405 | Downloads and failed API calls leave no JSON record |
| C6 | `[question]` | `README.md` L121 | What do the unfolded Super-K spectra assume? |
| D1 | `[suggestion]` | `README.md` L167–171 | The AI use statement needs versions, a file list and a limitation |
| D2 | `[praise]` | `src/atmflux/baseline_a0.py` L135–139 | The AI model under test is fully documented |
| D3 | `[suggestion]` | `tests/test_baseline_a0.py` L21 | The leak test can miss published values |

### A. Can I reproduce the main result from the README alone?

#### A1 · The clone command needs an SSH key and uses the old repository name

**Location:** `README.md` L33–34

**[suggestion]** The Quick start clones `git@github.com:Andrea-Mayorga/ai-physics-Aguilar-Mayorga.git`. A stranger can hit two snags here:

1. An SSH URL works only for someone with a GitHub account and an SSH key; everyone else gets `Permission denied (publickey)`.
2. The repository is now named `ai-physics-Aguilar-Mayorga-hwk1`. The old name still resolves, but only through GitHub's rename redirect, and that stops working if a repository with the old name is ever created.

**Why it matters.** This is the first command of the reproduction, and the rubric asks for a result reproducible "from the README alone, with no outside help".

**Suggested fix.** Would an HTTPS URL with the current name work for you? It needs no SSH key:

```bash
git clone https://github.com/Andrea-Mayorga/ai-physics-Aguilar-Mayorga-hwk1.git
cd ai-physics-Aguilar-Mayorga-hwk1/atm_nu_double_ratio
```

#### A2 · The committed results come from a different environment than the pinned one

**Location:** `README.md` L59 (with `results/run_log.jsonl` L1)

**[suggestion]** README L59 gives the SHA-256 of `R_values.json` (`044be30b…`) "with the pinned versions". The committed file does have that hash.

But the run that produced it used different versions, according to its own log (`results/run_log.jsonl` L1) and the committed PDF's metadata (`Producer: Matplotlib pdf backend v3.9.2`):

| | Produced the committed results | Pinned in `requirements.txt` / `environment.yml` |
|---|---|---|
| Python | 3.12.2 | 3.11.16 / 3.11 |
| NumPy | 1.26.4 | 2.4.6 |
| Matplotlib | 3.9.2 | 3.11.2 |

**Why it matters.** As written, the hash on L59 refers to an environment that did not produce the committed file, so a reviewer who follows the Quick start and gets a different hash cannot tell a bug from a NumPy difference. (The values themselves agree: my re-implementation matches them to four decimals, which is why this is a suggestion and not a blocking issue.)

**Suggested fix.**

- Could you regenerate `results/` inside the pinned environment (`conda env create -f environment.yml && make reproduce`) and commit that run's log? If that isn't practical, L59 could say which environment produced the hash.
- It might also help to record `scipy` and `matplotlib` versions in the `start` record (`reproduce.py` L151–152), so the log names the whole numerical stack.
- B4 suggests a test that compares values rather than bytes.

#### A3 · Two scripts only work from one folder

**Location:** `src/atmflux/feasibility.py` L20–21 (and `src/atmflux/proposal_figure.py` L26)

**[suggestion]** `DATA = Path("data")` and `RESULTS = Path("results")` are relative to the current directory. So `python -m atmflux.feasibility` only works when run from `atm_nu_double_ratio/`; from the repository root it stops with `FileNotFoundError`.

**Why it matters.** The rubric asks for no machine- or location-specific settings. Every entry point should run from a notebook, a CI job at the repository root, or a reviewer's shell.

**Suggested fix.** Could `feasibility.py` and `proposal_figure.py` reuse the pattern already in `reproduce.py` L42? That is, `PROJECT = Path(__file__).resolve().parents[2]`, with `DATA = PROJECT / "data"` and `RESULTS = PROJECT / "results"`.

#### A4 · Inputs are verified before anything is computed

**Location:** `src/atmflux/reproduce.py` L69–85 (with `README.md` L41–42)

**[praise]** This is what rubric A asks for:

- one documented command;
- runtime stated (under 2 s), no internet and no API key needed, and the API cost of the optional step stated (`make baseline`, about 1–3 USD);
- `verify_inputs` checks every input against its registered SHA-256 and a complete gzip decompression before computing anything;
- on a mismatch, the error names the URL to download the file from again.

A stranger can't silently compute R from a corrupted or truncated input. I'd like to copy this pattern.

---

### B. Are random seeds and API keys handled correctly?

#### B1 · No temperature is set for the A₀ model calls

**Location:** `src/atmflux/baseline_a0.py` L90–96

**[question]** `client.messages.stream(...)` sets no `temperature`. The rubric asks that LLM calls use temperature 0 or the lowest available setting.

- Is the default kept because adaptive thinking (`thinking={"type": "adaptive", ...}`, L93) does not allow changing the temperature?
- If so, one sentence saying so (README L159 or REPRODUCIBILITY.md, see B2) would answer the question every reader of the A₀ result will ask.
- If not, would `temperature=0` be possible here?

The model itself is pinned well: `claude-opus-5-5` (L25) matches README L14 and L49 and the model recorded for all 15 calls in `results/a0_baseline.json`.

**Why it matters.** "0 of 15 within 2 %" is a reported result, so a reader needs to know which sampling settings produced it, and whether a re-run is expected to differ.

**Suggested fix.** Whatever the answer, would you consider documenting the sampling setting and the reason for it next to `EFFORT` (L26), and in the `record` written at L135?

#### B2 · There is no REPRODUCIBILITY.md yet

**Location:** `README.md` L155–159

**[suggestion]** The "Randomness and secrets" section is clear, but there is no `REPRODUCIBILITY.md` listing every source of non-determinism, which the Week 10 brief and rubric B ask for. Most of the content already exists. A short file could list:

1. Layer C: no random numbers (checked by `test_output_is_deterministic`).
2. A₀ / agent sampling: model, effort, thinking mode, temperature (B1).
3. Upstream data: HEPData and Honda's page could change; mitigated by the SHA-256 registry.
4. Package versions: last-digit float differences (A2).
5. The figure's embedded timestamp (B3).
6. `tenacity` retry timing, which affects only the timing.

While there, `.env.example` L3 could say where to get a key (Anthropic Console → API keys); the rubric asks that it explain how to obtain each key.

**Why it matters.** A reviewer should find every source of run-to-run difference in one place, and know which ones can and cannot change a reported number.

**Suggested fix.** Would you be open to adding a `REPRODUCIBILITY.md` with the six items above, linked from the README?

#### B3 · The figure file changes on every run

**Location:** `src/atmflux/proposal_figure.py` L72

**[suggestion]** `fig.savefig(out_path, dpi=200)` writes the creation time into the PDF; the committed figure says `CreationDate: Wed Nov 25 18:18:34 2026 EST`. So every `make reproduce` writes new bytes to `results/R_comparison.pdf`, and `git status` shows a tracked file as modified even when nothing changed.

**Why it matters.** Rubric B: "two runs give identical output, or the differences are explained". After a clean reproduction the working tree should stay clean; otherwise `git diff` can't be used to show that the reproduction changed nothing. I checked with Matplotlib 3.11.2: two default saves differ, and with `CreationDate=None` they are byte-identical (`peer_review/verify_claims_output_ly.txt`).

**Suggested fix.** Could we pass `metadata={"CreationDate": None}`, as in `fig.savefig(out_path, dpi=200, metadata={"CreationDate": None})`? Setting `export SOURCE_DATE_EPOCH=0` in the Makefile's `reproduce` target would also work.

#### B4 · No test compares a fresh run with the committed results

**Location:** `tests/test_reproduce.py` L38–42

**[suggestion]** `test_output_is_deterministic` runs `run()` twice in the same process and compares the two files. That nicely proves there is no randomness or timestamp in the output.

However, it would still pass if a code change moved R_sub from 0.595 to 0.600, and `test_documented_values` checks only six numbers at ±5 × 10⁻⁴.

**Why it matters.** The paper and `claim_trace.md` cite the committed file. A test that ties a fresh run to it catches silent drift between the code and the committed numbers.

**Suggested fix.** What do you think about also comparing a fresh run with the committed file? Comparing numerically means last-digit NumPy differences won't break it:

```python
def test_fresh_run_matches_committed_results(tmp_path):
    fresh = run(out_dir=tmp_path, figure=False)
    committed = json.loads((DATA.parent / "results" / "R_values.json").read_text())

    def leaves(d, prefix=""):
        for key, value in d.items():
            if isinstance(value, dict):
                yield from leaves(value, f"{prefix}{key}.")
            elif isinstance(value, (int, float)):
                yield f"{prefix}{key}", value

    assert dict(leaves(fresh)) == pytest.approx(dict(leaves(committed)), rel=1e-9)
```

---

### C. Is every quantitative claim traceable to a specific output?

#### C1 · The reference R_C depends on how the flux is averaged in each bin

**Location:** `src/atmflux/compare.py` L18–23 (with `src/atmflux/double_ratio.py` L46–51)

**[blocking]** **In short:** the reference value R_C moves by up to 1.2 % depending on how the predicted flux is averaged inside each energy bin. That is more than half of the 2 % window used to grade the agent.

**How I found it.** I traced the main number, R_C, back from `claim_trace.md` row 1 through `reproduce.double_ratio_detail` and `double_ratio.integrate` to `compare.to_sk_bins`.

**How the bin average is sampled.** In `to_sk_bins`, the Honda prediction in each Super-K bin is the mean of the grid points with `lo <= log10(E) < hi` (L22–23).

- HKKM2014's grid is uniform in log E with a step of 0.05, and it lands on the Super-K edges.
- So every 0.2-dex bin averages the points at lo, lo + 0.05, lo + 0.10 and lo + 0.15: the lower edge is in, the upper edge is out.
- The average is therefore taken at about lo + 0.075 instead of the bin centre.

**The bias.** E²Φ falls with energy above about 0.3 GeV, so the per-bin prediction comes out high. Compared with the log-uniform bin mean:

- ν_μ: −0.9 % to +7.8 %;
- ν_e: −2.6 % to +8.5 %.

It grows with energy. Clipped bins (`double_ratio.py` L46–51) also reuse the full-bin average. Most of this cancels in μ/e, but not all of it.

**Why it matters.** R_C is the reference for the pass criterion |R_A − R_C| / R_C ≤ 2 % (README L17), and README L63 quotes it to ±0.001. Integrating the same Honda table exactly over each clipped bin gives:

| Sample, σ weighting | R_C committed | R_C exact integral | Shift | Share of the 2 % window |
|---|---|---|---|---|
| sub-GeV | 0.5952 | 0.5983 | +0.0031 (+0.5 %) | 26 % |
| multi-GeV | 0.7012 | 0.6931 | −0.0081 (−1.2 %) | 58 % |

Two other reasonable prescriptions land in between: a log-uniform bin mean gives 0.5984 / 0.6954, and evaluating at Super-K's own bin energy gives 0.5964 / 0.6964 (`peer_review/check_binning_output_ly.txt`).

So an agent that integrates the flux correctly could fail the 2 % test because of how the reference averages, not because of its own reasoning. That would bias the project's headline pass rate. The precondition still holds after the fix: the pulls against Super-K 2005 become 0.76σ (sub-GeV) and 0.07σ (multi-GeV) with uncorrelated errors.

**Suggested fix.** Here is one way to do it; I'm happy to discuss alternatives.

1. **Could we integrate the prediction over the clipped bin**, instead of multiplying a per-bin constant by the bin weight? In `double_ratio.integrate`, `expected += y_pred * w` (L51) would become a call to:

   ```python
   def predicted_integral(log_e, log_e2phi, a, b, k, n=400):
       """∫ Φ_pred(E) E^k dE from 10**a to 10**b GeV, with E²Φ interpolated linearly in log-log.

       log_e, log_e2phi: the Honda grid, log10(E / GeV) and log10(E²Φ / GeV cm⁻² s⁻¹ sr⁻¹).
       Uses Φ E^k dE = E²Φ · E^(k-1) · ln10 · d(log10 E).
       """
       x = np.linspace(a, b, n + 1)
       e2phi = 10.0 ** np.interp(x, log_e, log_e2phi)
       return np.trapezoid(e2phi * (10.0 ** x) ** (k - 1) * np.log(10), x)
   ```

   - `predict()` would return the grid `(log10 E, log10 E²Φ)` for each flavour.
   - Keep `to_sk_bins` for the ν_e sanity check and the feasibility plot, but compute it as the log-uniform bin mean, `predicted_integral(..., lo, hi, k=1) / (np.log(10) * (hi - lo))`.
   - With n = 400 the integral is exact to 5 × 10⁻⁸ on a power law. My re-implementation of exactly this change gives 0.5983, 0.5755, 0.6931 and 0.6885.

2. **A test that fails today (+4.1 %) and would pass after the fix:**

   ```python
   def test_bin_mean_is_unbiased_for_a_power_law():
       e = np.logspace(-1, 4, 101)                     # the HKKM2014 grid
       phi = e**-2.7 * 1e4                             # E²Φ = E^-0.7 after the m⁻² → cm⁻² factor
       exact = (10**0.42 - 10**0.28) / (0.7 * np.log(10) * 0.2)   # log-mean over [-0.6, -0.4]
       table = {"lo": np.array([-0.6]), "hi": np.array([-0.4])}
       assert to_sk_bins(e, phi, table)[0] == pytest.approx(exact, rel=1e-3)
   ```

3. **Updating the documented values.**
   - README L63–70, `claim_trace.md` rows 1–9 and `EXPECTED` in `tests/test_reproduce.py` L14 would need the new values.
   - It might also be worth storing the old-vs-new difference in `R_values.json` as a method systematic. Then the 2 % tolerance can be judged against it, and the agent's task template can state the same prescription.

#### C2 · Every claim is traced to its output and test

**Location:** `claim_trace.md` L5–26

**[praise]** Rubric C asks to follow one number backwards; this file does it for all 20 claims. For each claim it gives:

- the exact JSON key it comes from;
- the function that produces it;
- the test that checks it.

It also lists the claims from earlier documents that are not yet produced by code (L34–39), and corrects one (L30–32). Following it took me straight to the code behind C1. It's the clearest claim-to-output table I've seen in the course.

#### C3 · The ν_e sanity check lets NaN through

**Location:** `src/atmflux/reproduce.py` L99–101

**[suggestion]** The ν_e sanity check is a great safeguard. One gap: `(ratio < lo) | (ratio > hi)` is `False` for NaN, so a NaN ratio passes.

- **Where a NaN can come from.** `to_sk_bins` (`compare.py` L23) returns NaN for any bin that contains no Honda grid point, with only a RuntimeWarning.
- **Why it doesn't show today.** Every bin currently has at least 4 points, but a finer binning or a coarser flux table could change that.
- **What happens next.** The NaN would flow into R and be written to `R_values.json` as `NaN`. `json.dumps` accepts that by default, but it is not valid JSON.

I checked all three behaviours in `peer_review/verify_claims_output_ly.txt`.

**Why it matters.** Rubric C: cuts and dropped records must be visible, not silent. This check exists to stop exactly this kind of silent failure (README L94).

**Suggested fix** (applies whether or not C1 is adopted). Could the check also flag non-finite values, and could `to_sk_bins` refuse a bin with too few points?

```python
bad = np.where(~np.isfinite(ratio) | (ratio < lo) | (ratio > hi))[0]        # reproduce.py L101
...
if inside.sum() < 2:                                                         # compare.py, in to_sk_bins
    raise ValueError(f"Super-K bin [{lo}, {hi}] contains {inside.sum()} Honda grid points")
```

Optionally, `json.dumps(..., allow_nan=False)` at `reproduce.py` L178 would turn any remaining NaN into an error.

#### C4 · The R formula exists in two places

**Location:** `src/atmflux/reproduce.py` L116–138

**[suggestion]** `double_ratio_detail` re-implements the arithmetic of `double_ratio.double_ratio` (`double_ratio.py` L65–69), and the two copies feed different outputs:

- `R_values.json` comes from this copy;
- the figure (`proposal_figure.py` L56 and L59) calls `double_ratio()`.

**Why it matters.** Rubric C asks that each committed figure and number trace to its generating code. Today the two copies agree. But any future edit, C1 being the obvious one, has to be made twice. If one copy is missed, the figure and the JSON in the paper silently disagree, and no test compares them.

**Suggested fix.**

- Would it make sense to keep a single implementation? For example, `double_ratio(..., detail=True)` could return the dict of intermediates, and both `double_ratio_detail` and the figure would use it.
- Passing `sk, predicted` from `run()` into `make_figure` would also help; today `proposal_figure.main` re-reads and re-computes them (L41–45).
- If a refactor is too much for now, a test asserting that both give the same R and error for every sample and weighting would catch any drift.

#### C5 · Downloads and failed API calls leave no JSON record

**Location:** `src/atmflux/data_pipeline_aguilar_mayorga.py` L405 (with L149–163, L183–218)

**[suggestion]** **What is logged today.** The pipeline logs with `logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")`, which is plain text on the terminal. `fetch()` only logs retries, through `before_sleep_log`. A successful download, its duration and its HTTP status are not recorded per request, and no log of the pipeline run is committed; `provenance_aguilar_mayorga.json` records only the final state.

**Why it matters.** If a refresh fails halfway (HEPData answering 403 again, say), a reviewer cannot reconstruct what was fetched, from where, and when, without re-running. The same applies to `baseline_a0.ask()` (L87–105): an API error after the SDK's own retries stops the loop, and the failed call is not recorded in `a0_baseline.json`.

**Suggested fix.**

- Could `acquire()` write one JSON record per call, reusing `RunLog` from `reproduce.py` or python-json-logger's `JsonFormatter`? Each record would hold:
  - timestamp and URL;
  - cache hit or download;
  - bytes and SHA-256;
  - elapsed ms and success/failure.
- Committing that log next to the provenance file, and wrapping `ask()` so that a failed call is recorded with `status: "error"`, would make partial runs auditable.

#### C6 · What do the unfolded Super-K spectra assume?

**Location:** `README.md` L121 (with `src/atmflux/double_ratio.py` L3–4)

**[question]** README L121 notes that Richard et al. convert the unfolded event counts to flux with the *oscillated* HKKM11 flux (their Eqs. 3.7–3.8). I don't know their unfolding well, so this is a genuine question: does part of the ν_μ deficit in the "measured" spectrum come from the oscillation model used in that conversion, rather than being measured independently?

If so:

- R_C ≈ 0.6 and the C-vs-P precondition (README L27) would be partly true by construction;
- the Kamiokande 1994 comparison, which is independent as L74 says, would be the stronger validation.

**Why it matters.** It is the physics sanity check of rubric C: it decides how a reader should interpret both R_C and the precondition. It also bears on A₀: 8 of 15 answers assumed oscillation-corrected spectra, and part of that disagreement may be about the input rather than the model's reasoning.

**Suggested fix.** Could a short paragraph in "Physics definitions and approximations" state what the unfolded spectra assume? If possible, a bound on how much R would change with an unoscillated conversion flux would settle it.

---

### D. Is AI tool use documented?

#### D1 · The AI use statement needs versions, a file list and a limitation

**Location:** `README.md` L167–171

**[suggestion]** The AI use statement names Claude through claude.ai and Claude Code, and states that layer C uses no AI at run time, which is the most important point. The rubric notes the statement may still be a draft; against rubric D, I couldn't yet find:

1. **Model names and versions** for the development work. The model under test is versioned (`claude-opus-5-5`), but the models used in claude.ai and Claude Code are not.
2. **Which code is substantially AI-generated.** "Portions of this code" doesn't let a reader tell which files. Your Week 3 folder already did this well, with `ai_generated_oscillator_original.py`.
3. **How AI output was verified.** The statement says "checked by the tests"; it could name the specific checks: the 28 tests, the C-vs-P comparison and the ν_e sanity check.
4. **At least one genuine limitation.**
5. **A `BUG_LOG.md`** recording any AI-introduced bugs, with their failure-mode category.

**Why it matters.** Rubric D's top rating is "a reader can tell which results depend on AI output and how that output was verified". The ethics statement is also part of Homework 11.

**Suggested fix.** Would a short structure like this work, with your own facts filled in?

```markdown
**Development tools.** Claude <model, version> via claude.ai; Claude Code <version>, model <id> (Oct–Nov 2026).
**Substantially AI-generated:** <files>.  **Written by me, AI-reviewed:** <files>.
**Verification:** 28 offline tests; C vs published Super-K and Kamiokande R; ν_e sanity check; <…>.
**Limitations:** <e.g. tests written with the same assistant can share its blind spots>.
**AI-introduced bugs:** see BUG_LOG.md.
```

#### D2 · The AI model under test is fully documented

**Location:** `src/atmflux/baseline_a0.py` L135–139 (with `README.md` L119–121)

**[praise]** The AI system under test is documented to a standard others should copy:

- **What is recorded with every answer:** model ID, effort, thinking mode, SDK version, `max_tokens`, the full prompt template, the answers, the thinking summaries and the token usage.
- **Consistency:** the model ID in the code matches the README and the logged calls.
- **Prompts:** the prompts that produce the A₀ result are committed.
- **Honest reporting:** the README discloses that the run used SDK 1.6.0 rather than the pinned 1.8.0, and warns that `source_of_numbers` is a self-report and not evidence.

That covers four rubric-D items at once.

#### D3 · The leak test can miss published values

**Location:** `tests/test_baseline_a0.py` L21

**[suggestion]** This test guards the project's central rule that no AI system ever sees layer P. But the substrings `"0.60 "` and `"0.57 "` only match with a trailing space, so `0.60,`, `(0.57)` or `0.60` at the end of a line would slip through. I checked five such variants: the current test catches none of them, and the regex below catches all five, with no false positive on the real prompts.

**Why it matters.** If a published value is ever added to a prompt template, the test should fail regardless of the punctuation around it.

**Suggested fix.** Could the forbidden values be derived from `PUBLISHED` (`proposal_figure.py` L28–31)? Then the test stays in step when the PDG values are loaded from the `pdg` package:

```python
import re
from atmflux.proposal_figure import PUBLISHED

values = {f"{triple[0]:g}" for samples in PUBLISHED.values() for triple in samples.values()}
for value in values:   # "0.6" also catches "0.60" and "0.600", but not "0.65"
    assert not re.search(rf"(?<![\d.]){re.escape(value)}0*(?!\d)", prompt)
```

---

### Checklist against the rubric's requirements

| Requirement | Minimum | This review |
|---|---|---|
| Inline comments tied to a file and line number | 5 | 17 |
| Comments per rubric category | 1 each | A: 4, B: 4, C: 6, D: 3 |
| Blocking issues, each with a specific proposed fix | 1 | 1 (C1: code, a test, corrected values) |
| Overall summary from the template | 1 | Yes, at the top |
| At least one `[praise]` comment | 1 | 3 (A4, C2, D2) |
| Each comment has label, observation, why it matters, proposed fix | all | Yes; every fix is phrased as a suggestion or question, and the praise comments give the reason in place of a fix |

---

## Part 3. Responses to Andrea's review of my code (Step 3)

**Status as of 3 December 2026: Andrea Aguilar-Mayorga has not sent her review of my code, so there are no comments to respond to yet.**

- **When it is due:** Step 3 is due before Week 13 Meeting 1. It is graded in the Week 12 participation/reproducibility rubric, not in Week 11.
- **How I will respond, under the rubric:** every `[blocking]` comment fixed or answered with a written justification; every `[suggestion]` given a response (fixing is optional); every `[question]` answered.

| # | Reviewer comment (label, file:line) | My response | Change made (commit, file:line) | Status |
|---|---|---|---|---|
| — | No review received yet (as of 3 December 2026) | — | — | Waiting for Andrea's review |
