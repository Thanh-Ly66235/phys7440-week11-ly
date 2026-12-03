# BUG_LOG — AF-ΔΔG pipeline (Assignment 10)

**Thanh Ly** · PHYS 7440 · Week 10

Five bugs were found and fixed this week. **BUG-001 is the main one**: it silently changed the training data of AF-ΔΔG. BUG-002 silently mislabelled five test variants. BUG-003 and BUG-004 are in the LLM evaluation harness. BUG-005 was in this week's own new logging code and was caught by re-checking it against the real MCP SDK.

Line numbers refer to **Assignment 9** (`../Assignment 9/…`, before the fix) and to **this folder** (after the fix). Failure-mode categories use the class taxonomy: *silent failure, hallucination, context overflow, loop, non-reproducibility*.

| ID | Category | File | Affected lines (before → after) | Effect on the data / result |
|---|---|---|---|---|
| BUG-001 | **silent failure** | `data_pipeline_ly.py` | 843–861, 985–986, 1001 → 902–941, 1094–1102 | 1 training variant had the wrong residue's structural features. AF-ΔΔG RMSE 1.5688 → 1.5677 kcal/mol. |
| BUG-002 | **silent failure** (and non-reproducibility) | `data_pipeline_ly.py` | 1016–1029, 1162, 1169–1170 → 125, 1122–1149, 1302–1321 | 5 test variants wrongly flagged as numbering mismatches. The choice of model depended on the order of the API response. No change in RMSE. |
| BUG-003 | **non-reproducibility** | `eval_harness.py` | 85–87 → 89, 173–183 | LLM answers were sampled at temperature 1.0, so pass rates could change between runs. |
| BUG-004 | **loop** | `eval_harness.py` | 84, 101 → 90, 186–211, 369–370 | A tool-use loop that hit the 8-round cap was scored as "no answer". |
| BUG-005 | **silent failure** | `eval_harness.py` | first Assignment 10 version → 123–125, 151–158 | An MCP tool error would have been logged as `status: success`. Caught before any affected run was committed. |

How they were found: the new JSON log (`logs/pipeline_ly.jsonl`) can be queried. The records that exposed BUG-001 and BUG-002 are kept in `logs/bug_evidence_ly.jsonl`, an excerpt of the first instrumented run, made **before** the fixes. The regression tests use the real API responses that triggered the bugs (`tests/fixtures/bugs/`).

---

## BUG-001 — Non-linear SIFTS segments: a coincidental wild-type match put a variant on the wrong residue

**Category: silent failure.** A wrong value entered the training data. It looked plausible, passed every check and raised no error or warning.

### Description

S2648 gives mutations in **PDB author numbering**. The pipeline converts them to UniProt numbering with PDBe SIFTS. Each SIFTS segment maps a run of residues onto a UniProt range. The code applied **one offset**, `unp_start − author_start`, to every residue of the segment. It then accepted the position if the wild-type residue matched the UniProt sequence there.

A single offset is only valid if the author numbering has no gaps or insertions inside the segment, i.e. if the author span equals the UniProt span. That is not true for homology numbering (1AMQ uses pig aspartate-aminotransferase numbering), for Kabat insertions (antibody 1LVE has residues 27A–27F), or for other numbering gaps and insertion codes (1HK0, 1TPK, 1BLC, 3PGK).

In most such cases the wrong offset puts a different amino acid under the mutation. The wild-type check then flags it. Those 34 variants were already logged as mismatches and excluded. The check fails silently, however, when the wrong offset lands on **the same amino acid by coincidence**. That is what happened to:

> **S2648:1360 — γD-crystallin, PDB 1HK0 chain X, L145A** (UniProt P07320).
>
> - The SIFTS segment maps author residues 1–174 onto UniProt 2–174. The author span (173) is not the UniProt span (172), so the offset drops from +1 to 0 somewhere in the chain.
> - UniProt residues 145 and 146 are both leucine, so offsets 0 and +1 both "match". The code took the segment offset +1 and stored **L146A**, `wt_check = match`.
> - The neighbours Q143A and M147A fit only offset 0, so residue 145 is almost certainly UniProt 145.
> - The variant entered the AF-ΔΔG training set with the pLDDT (98.5), burial (20 Cβ neighbours) and AlphaMissense score (0.778) of **residue 146**.

### Affected lines

| File (version) | Lines | What they do |
|---|---|---|
| `../Assignment 9/data_pipeline_ly.py` | 843–861 | `SiftsSegment.offset` defines one offset per segment and assumes linear numbering. |
| `../Assignment 9/data_pipeline_ly.py` | 985–986 | `pos, method = n + seg.offset, "SIFTS segment offset"` applies it to every residue. |
| `../Assignment 9/data_pipeline_ly.py` | 1001 | `row.update(position_uniprot=pos, …)` accepts any wild-type match, even an ambiguous one. |
| `data_pipeline_ly.py` (fixed) | 902–941 | New `SiftsSegment.is_linear` and `SiftsSegment.offset_window()`. |
| `data_pipeline_ly.py` (fixed) | 1094–1102 | Ambiguity check before a position is accepted. |

### Fix applied

1. `SiftsSegment.is_linear` is true only if the author span equals the UniProt span.
2. `SiftsSegment.offset_window()` lists the offsets that occur inside the segment, from the offset at its start to the offset at its end. For 1HK0 these are 0 and 1.
3. In a **non-linear** segment, a position is accepted only if its offset is the **only** offset in the window that puts the wild type on the UniProt sequence. If several offsets fit, the residue is left unmapped. The sentinel is kept, `numbering_map` says `unmapped (ambiguous offset in a non-linear SIFTS segment)`, and the reason is logged as a `missing_field` event with the SIFTS URL:

```python
if seg is not None and not seg.is_linear and seq:            # BUG-001: no coincidental matches
    fits = [k for k in seg.offset_window() if 0 < n + k <= len(seq) and seq[n + k - 1] == row["wt"]]
    if (pos - n) in fits and len(fits) > 1:
        row["numbering_map"] = "unmapped (ambiguous offset in a non-linear SIFTS segment)"
        mlog.record(vid, ["position_uniprot", "mutation_uniprot"], url, "... offsets [0, 1] all put wild type L ...")
        continue
```

The fix is deliberately conservative. It removes mappings that cannot be told apart from a coincidence, but it does not create new ones: the 34 flagged mismatches stay excluded. Recovering them safely needs the residue-level SIFTS mapping. That is next week's step, because the window argument assumes the offset changes monotonically, which Kabat numbering does not guarantee. Only 6 of the 129 chains with a SIFTS mapping contain a non-linear segment (1AMQ, 1BLC, 1HK0, 1LVE, 1TPK, 3PGK). Every other chain behaves exactly as before, including the 30 chains whose segments start at an unobserved residue, which the chain-wide offset vote handles.

### Verification

- `tests/test_assignment10_ly.py::test_bug001_ambiguous_offset_in_nonlinear_segment_is_not_mapped` uses the real PDBe SIFTS response for 1HK0 and the real P07320 sequence. L145 is now unmapped and logged. F56 and I81, which have unique fits, are still mapped to 57 and 82.
- `test_bug001_linear_segments_are_untouched` checks that linear segments map as before.
- The pipeline's own table diff (`provenance_ly.json → reproducibility.differences_from_previous_table`) shows that this fix changed exactly **one row**, S2648:1360.

### Effect on the result

| | before the fix (Assignment 9) | after the fix |
|---|---|---|
| S2648 variants with AlphaFold features | 2296 | **2295** |
| CV RMSE of AF-ΔΔG on S2648 (kcal/mol) | 1.278 | 1.281 |
| S669 RMSE of AF-ΔΔG (kcal/mol) | 1.5688 | **1.5677** |
| ΔRMSE vs baseline [95 % CI] | +0.031 [−0.053, +0.099] | **+0.030 [−0.049, +0.093]** |

The conclusion is unchanged: AF-ΔΔG is not better than the baseline. The training set is now free of this error.

---

## BUG-002 — AlphaFold DB record choice: isoform fallback and dependence on the API response order

**Category: silent failure**, with a **non-reproducibility** component.

### Description

`choose_afdb_record()` picks one record from the AlphaFold DB `/api/prediction/{accession}` response. It had two defects, and `fetch_prediction()` added a third.

1. **Isoform fallback.** The code was `sorted(exact or records, key=rank)[0]`. When no record carries exactly the requested accession, it falls back to *any* record. For **dystrophin P11532** (3685 residues, too long to be modelled) the response contains only 14 isoform models (P11532-2 … P11532-18). The code took **AF-P11532-9-F1, a 525-residue isoform**, and used its sequence as "the UniProt sequence". The S669 variant **K18N** was therefore flagged as a numbering mismatch: isoform 9 has Pro at position 18, while the canonical sequence has Lys. Had the residue happened to match, the variant would silently have received the structure of a different protein isoform.
2. **No total order.** The sort key (provider, fragment, monomer, version) tied for all five models of **Rous sarcoma virus Gag P03322**. These are third-party ColabFold segment models from provider VR3D, covering residues 1–155, 178–239, 240–479, 489–577 and 1–701. `sorted()` is stable, so the code took whichever record the API listed first: **AF-0000000365763033, residues 489–577**. The choice of model therefore depended on the order of the API response. If EBI reordered its results, the same code on the same data would give a different table.
3. **A segment taken as the whole protein.** `fetch_prediction()` then stored that record's 89-residue `uniprotSequence` as the full sequence numbered from 1. All four S669 variants of P03322 (D394Y, F406Y, I429V, R424W) were flagged as mismatches, although their wild types match the real UniProt sequence.

The JSON log made this visible. The `pipeline.fetch_prediction` record of every accession now reports `chosen_record_accession`, `provider`, `uniprot_start` and `uniprot_end`. Filtering for `chosen_record_accession != accession` or `uniprot_start != 1` returned exactly these two accessions (see `logs/bug_evidence_ly.jsonl`).

### Affected lines

| File (version) | Lines | What they do |
|---|---|---|
| `../Assignment 9/data_pipeline_ly.py` | 1016–1029 | `choose_afdb_record()`, in particular line 1022 (`exact = …`) and line 1029 (`sorted(exact or records, …)`, the fallback and the tie). |
| `../Assignment 9/data_pipeline_ly.py` | 1162 | `pdata.record = choose_afdb_record(payload, acc)` accepts any record, from any provider. |
| `../Assignment 9/data_pipeline_ly.py` | 1169–1170 | `uniprotSequence` is used as the full sequence even when the record starts at residue 489. |
| `data_pipeline_ly.py` (fixed) | 125 | New constant `AFDB_PROVIDER = "GDM"`. |
| `data_pipeline_ly.py` (fixed) | 1122–1149 | `choose_afdb_record()` rewritten. |
| `data_pipeline_ly.py` (fixed) | 1302–1321 | `fetch_prediction()`: explicit reasons for rejected records (lines 1305–1314) and the full-sequence rule (line 1320). |

### Fix applied

- Only records of **exactly** the requested accession are eligible. If there are none, the function returns `None`, and the reason "no model of the canonical sequence of P11532; its 14 records model other sequences (…)" is logged for every affected variant.
- The ranking is a **total order**: provider, fragment, monomer, **coverage of the UniProt sequence**, start, version, then **entry ID** as the final tie-breaker. The choice no longer depends on the API order. For P03322, every one of the 120 permutations of the response gives the full-length model.
- Structural features come only from the **AlphaFold (GDM) v6** models the project is pinned to. A third-party model, such as ColabFold from VR3D, is rejected with an explicit reason instead of being mixed into the features: its pLDDT is calibrated differently, and its files are not version 6.
- `uniprotSequence` is used as the reference sequence only when the record starts at residue 1. Otherwise the existing UniProt FASTA fallback is used.

### Verification

- `test_bug002_isoform_models_are_never_used_for_the_canonical_accession` uses the real P11532 response.
- `test_bug002_choice_does_not_depend_on_api_order_and_needs_alphafold_models` uses the real P03322 response in all 120 orders.
- `test_bug002_alphafold_records_are_chosen_as_before` checks HBB and TP53: unchanged.
- Table diff: the 5 S669 rows change `wt_check` from `mismatch` to `match`. Their AlphaFold features are missing both before and after, because neither protein has a usable AlphaFold v6 model. `provenance_ly.json` now counts **15** accessions without a usable model (13 before), and the notebook's discussion was updated accordingly.
- The fix needs two UniProt FASTA files that the old code never requested (P11532, P03322). The committed table was built offline from the Assignment 9 cache, so its provenance records these two lookups as failed. Running `make data` online fills them in. The table content cannot change, because these rows already pass the wild-type check against the S669 file's own sequence and have no AlphaFold features.

### Effect on the result

None on the RMSE: these 5 test variants use the baseline prediction before and after, as the protocol requires when AlphaFold features are missing. The data-quality record is now correct. Before the fix, S669 appeared to contain 5 numbering errors that do not exist.

---

## BUG-003 — The LLM evaluation was sampled at temperature 1.0

**Category: non-reproducibility.**

**Description.** `answer_with_llm()` in `eval_harness.py` called `client.messages.create(model=MODEL, max_tokens=1024, tools=schemas, messages=messages)` without a `temperature`. The API therefore used its default of 1.0 and sampled every answer. Two runs of the Meeting 1 harness in LLM mode could choose different tools and produce different numbers and pass rates, and nothing recorded which sampling settings were used.

**Affected lines.**

- Before: `../Assignment 9/eval_harness.py` lines 85–87.
- After: `eval_harness.py` line 89 (`TEMPERATURE = float(os.environ.get("EVAL_TEMPERATURE", "0"))`) and lines 173–183 (`call_llm`, with `temperature=TEMPERATURE` on line 181).

**Fix applied.** Every LLM call now uses `temperature=0`, the lowest and most deterministic setting. It can only be changed explicitly, through `EVAL_TEMPERATURE`. The model, temperature, stop reason and token usage of every call are logged as an `llm.messages.create` tool call. Temperature 0 is still not bit-for-bit deterministic on a hosted model. The log therefore records each response (text and tool requests, first 200 characters), so any run can be audited afterwards. See REPRODUCIBILITY.md, item 11.

**Verification.** `tests/test_eval_harness_ly.py::test_llm_calls_use_temperature_zero_and_every_call_is_logged` uses a fake client that records the arguments of each call. Every call carries `temperature == 0.0`, and the log has one record per call.

---

## BUG-004 — Hitting the tool-use loop cap was scored as "no answer"

**Category: loop.**

**Description.** The agentic loop allows at most 8 tool-use rounds per item. When the model was still requesting tools after round 8, `answer_with_llm()` returned `""`. The item was then scored `failure: "no answer"`, the same label as a model that answers without the JSON line. A runaway tool loop was therefore indistinguishable from a formatting problem, and the number of tool calls it burned was not reported.

**Affected lines.**

- Before: `../Assignment 9/eval_harness.py` line 84 (`for _ in range(8)`) and line 101 (`return "", n_calls`).
- After: `eval_harness.py` line 90 (`MAX_TOOL_ROUNDS = 8`), lines 186–211 (`answer_with_llm` returns `stop="loop_cap"`) and lines 369–370 (`evaluate_item` reports `tool-use loop cap reached (8 rounds, N tool calls)`).

**Fix applied.** `answer_with_llm()` now returns the stop reason as well as the text. At the cap it returns `"loop_cap"` and logs a warning. The item's failure states the cap and the number of tool calls, and the `harness.item` log record is marked `status: failure` with that message.

**Verification.** `test_loop_cap_is_reported_as_a_loop_not_as_no_answer`: a fake model that always requests a tool is stopped after exactly 8 LLM calls and 8 MCP calls, and the item fails with the loop-cap message.

---

## BUG-005 — MCP tool errors were logged as successes (MCP SDK v2 field name)

**Category: silent failure** in the new observability code. The log would have shown `status: success` for a tool call that failed, with no error raised anywhere.

**Description.** The first version of this week's harness logging decided whether an MCP tool call failed with `getattr(result, "isError", False)`. That is the attribute name of MCP SDK **v1**. The project pins `mcp==2.3.0`, whose `CallToolResult` names the flag `is_error`. `getattr` therefore always returned the default `False`. A tool call that the server answered with `ok: false` (for example `NOT_FOUND` or `INVALID_INPUT`) would have been written to `logs/harness_ly.jsonl` as a success. The output summary's `isError` field would also always have read `false`.

The unit test did not catch it: its fake MCP session returned `SimpleNamespace(isError=True)`, which repeated the same wrong assumption. The committed harness run was not affected, because all 6 of its items succeed. The bug was found while re-checking the code against the real SDK class: `CallToolResult.model_fields` lists `is_error`, and `isError` does not exist.

**Affected lines.**

- Before: the first Assignment 10 version of `eval_harness.py`, in `call_mcp_tool()` and `_mcp_summary()`.
- After: `eval_harness.py` lines 123–125 (new `_is_error()`, which reads `is_error` and falls back to `isError` for SDK v1), used by `call_mcp_tool()` (lines 151–158) and `_mcp_summary()`.

**Fix applied.**

- `_is_error()` reads both field names.
- The fake session in `tests/test_eval_harness_ly.py` now returns the SDK's real `mcp.types.CallToolResult(is_error=True)`, so the test exercises the same object a real session returns.
- As an independent check, the MCP server now logs every tool call itself (`logs/mcp_server_ly.jsonl`, tool `mcp_server.<name>`). An error envelope is a `failure` there no matter what the client does.

**Verification.**

- `test_mcp_error_result_is_logged_as_failure` fails on the old line and passes on the new one.
- `mcp_server/test_mcp_server_ly.py::test_stdio_subprocess_end_to_end` starts the real server, sends one valid and one invalid call, and checks that the server's log has `status: success` and `status: failure` (`INVALID_INPUT`) respectively.

