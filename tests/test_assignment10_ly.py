"""Offline tests for Assignment 10: JSON tool-call logging, secret redaction, and the bug fixes.

Run from the project folder:  python -m pytest -q

* Logging: every HTTP request (cached, live, retried or failed) is exactly one
  ``tool_call`` record with all required fields; retries and missing fields are
  linked to their call; secrets never reach the file; two identical runs give
  the same trace fingerprint.
* BUG-001 / BUG-002 regression tests use the **real** responses that exposed the
  bugs (tests/fixtures/bugs, copied verbatim from the pipeline cache, accessed
  2026-11-17): PDBe SIFTS for 1HK0 and AlphaFold DB records for P07320, P11532
  and P03322.
"""
from __future__ import annotations

import itertools
import json
import logging
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_pipeline_ly as dp  # noqa: E402
import obs_ly as obs  # noqa: E402
from test_data_pipeline_ly import _fake_services, _tiny_sources, make_fetcher  # noqa: E402

BUGS = Path(__file__).resolve().parent / "fixtures" / "bugs"


@pytest.fixture
def jsonlog(tmp_path):
    """A fresh JSON log for one test; yields its path and closes the handlers afterwards."""
    path = tmp_path / "logs" / "test.jsonl"
    obs.setup_json_logging(path, run_name="test", console=False)
    yield path
    obs.close_logging()


def _calls(path, tool=None):
    recs = obs.read_jsonl(path)
    return [r for r in recs if r.get("event") == "tool_call" and (tool is None or r["tool"] == tool)]


# --------------------------------------------------------------------------------------
# Step 1: structured JSON logging of every tool call
# --------------------------------------------------------------------------------------


def test_every_http_request_is_one_complete_json_record(tmp_path, jsonlog):
    state = {"flaky": 0}

    def handler(request):
        url = str(request.url)
        if url.endswith("/flaky"):
            state["flaky"] += 1
            if state["flaky"] == 1:
                raise httpx.ReadTimeout("simulated timeout", request=request)
        if url.endswith("/down"):
            return httpx.Response(503)
        if url.endswith("/missing"):
            return httpx.Response(404, json={})
        return httpx.Response(200, json={"ok": True})

    f = make_fetcher(tmp_path, handler)
    f.fetch("https://example.org/ok", "test")
    f.fetch("https://example.org/ok", "test")                 # cache hit: still a tool call
    f.fetch("https://example.org/missing", "test")
    f.fetch("https://example.org/flaky", "test")
    with pytest.raises(dp.UpstreamError):
        f.fetch("https://example.org/down", "test")
    obs.finish_run()
    calls = _calls(jsonlog, "http.get")
    assert len(calls) == 5
    for c in calls:
        for field in obs.REQUIRED_TOOL_FIELDS:
            assert field in c, field
        assert c["timestamp"].endswith("+00:00") and "T" in c["timestamp"]
    assert [c["output_summary"]["from_cache"] for c in calls[:2]] == [False, True]
    assert calls[2]["output_summary"]["status"] == 404 and calls[2]["status"] == "success"
    assert calls[3]["output_summary"]["attempts"] == 2
    down = calls[4]
    assert down["status"] == "failure" and down["error"]["type"] == "UpstreamError"
    assert down["output_summary"] is None
    retries = [r for r in obs.read_jsonl(jsonlog) if r.get("event") == "retry"]
    assert {r["parent_id"] for r in retries} == {calls[3]["call_id"], down["call_id"]}
    assert len([r for r in retries if r["parent_id"] == down["call_id"]]) == 4      # 5 attempts = 4 retries
    report = obs.check_log(jsonlog)
    assert report["complete_run"] and report["failed"] == 1


def test_secrets_are_redacted_everywhere(tmp_path, monkeypatch):
    key = "sk-ant-api03-" + "x" * 40
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    monkeypatch.setenv("MY_SERVICE_TOKEN", "plain-looking-secret-123")
    path = tmp_path / "s.jsonl"
    obs.setup_json_logging(path, run_name="test", console=False)
    try:
        with obs.tool_call("llm.messages.create", api_key=key, model="m",
                           url="https://api.example.org/v1?api_key=abc123&q=1",
                           headers={"Authorization": "Bearer abc.def.ghi", "x-api-key": key, "Accept": "json"},
                           prompt=f"my key is {key} and token plain-looking-secret-123") as call:
            call.output = {"text": f"echo {key}", "token": "t0k3n"}
        with pytest.raises(RuntimeError):
            with obs.tool_call("http.get", url="https://ok.org"):
                raise RuntimeError(f"401 for key {key}")
        logging.getLogger("af_ddg").warning("plain message mentioning %s", key)
    finally:
        obs.close_logging()
    text = path.read_text()
    for secret in (key, "abc123", "abc.def.ghi", "plain-looking-secret-123", "t0k3n"):
        assert secret not in text, secret
    assert text.count(obs.REDACTED) >= 7
    rec = _calls(path, "llm.messages.create")[0]
    assert rec["args"]["api_key"] == obs.REDACTED and rec["args"]["model"] == "m"
    assert rec["args"]["headers"]["Accept"] == "json"


def test_output_summary_is_first_200_chars_or_a_structured_dict(jsonlog):
    with obs.tool_call("t.text") as c:
        c.output = "A" * 1000
    with obs.tool_call("t.dict") as c:
        c.output = {"rmse": 1.23456789, "nested": {"x": [1, 2, 3]}, "many": list(range(100))}
    text, struct = _calls(jsonlog)
    assert text["output_summary"].startswith("A" * 200) and len(text["output_summary"]) < 230
    assert struct["output_summary"]["rmse"] == 1.23457
    assert struct["output_summary"]["many"] == {"type": "list", "len": 100, "head": [0, 1, 2]}


def test_nested_calls_form_a_tree(jsonlog):
    @obs.logged_tool("outer", include=["n"])
    def outer(n):
        for i in range(n):
            with obs.tool_call("inner", i=i) as c:
                c.output = i * i
        return n

    outer(3)
    recs = _calls(jsonlog)
    parent = next(r for r in recs if r["tool"] == "outer")
    kids = [r for r in recs if r["tool"] == "inner"]
    assert [k["parent_id"] for k in kids] == [parent["call_id"]] * 3
    assert parent["depth"] == 0 and {k["depth"] for k in kids} == {1}
    assert parent["args"] == {"n": 3} and parent["output_summary"] == 3


def test_pipeline_run_is_fully_traceable_and_reproducible(tmp_path, monkeypatch):
    s669_src, s669_body, s2648_src, s2648_body = _tiny_sources()
    monkeypatch.setattr(dp, "S669", s669_src)
    monkeypatch.setattr(dp, "S2648", s2648_src)
    monkeypatch.setattr(dp, "FILE_SOURCES", (s669_src, s2648_src))
    handler = _fake_services(s669_src, s669_body, s2648_src, s2648_body, {"n": 0})
    logs = []
    for i in range(3):                     # run 1 downloads, runs 2 and 3 are served from the cache
        path = tmp_path / f"run{i}.jsonl"
        obs.setup_json_logging(path, run_name="pipeline", console=False)
        dp.run(tmp_path, transport=httpx.MockTransport(handler), backoff_base=0.0, min_interval=0.0,
               check_upstream=False)
        obs.finish_run()
        obs.close_logging()
        logs.append(path)
    report = obs.check_log(logs[0])
    assert report["complete_run"] and report["tools"]["pipeline.run"] == 1
    http0, http1 = _calls(logs[0], "http.get"), _calls(logs[1], "http.get")
    assert http0 and [c["args"]["url"] for c in http0] == [c["args"]["url"] for c in http1]
    assert all(c["output_summary"]["from_cache"] for c in http1)   # second run: no network at all
    # every missing field event hangs under an existing tool call
    recs = obs.read_jsonl(logs[0])
    ids = {r["call_id"] for r in recs if r.get("event") == "tool_call"}
    missing = [r for r in recs if r.get("event") == "missing_field"]
    assert missing and all(r["parent_id"] in ids for r in missing)
    # identical code + identical (cached) inputs -> identical trace, apart from times and ids
    assert obs.trace_fingerprint(logs[1]) == obs.trace_fingerprint(logs[2])


# --------------------------------------------------------------------------------------
# BUG-001: non-linear SIFTS segment, coincidental wild-type match (real 1HK0 / P07320 data)
# --------------------------------------------------------------------------------------


def _rows(chain, mutations):
    rows = []
    for i, mut in enumerate(mutations):
        r = dp._empty_row()
        wt, n, ic, mt = dp.parse_mutation(mut)
        r.update(variant_id=f"T:{i}", protein=chain, wt=wt, mt=mt, _resnum=n, _icode=ic)
        rows.append(r)
    return rows


def test_bug001_ambiguous_offset_in_nonlinear_segment_is_not_mapped():
    sifts = json.loads((BUGS / "sifts_1hk0.json").read_text())
    seq = dp.choose_afdb_record(json.loads((BUGS / "prediction_P07320.json").read_text()), "P07320")["uniprotSequence"]
    seg = dp.parse_sifts(sifts, "1HK0", "X")[0]
    assert (seg.author_start, seg.author_end, seg.unp_start, seg.unp_end) == (1, 174, 2, 174)
    assert not seg.is_linear and list(seg.offset_window()) == [0, 1]
    rows = _rows("1HK0_X", ["F56A", "I81A", "L145A", "M147A", "Q143A"])
    mlog = dp.MissingFieldLog()
    dp.map_pdb_to_uniprot(rows, {"1HK0_X": [seg]}, {"P07320": seq}, {"1HK0_X": "https://sifts/1hk0"}, mlog)
    by = {f"{r['wt']}{r['_resnum']}": r for r in rows}
    # the bug: L145 fits both offsets (seq[144] == seq[145] == 'L'); it used to be mapped to UniProt 146
    assert seq[144] == seq[145] == "L"
    assert by["L145"]["position_uniprot"] == dp.SENTINEL_INT
    assert by["L145"]["numbering_map"].startswith("unmapped (ambiguous offset")
    assert any(e["variant_id"] == by["L145"]["variant_id"] and "ambiguous" in e["reason"] for e in mlog.events)
    # unique fits at the segment offset are still mapped exactly as before
    assert (by["F56"]["position_uniprot"], by["F56"]["wt_check"]) == (57, "match")
    assert (by["I81"]["position_uniprot"], by["I81"]["wt_check"]) == (82, "match")
    # no new heuristic mappings: residues past the numbering gap stay flagged as mismatches (as in Assignment 9)
    assert by["M147"]["wt_check"] == "mismatch" and by["Q143"]["wt_check"] == "mismatch"


def test_bug001_linear_segments_are_untouched():
    seq = "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKL"
    seg = dp.parse_sifts({"1abc": {"UniProt": {"P68871": {"mappings": [{
        "chain_id": "A", "struct_asym_id": "A", "unp_start": 2, "unp_end": 91,
        "start": {"author_residue_number": 1}, "end": {"author_residue_number": 90}}]}}}}, "1ABC", "A")[0]
    assert seg.is_linear and list(seg.offset_window()) == [1]
    rows = _rows("1ABC_A", ["V1A", "L14A", "G15A"])          # seq has ...ALW..., segment offset +1 is exact
    dp.map_pdb_to_uniprot(rows, {"1ABC_A": [seg]}, {"P68871": seq}, {}, dp.MissingFieldLog())
    assert [r["position_uniprot"] for r in rows] == [2, 15, 16]


# --------------------------------------------------------------------------------------
# BUG-002: AlphaFold DB record choice (real P11532 and P03322 responses)
# --------------------------------------------------------------------------------------


def test_bug002_isoform_models_are_never_used_for_the_canonical_accession(tmp_path):
    payload = json.loads((BUGS / "prediction_P11532.json").read_text())
    assert len(payload) == 14 and not any(r["uniprotAccession"] == "P11532" for r in payload)
    assert dp.choose_afdb_record(payload, "P11532") is None          # used to return isoform P11532-9 (525 aa)
    f = make_fetcher(tmp_path, lambda req: httpx.Response(200, content=(BUGS / "prediction_P11532.json").read_bytes()))
    pdata = dp.fetch_prediction("P11532", f)
    assert pdata.record is None and pdata.sequence == ""
    assert "no model of the canonical sequence" in pdata.record_error and "P11532-" in pdata.record_error
    row = dict(dp._empty_row(), variant_id="S669:0073", uniprot_accession="P11532", wt="K", mt="N",
               position_uniprot=18, wt_check="match")
    mlog = dp.MissingFieldLog()
    dp.add_structure_features(row, pdata, mlog)
    assert row["plddt"] == dp.SENTINEL_FLOAT and "canonical" in mlog.events[0]["reason"]


def test_bug002_choice_does_not_depend_on_api_order_and_needs_alphafold_models(tmp_path):
    payload = json.loads((BUGS / "prediction_P03322.json").read_text())
    chosen = {dp.choose_afdb_record(list(p), "P03322")["entryId"] for p in itertools.permutations(payload)}
    assert chosen == {"AF-0000000365763029"}                       # the full-length model (1-701), whatever the order
    assert payload[0]["entryId"] != "AF-0000000365763029"           # the old code took payload[0] (residues 489-577)
    f = make_fetcher(tmp_path, lambda req: httpx.Response(200, content=(BUGS / "prediction_P03322.json").read_bytes()))
    pdata = dp.fetch_prediction("P03322", f)
    assert pdata.record is None and "third-party" in pdata.record_error and "VR3D" in pdata.record_error
    assert pdata.sequence == ""                                    # never an 89-residue segment numbered from 1


def test_bug002_alphafold_records_are_chosen_as_before():
    for acc, entry in (("P68871", "AF-P68871-F1"), ("P04637", "AF-P04637-F1")):
        payload = json.loads((ROOT / "tests" / "fixtures" / "afdb" / f"prediction_{acc}.json").read_text())
        assert dp.choose_afdb_record(payload, acc)["entryId"] == entry
