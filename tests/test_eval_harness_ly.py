"""Offline tests for the Assignment 10 changes to eval_harness.py (no API key, no MCP server needed).

A fake Anthropic client and a fake MCP session stand in for the real ones, so the
tests check exactly what the harness sends and logs:

* BUG-003: every LLM call is made with temperature=0 and logged with model and temperature;
* BUG-004: hitting the tool-use loop cap is reported as such, not as "no answer";
* every MCP tool call and LLM call is one JSON ``tool_call`` record; the API key never reaches the log.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp", reason="the MCP SDK is only needed for the harness: pip install -r mcp_server/requirements.txt")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import eval_harness as H  # noqa: E402
import obs_ly as obs  # noqa: E402

ITEM = {"id": "hbb-e7v-plddt", "question": "What is the pLDDT of residue 7 of P68871?", "kind": "numeric",
        "value": 96.56, "unit": "", "tolerance": {"abs": 0.05}, "regime": "typical"}
SCHEMAS = [{"name": "compare_sequence_to_alphafold", "description": "", "input_schema": {"type": "object"}}]
FAKE_KEY = "sk-ant-api03-" + "k" * 48


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _tool_use(i):
    return SimpleNamespace(type="tool_use", id=f"tu{i}", name="compare_sequence_to_alphafold",
                           input={"uniprot_accession": "P68871"})


class FakeClient:
    """Minimal stand-in for anthropic.Anthropic(): records the kwargs of every messages.create call."""

    def __init__(self, responses):
        self.responses, self.calls = iter(responses), []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content, stop = next(self.responses)
        return SimpleNamespace(content=content, stop_reason=stop, model=kwargs["model"],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


class FakeSession:
    """Minimal MCP ClientSession: answers every call_tool with an {ok, data} envelope.

    The result is the SDK's real ``mcp.types.CallToolResult`` (v2 field ``is_error``), so the
    tests see exactly the object a real session returns.
    """

    def __init__(self, is_error=False):
        self.is_error, self.calls = is_error, []

    async def call_tool(self, name, arguments):
        from mcp.types import CallToolResult, TextContent
        self.calls.append((name, arguments))
        env = ({"ok": False, "error": {"code": "NOT_FOUND", "message": "no model"}} if self.is_error else
               {"ok": True, "data": {"comparison": {"substitutions": [{"plddt": 96.56}]}},
                "provenance": {"sources": ["https://alphafold.ebi.ac.uk/api/prediction/P68871"]}})
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(env))], is_error=self.is_error)


@pytest.fixture
def jsonlog(tmp_path):
    path = tmp_path / "harness.jsonl"
    obs.setup_json_logging(path, run_name="harness-test", console=False)
    yield path
    obs.close_logging()


def _calls(path, tool):
    return [r for r in obs.read_jsonl(path) if r.get("event") == "tool_call" and r["tool"] == tool]


def test_llm_calls_use_temperature_zero_and_every_call_is_logged(jsonlog):
    client = FakeClient([([_tool_use(1)], "tool_use"),
                         ([_text('The pLDDT is 96.56.\n{"value": 96.56, "unit": ""}')], "end_turn")])
    session = FakeSession()
    row = asyncio.run(H.evaluate_item(session, client, SCHEMAS, ITEM, "llm"))
    assert row["passed"] and row["n_tool_calls"] == 1 and row["stop"] == "end_turn"
    assert [c["temperature"] for c in client.calls] == [0.0, 0.0]          # BUG-003 fixed
    llm = _calls(jsonlog, "llm.messages.create")
    assert len(llm) == 2 and all(r["args"]["temperature"] == 0.0 and r["args"]["model"] == H.MODEL for r in llm)
    assert llm[0]["output_summary"]["stop_reason"] == "tool_use"
    assert llm[0]["output_summary"]["tool_use"][0]["name"] == "compare_sequence_to_alphafold"
    mcp = _calls(jsonlog, "mcp.compare_sequence_to_alphafold")
    assert len(mcp) == 1 and mcp[0]["args"] == {"uniprot_accession": "P68871"} and mcp[0]["status"] == "success"
    item = _calls(jsonlog, "harness.item")[0]
    assert {r["parent_id"] for r in llm + mcp} == {item["call_id"]}
    for r in llm + mcp + [item]:
        assert all(f in r for f in obs.REQUIRED_TOOL_FIELDS)


def test_loop_cap_is_reported_as_a_loop_not_as_no_answer(jsonlog):
    client = FakeClient([([_tool_use(i)], "tool_use") for i in range(20)])
    row = asyncio.run(H.evaluate_item(FakeSession(), client, SCHEMAS, ITEM, "llm"))
    assert not row["passed"] and row["stop"] == "loop_cap"
    assert row["failure"].startswith(f"tool-use loop cap reached ({H.MAX_TOOL_ROUNDS} rounds")
    assert len(client.calls) == H.MAX_TOOL_ROUNDS and row["n_tool_calls"] == H.MAX_TOOL_ROUNDS
    item = _calls(jsonlog, "harness.item")[0]
    assert item["status"] == "failure" and "loop cap" in item["error"]["message"]


def test_mcp_error_result_is_logged_as_failure(jsonlog):
    asyncio.run(H.call_mcp_tool(FakeSession(is_error=True), "compare_sequence_to_alphafold",
                                {"uniprot_accession": "O00000"}))
    rec = _calls(jsonlog, "mcp.compare_sequence_to_alphafold")[0]
    assert rec["status"] == "failure" and rec["error"]["type"] == "MCPToolError"
    assert rec["output_summary"]["error"] == "NOT_FOUND" and rec["output_summary"]["ok"] is False
    assert rec["output_summary"]["is_error"] is True


def test_api_key_never_reaches_the_log(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    path = tmp_path / "k.jsonl"
    obs.setup_json_logging(path, run_name="harness-test", console=False)
    try:
        client = FakeClient([([_text(f"my key is {FAKE_KEY}\n" + '{"value": 96.56, "unit": ""}')], "end_turn")])
        item = dict(ITEM, question=f"Use api_key={FAKE_KEY} to answer: {ITEM['question']}")
        asyncio.run(H.evaluate_item(FakeSession(), client, SCHEMAS, item, "llm"))
    finally:
        obs.close_logging()
    text = path.read_text()
    assert FAKE_KEY not in text and obs.REDACTED in text


def test_tool_mode_uses_the_items_tool_and_field(jsonlog):
    item = dict(ITEM, tool="compare_sequence_to_alphafold", arguments={"uniprot_accession": "P68871"},
                field="data.comparison.substitutions.0.plddt")
    session = FakeSession()
    row = asyncio.run(H.evaluate_item(session, None, SCHEMAS, item, "tool"))
    assert row["passed"] and session.calls == [("compare_sequence_to_alphafold", {"uniprot_accession": "P68871"})]
    assert len(_calls(jsonlog, "mcp.compare_sequence_to_alphafold")) == 1
