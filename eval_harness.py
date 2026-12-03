"""Week 8 Meeting 1 — Evaluation Harness for Your Project's AI Component

Runs every item in a ground-truth file through your Week 7 MCP server and
scores the answers against physical reference values, in physical units.

Goal: by the end of the workshop you should have a results table that puts
      your aggregate metric next to your worst single item, and one
      sentence on whether your project's claim survives.

Steps:
  1. Copy ground_truth_template.json to ground_truth_<lastname>.json and
     write 8-10 items for your own project (at least 2 'edge' items)
  2. Run the harness against your server (LLM + tools, the default)
  3. Complete the TODO in within_tolerance() for your domain
  4. Re-run after your partner adds 2 adversarial items

Usage:
    python eval_harness.py --server mcp_server_<lastname>.py \
        --truth ground_truth_<lastname>.json
    python eval_harness.py --server ... --truth ... --mode tool   # no LLM
    python eval_harness.py --mode tool --replay mcp_server/fixtures   # in-repo server, offline

Requirements:
    pip install mcp anthropic python-dotenv pint
    ANTHROPIC_API_KEY set in a .env file (only needed for --mode llm)

Changes made for my project (Thanh Ly, AF-ddG; Assignment 8):
  * within_tolerance(): the TODO is completed with the folding-free-energy rule
    (RT ln 10 at 298 K plus a sign rule) and now also receives the predicted
    value, which the sign rule needs.
  * mcp / dotenv are imported inside run(), so baseline_ly.ipynb can import the
    scoring functions (score_item, within_tolerance) with only pint installed.
  * 'field' may be a dotted path such as data.comparison.substitutions.0.plddt,
    because my Assignment 7 server wraps every result in an {ok, data, ...}
    envelope. A plain top-level key works exactly as before.

Changes made in Assignment 10 (observability and reproducibility):
  * every MCP tool call ("mcp.<tool>"), every LLM call ("llm.messages.create"),
    every item ("harness.item") and the run itself are logged as structured JSON
    through obs_ly.py (default file logs/harness_ly.jsonl, option --log): time,
    tool, sanitised arguments, output summary, elapsed ms, success/failure. The
    API key is never logged (obs_ly redacts it even if it appears in a message).
  * BUG-003 (non-reproducibility): the LLM was called without a temperature,
    i.e. at the API default 1.0, so two runs of the harness could give different
    answers and pass rates. It now uses temperature=0 (EVAL_TEMPERATURE, default 0)
    and logs the model, the temperature and the stop reason of every call.
  * BUG-004 (loop): when the agent was still asking for tools after the 8-round
    cap, answer_with_llm() returned "" and the item was scored "no answer", the
    same label as a model that refused. It now returns stop="loop_cap" and the
    item fails with "tool-use loop cap reached (8 rounds, N tool calls)".
  * --replay DIR passes the server's offline replay mode, so tool mode runs
    without network. --server and --truth default to this repository's copy of
    the Assignment 7 server (mcp_server/mcp_server_ly.py, which logs its own tool
    calls and HTTP requests to logs/mcp_server_ly.jsonl) and ground_truth_ly.json.
  * random.seed(42) and numpy.random.seed(42) are set at the top of the script.
  * MCP SDK v2 names the error flag of a tool result ``is_error`` (v1: ``isError``);
    both are read, so an error result is logged as a failure with either version.
"""

import argparse
import asyncio
import json
import logging
import math
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import obs_ly as obs  # noqa: E402  (Assignment 10: JSON logging of every tool call)

RANDOM_SEED = 42                     # Assignment 10, step 2: global seeds at the top of the script
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)          # numpy.random.seed(42); numpy is installed with requirements.txt
# Both global RNGs are seeded before anything else runs. The harness itself draws no random numbers,
# so these calls are a guard for library code; LLM randomness is controlled by TEMPERATURE below.


ureg = pint.UnitRegistry()

MODEL = os.environ.get("EVAL_MODEL", "claude-sonnet-5-5")
TEMPERATURE = float(os.environ.get("EVAL_TEMPERATURE", "0"))   # BUG-003: deterministic decoding
MAX_TOOL_ROUNDS = 8                                            # hard cap on tool-use rounds per item
DEFAULT_SERVER = HERE / "mcp_server" / "mcp_server_ly.py"
DEFAULT_TRUTH = HERE / "ground_truth_ly.json"
log = logging.getLogger("af_ddg.harness")
ANSWER_FORMAT = (
    "Use the available tools to answer. End your reply with one line of JSON "
    'of the form {"value": <number or string>, "unit": "<unit or empty>"} '
    "and nothing after it."
)


# ---------------------------------------------------------------------------
# Getting an answer: either the LLM chooses tool calls, or we call one directly
# ---------------------------------------------------------------------------

def _tool_schemas(tools) -> list[dict]:
    """Convert MCP tool descriptors to the Anthropic tools format."""
    return [
        {"name": t.name, "description": t.description or "",
         # mcp 1.x calls this inputSchema, mcp 2.x input_schema
         "input_schema": getattr(t, "input_schema", None) or t.inputSchema}
        for t in tools
    ]


def _result_text(mcp_result) -> str:
    """Flatten an MCP CallToolResult to a single string."""
    if not mcp_result.content:
        return "null"
    raw = mcp_result.content[0]
    return raw.text if hasattr(raw, "text") else json.dumps(str(raw))


def _is_error(mcp_result) -> bool:
    """Error flag of an MCP CallToolResult: ``is_error`` in SDK v2, ``isError`` in v1."""
    return bool(getattr(mcp_result, "is_error", None) or getattr(mcp_result, "isError", None))


def _mcp_summary(mcp_result) -> dict | str:
    """Output summary of an MCP tool call: the server's {ok, error, data} envelope, or the first 200 chars."""
    text = _result_text(mcp_result)
    try:
        env = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return obs.summarize(text)
    if not isinstance(env, dict):
        return obs.summarize(env)
    out = {"is_error": _is_error(mcp_result), "ok": env.get("ok"),
           "error": (env.get("error") or {}).get("code") if isinstance(env.get("error"), dict) else env.get("error"),
           "warnings": len(env.get("warnings") or [])}
    data = env.get("data")
    if isinstance(data, dict):
        out["data_keys"] = sorted(data)[:12]
    out["text_head"] = obs.summarize(text, limit=200)
    prov = env.get("provenance") or {}
    if isinstance(prov, dict):
        out["sources"] = obs.summarize(prov.get("sources"))
        out["replay_mode"] = prov.get("replay_mode")
    return out


async def call_mcp_tool(session, name: str, arguments: dict):
    """One MCP tool call, logged as a JSON 'mcp.<name>' tool call (failure if the server reports an error)."""
    with obs.tool_call(f"mcp.{name}", summarizer=_mcp_summary, **(arguments or {})) as call:
        result = await session.call_tool(name, arguments)
        call.output = result
        if _is_error(result):
            call.fail("MCPToolError", _result_text(result))
        return result


def _llm_summary(response) -> dict:
    """Output summary of an LLM call: stop reason, token usage, text head and requested tools."""
    blocks = list(getattr(response, "content", []) or [])
    usage = getattr(response, "usage", None)
    return {"stop_reason": getattr(response, "stop_reason", None),
            "model": getattr(response, "model", None),
            "usage": {k: getattr(usage, k, None) for k in ("input_tokens", "output_tokens")} if usage else None,
            "text": obs.summarize("".join(getattr(b, "text", "") for b in blocks)),
            "tool_use": [{"name": b.name, "input": obs.summarize(b.input)} for b in blocks
                         if getattr(b, "type", None) == "tool_use"][:5]}


def call_llm(client, *, messages, schemas, round_no: int):
    """One LLM call at TEMPERATURE (0 by default), logged as a JSON 'llm.messages.create' tool call."""
    last = messages[-1]["content"]
    last_text = last if isinstance(last, str) else json.dumps(last, default=str)
    with obs.tool_call("llm.messages.create", summarizer=_llm_summary, model=MODEL, temperature=TEMPERATURE,
                       max_tokens=1024, round=round_no, n_messages=len(messages),
                       tools=[t["name"] for t in schemas], last_message=last_text) as call:
        call.output = client.messages.create(
            model=MODEL, max_tokens=1024, temperature=TEMPERATURE, tools=schemas, messages=messages,
        )
        return call.output


async def answer_with_llm(session, client, schemas, question) -> tuple[str, int, str]:
    """Agentic loop as in Week 5. Returns (final text, number of tool calls, stop).

    ``stop`` is the model's stop reason, or ``"loop_cap"`` when the model was still
    asking for tools after MAX_TOOL_ROUNDS rounds (BUG-004: this used to be
    indistinguishable from an empty answer).
    """
    messages = [{"role": "user", "content": f"{question}\n\n{ANSWER_FORMAT}"}]
    n_calls = 0
    for round_no in range(1, MAX_TOOL_ROUNDS + 1):
        response = call_llm(client, messages=messages, schemas=schemas, round_no=round_no)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content
                           if hasattr(b, "text")), n_calls, str(response.stop_reason)
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            n_calls += 1
            mcp_result = await call_mcp_tool(session, block.name, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": _result_text(mcp_result)})
        messages.append({"role": "user", "content": results})
    log.warning("tool-use loop cap reached after %d rounds (%d tool calls)", MAX_TOOL_ROUNDS, n_calls)
    return "", n_calls, "loop_cap"


def _get_field(obj, path: str):
    """Follow a dotted path ('data.best_match.uniprot_accession'); integer
    parts index into lists ('substitutions.0.plddt')."""
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


async def answer_with_tool(session, item) -> str:
    """Call the item's tool directly and pull out one field as the answer."""
    text = _result_text(await call_mcp_tool(session, item["tool"],
                                            item.get("arguments", {})))
    value = _get_field(json.loads(text), item["field"]) if "field" in item else text
    return json.dumps({"value": value, "unit": item.get("unit", "")})


def parse_answer(text: str) -> dict | None:
    """Return the last {"value": ..., "unit": ...} object in the text."""
    for match in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            obj = json.loads(match)
        except json.JSONDecodeError:
            continue
        if "value" in obj:
            return obj
    return None


# ---------------------------------------------------------------------------
# Scoring: errors are reported in the reference unit, never as bare numbers
# ---------------------------------------------------------------------------

# Folding free energies (ddG). RT ln 10 at 298.15 K = 1.364 kcal/mol is the
# free-energy change that shifts the folding equilibrium constant tenfold.
RT_LN10 = (ureg.molar_gas_constant * 298.15 * ureg.kelvin * math.log(10)).to("kcal/mol")
DDG_TOLERANCE = round(RT_LN10.magnitude, 2) * ureg("kcal/mol")   # 1.36, as in the protocol
SIGN_RULE_MIN = 1.0 * ureg("kcal/mol")   # |ddG_ref| above which the sign must be right
ENERGY_PER_MOL = ureg.Unit("kcal/mol").dimensionality


def within_tolerance(item, error: float, predicted: float | None = None) -> bool:
    """Is an absolute error (in the item's unit) physically acceptable?

    Domain rule for ddG items (any energy-per-mole unit). Why: an error below
    RT ln 10 puts the predicted folding equilibrium constant within a factor of
    10 of experiment, and calling a measurably (|ddG| >= 1 kcal/mol)
    destabilising variant stabilising, or the reverse, flips the physical
    conclusion however small the error. This is the per-variant form of the
    success threshold in evaluation_protocol_ly.md.

    All other items (pLDDT, AlphaMissense scores, ...) use the item's own
    tolerance, as in the original harness.
    """
    unit = ureg.Unit(item.get("unit") or "")
    if unit.dimensionality == ENERGY_PER_MOL:
        if error > DDG_TOLERANCE.to(unit).magnitude + 1e-9:   # 1e-9: float round-off
            return False
        ref = item["value"]
        if (predicted is not None and abs(ref) >= SIGN_RULE_MIN.to(unit).magnitude
                and predicted * ref < 0):
            return False
        return True

    tol = item.get("tolerance", {"rel": 0.05})
    if "abs" in tol:
        return error <= tol["abs"]
    if "rel" in tol:
        return error <= tol["rel"] * abs(item["value"])
    if "sigma" in tol:
        return error <= tol["sigma"] * item["sigma"]
    raise ValueError(f"unknown tolerance {tol}")


def score_item(item, answer: dict | None) -> dict:
    """Compare one parsed answer to its reference value."""
    row = {"id": item["id"], "regime": item.get("regime", "typical"),
           "predicted": None, "error": None, "pull": None,
           "passed": False, "failure": None}
    if answer is None or answer.get("value") in (None, ""):
        row["failure"] = "no answer"
        return row
    row["predicted"] = f"{answer['value']} {answer.get('unit', '')}".strip()

    if item["kind"] == "exact":
        row["passed"] = (str(answer["value"]).strip().lower()
                         == str(item["value"]).strip().lower())
        row["failure"] = None if row["passed"] else "wrong value"
        return row

    try:
        predicted = ureg.Quantity(float(answer["value"]),
                                  answer.get("unit") or item["unit"])
        predicted = predicted.to(item["unit"]).magnitude
    except (pint.errors.DimensionalityError, pint.errors.UndefinedUnitError):
        row["failure"] = "unit error"
        return row
    except (ValueError, TypeError):
        row["failure"] = "not numeric"
        return row

    row["error"] = abs(predicted - item["value"])
    if item.get("sigma"):
        row["pull"] = (predicted - item["value"]) / item["sigma"]
    row["passed"] = within_tolerance(item, row["error"], predicted)
    row["failure"] = None if row["passed"] else "outside tolerance"
    return row


def report(truth, items, rows) -> None:
    """Print the per-item table, then aggregates overall and by regime."""
    units = {i["id"]: i.get("unit", "") for i in items}
    print(f"\nClaim: {truth.get('claim', '(none)')}\n")
    print(f"{'id':<24} {'regime':<8} {'predicted':<22} {'|error|':>14} "
          f"{'pull':>7}  result")
    for r in rows:
        err = (f"{r['error']:.4g} {units[r['id']]}"
               if r["error"] is not None else "-")
        pull = f"{r['pull']:+.1f}" if r["pull"] is not None else "-"
        result = "PASS" if r["passed"] else f"FAIL ({r['failure']})"
        if r.get("note"):
            result += f" [{r['note']}]"
        print(f"{r['id']:<24} {r['regime']:<8} {str(r['predicted'])[:22]:<22} "
              f"{err:>14} {pull:>7}  {result}")

    by_regime = defaultdict(list)
    for r in rows:
        by_regime["all"].append(r)
        by_regime[r["regime"]].append(r)
    print()
    for regime, group in by_regime.items():
        passed = sum(r["passed"] for r in group)
        print(f"pass rate [{regime}]: {passed}/{len(group)}")

    # MAE only makes sense within one unit, so group numeric items by unit
    by_unit = defaultdict(list)
    for r in rows:
        if r["error"] is not None:
            by_unit[units[r["id"]]].append(r["error"])
    for unit, errors in by_unit.items():
        print(f"MAE [{unit}]: {sum(errors) / len(errors):.4g} {unit} "
              f"(n={len(errors)}, worst {max(errors):.4g} {unit})")


async def evaluate_item(session, client, schemas, item, mode: str) -> dict:
    """Answer and score one ground-truth item; logged as a JSON 'harness.item' tool call."""
    with obs.tool_call("harness.item", id=item["id"], mode=mode, regime=item.get("regime", "typical"),
                       tool=item.get("tool"), arguments=item.get("arguments"),
                       question=item.get("question")) as call:
        stop = None
        try:
            if mode == "llm":
                text, n_calls, stop = await answer_with_llm(session, client, schemas, item["question"])
            else:
                text, n_calls = await answer_with_tool(session, item), 1
            row = score_item(item, parse_answer(text))
            if stop == "loop_cap":                                      # BUG-004: say why there is no answer
                row["failure"] = f"tool-use loop cap reached ({MAX_TOOL_ROUNDS} rounds, {n_calls} tool calls)"
        except Exception as exc:  # a crash is a result, not a stop
            row = score_item(item, None)
            row["failure"] = f"tool error: {type(exc).__name__}"
            n_calls = 0
        if mode == "llm" and n_calls == 0 and row["passed"]:
            row["note"] = "no tool call"
        row["n_tool_calls"] = n_calls
        row["stop"] = stop
        call.output = row
        if not row["passed"]:
            call.fail("ItemFailed", str(row["failure"]))
        return row


async def run(args) -> list[dict]:
    # Imported here so that the scoring functions above can be reused (e.g. by
    # baseline_ly.ipynb) without the MCP / LLM stack installed.
    from dotenv import load_dotenv
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    load_dotenv()
    with open(args.truth) as f:
        truth = json.load(f)
    items = truth["items"]
    if args.only:
        items = [i for i in items if i["id"] in args.only]

    client = None
    if args.mode == "llm":
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY not set. Add it to a .env file, "
                     "or use --mode tool.")
        client = anthropic.Anthropic()

    server_args = [args.server] + (["--replay", args.replay] if args.replay else [])
    server_params = StdioServerParameters(command=sys.executable, args=server_args)
    rows = []
    with obs.tool_call("harness.run", server=args.server, truth=args.truth, mode=args.mode, replay=args.replay,
                       model=MODEL if args.mode == "llm" else None,
                       temperature=TEMPERATURE if args.mode == "llm" else None) as run_call:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                with obs.tool_call("mcp.initialize", server=args.server) as call:
                    call.output = str(getattr(await session.initialize(), "serverInfo", ""))
                with obs.tool_call("mcp.list_tools", server=args.server) as call:
                    tools = (await session.list_tools()).tools
                    call.output = [t.name for t in tools]
                schemas = _tool_schemas(tools)
                for item in items:
                    if args.mode == "tool" and "tool" not in item:
                        print(f"[{item['id']}] skipped (no 'tool' for --mode tool)")
                        obs.event("item_skipped", f"{item['id']} skipped (no 'tool' for --mode tool)",
                                  id=item["id"], regime=item.get("regime"))
                        continue
                    row = await evaluate_item(session, client, schemas, item, args.mode)
                    rows.append(row)
                    print(f"[{item['id']}] {'PASS' if row['passed'] else 'FAIL'}")
        run_call.output = {"scored": len(rows), "passed": sum(r["passed"] for r in rows)}

    if not rows:
        sys.exit("No items were scored.")
    report(truth, items, rows)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nPer-item results written to {args.out}")
    return rows


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: seeds, JSON logging, then the asynchronous run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", default=str(DEFAULT_SERVER.relative_to(Path.cwd())
                                                if DEFAULT_SERVER.is_relative_to(Path.cwd()) else DEFAULT_SERVER),
                        help="path to the MCP server script (default: mcp_server/mcp_server_ly.py)")
    parser.add_argument("--truth", default=str(DEFAULT_TRUTH.relative_to(Path.cwd())
                                               if DEFAULT_TRUTH.is_relative_to(Path.cwd()) else DEFAULT_TRUTH),
                        help="path to ground_truth_<lastname>.json (default: ground_truth_ly.json)")
    parser.add_argument("--mode", choices=["llm", "tool"], default="llm",
                        help="llm: LLM chooses tool calls (default); "
                             "tool: call each item's tool directly")
    parser.add_argument("--only", nargs="*", help="run only these item ids")
    parser.add_argument("--out", help="write per-item results to this JSON")
    parser.add_argument("--replay", default=None,
                        help="start the server in offline replay mode with this fixtures folder")
    parser.add_argument("--log", default=str(HERE / "logs" / "harness_ly.jsonl"),
                        help="JSON Lines log of every tool call (default logs/harness_ly.jsonl)")
    args = parser.parse_args(argv)
    obs.setup_json_logging(args.log, run_name=f"harness-{args.mode}", console=False,
                           run_info={"model": MODEL if args.mode == "llm" else None,
                                     "temperature": TEMPERATURE if args.mode == "llm" else None,
                                     "max_tool_rounds": MAX_TOOL_ROUNDS,
                                     "random_seeds": {"python_random": RANDOM_SEED, "numpy_global": RANDOM_SEED}})
    try:
        rows = asyncio.run(run(args))
    except BaseException as exc:
        obs.finish_run("failure", error=f"{type(exc).__name__}: {exc}")
        obs.close_logging()
        raise
    obs.finish_run("success", scored=len(rows), passed=sum(r["passed"] for r in rows))
    obs.close_logging()
    print(f"JSON log of every tool call: {args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
