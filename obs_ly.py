"""Structured JSON logging for every tool call of the AF-ΔΔG project (Assignment 10) — Thanh Ly.

Why this module exists
----------------------
A pipeline that cannot be debugged from its logs is a black box. Every call
that leaves the current function's own arithmetic goes through
:func:`tool_call` (a context manager) or :func:`logged_tool` (a decorator), and
each one writes exactly **one JSON line** when it ends:

    {"timestamp": "2026-11-26T07:41:02.123456+00:00", "level": "INFO",
     "logger": "af_ddg.tool", "message": "tool_call http.get success 3.1 ms",
     "event": "tool_call", "run_id": "pipeline-20261126T074101Z-5f2c",
     "seq": 42, "call_id": "c000042", "parent_id": "c000040", "depth": 2,
     "tool": "http.get",
     "args": {"url": "https://alphafold.ebi.ac.uk/api/prediction/P04049", ...},
     "output_summary": {"status": 200, "bytes": 3121, "sha256": "…", "from_cache": true},
     "elapsed_ms": 3.112, "status": "success"}

Required fields (assignment 10, step 1): ``timestamp``, ``tool``, ``args``
(sanitised: API keys and other secrets are replaced by ``[REDACTED]``),
``output_summary`` (a structured dict, or the first 200 characters),
``elapsed_ms`` and ``status`` (``success`` / ``failure``). Failures also carry
``error = {type, message}``. ``call_id``/``parent_id``/``depth`` make the log a
tree, so a reviewer can follow one variant from the dataset file through the
SIFTS lookup to the AlphaFold DB request without running the code.

What counts as a tool call in this project
------------------------------------------
* every HTTP request to an external service (AlphaFold DB, PDBe SIFTS,
  UniProt, GitHub), including the ones served from the SQLite cache;
* every pipeline stage (download, normalise, map numbering, features, write);
* every MCP tool call and every LLM call of the evaluation harness;
* every model fit / predict / score / bootstrap / figure in the analysis.

Other events use the same JSON format: ``run_start`` and ``run_end`` (with the
tool-call counts), ``retry`` (tenacity backoff), ``missing_field`` (a sentinel
substitution) and plain progress messages.

Usage
-----
    import obs_ly as obs
    obs.setup_json_logging(Path("logs/x.jsonl"), run_name="pipeline")
    with obs.tool_call("http.get", url=url) as call:
        call.output = response            # summarised when the block ends
    @obs.logged_tool("analysis.fit")
    def fit(X, y): ...

The JSON formatter is ``pythonjsonlogger``'s ``JsonFormatter``
(``pip install python-json-logger``).
"""
from __future__ import annotations

import contextvars
import dataclasses
import datetime as dt
import functools
import hashlib
import inspect
import itertools
import json
import logging
import math
import os
import platform
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

try:                                         # python-json-logger >= 3.1
    from pythonjsonlogger.json import JsonFormatter
except ImportError:                          # pragma: no cover - python-json-logger 2.x
    from pythonjsonlogger.jsonlogger import JsonFormatter  # type: ignore

ROOT_LOGGER = "af_ddg"
TOOL_LOGGER = "af_ddg.tool"
SUMMARY_CHARS = 200            # "first 200 characters" rule of the assignment
REDACTED = "[REDACTED]"

tool_log = logging.getLogger(TOOL_LOGGER)

# ======================================================================================
# Sanitisation: no API key, token or password may ever reach a log file
# ======================================================================================

#: argument / header / dict-key names whose values are always secret
SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|apikey|access[_-]?key|secret|token|passw(or)?d|authori[sz]ation|bearer|cookie|"
    r"credential|private[_-]?key|session[_-]?id|signature)", re.IGNORECASE)
#: secret-looking substrings inside free text (URLs, error messages, prompts)
SECRET_VALUE_RES = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),                   # Anthropic API keys
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),                    # OpenAI-style keys
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),                # GitHub tokens
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                        # AWS access key IDs
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]+=*"),        # Authorization: Bearer ...
]
#: secret query parameters in URLs (?api_key=..., &token=...)
SECRET_QUERY_RE = re.compile(
    r"([?&](?:api[_-]?key|apikey|key|token|access_token|auth|signature|password)=)[^&#\s\"']+", re.IGNORECASE)

_env_secrets: list[str] = []


def _collect_env_secrets() -> None:
    """Remember the values of secret-named environment variables (e.g. ANTHROPIC_API_KEY).

    Any later occurrence of those exact strings in a log record is redacted, even
    if it does not look like a known key format (defence in depth).
    """
    _env_secrets.clear()
    for name, value in os.environ.items():
        if value and len(value) >= 8 and SECRET_KEY_RE.search(name):
            _env_secrets.append(value)


def sanitize_text(text: str) -> str:
    """Replace every secret-looking substring of ``text`` by ``[REDACTED]``."""
    for secret in _env_secrets:
        if secret in text:
            text = text.replace(secret, REDACTED)
    for rx in SECRET_VALUE_RES:
        text = rx.sub(REDACTED, text)
    return SECRET_QUERY_RE.sub(lambda m: m.group(1) + REDACTED, text)


def sanitize(obj: Any, _depth: int = 0) -> Any:
    """Recursively sanitise a JSON-like object: secret keys and secret-looking values are redacted."""
    if _depth > 8:
        return "…"
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, dict):
        return {str(k): (REDACTED if SECRET_KEY_RE.search(str(k)) and v not in (None, "", False)
                         else sanitize(v, _depth + 1)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, _depth + 1) for v in obj]
    return obj


# ======================================================================================
# Summaries: compact, JSON-safe descriptions of arguments and outputs
# ======================================================================================


def _truncate(text: str, limit: int = SUMMARY_CHARS) -> str:
    """First ``limit`` characters of ``text``, with the original length when cut."""
    return text if len(text) <= limit else f"{text[:limit]}… [{len(text)} chars]"


def _num(x: float) -> float | str | None:
    """JSON-safe float (NaN/inf become strings, everything else rounded to 6 significant digits)."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return str(x)
    return float(f"{x:.6g}")


def summarize(obj: Any, *, limit: int = SUMMARY_CHARS, _depth: int = 0) -> Any:
    """A structured, bounded, JSON-safe summary of any value.

    * scalars are kept (floats to 6 significant digits);
    * strings: the first ``limit`` characters;
    * bytes: length and SHA-256 prefix;
    * dicts: up to 15 keys, values summarised recursively (depth ≤ 3);
    * lists/tuples/sets: length plus the first 3 items;
    * numpy arrays, pandas Series/DataFrames: type, shape and simple statistics;
    * objects with a ``log_summary()`` method: that method's result;
    * dataclasses: their fields; anything else: ``<ClassName>``.
    """
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _num(obj)
    if isinstance(obj, str):
        return _truncate(sanitize_text(obj), limit)
    if isinstance(obj, (bytes, bytearray)):
        return {"type": "bytes", "bytes": len(obj), "sha256": hashlib.sha256(obj).hexdigest()[:16]}
    if isinstance(obj, Path):                    # relative to the working folder, so logs do not leak home paths
        try:
            return obj.resolve().relative_to(Path.cwd().resolve()).as_posix() or "."
        except ValueError:
            return "…/" + "/".join(obj.parts[-2:])
    if hasattr(obj, "log_summary") and callable(obj.log_summary):
        return obj.log_summary()
    if _depth >= 3:
        return f"<{type(obj).__name__}>"
    if isinstance(obj, dict):
        items = list(obj.items())
        out = {str(k): (REDACTED if SECRET_KEY_RE.search(str(k)) and v not in (None, "", False)
                        else summarize(v, limit=limit, _depth=_depth + 1)) for k, v in items[:15]}
        if len(items) > 15:
            out["…"] = f"{len(items) - 15} more keys"
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        seq = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else list(obj)
        if len(seq) <= 12 and all(v is None or isinstance(v, (str, int, float, bool)) for v in seq):
            return [summarize(v, limit=80, _depth=_depth + 1) for v in seq]       # short list of scalars: as is
        return {"type": type(obj).__name__, "len": len(seq),
                "head": [summarize(v, limit=80, _depth=_depth + 1) for v in seq[:3]]}
    mod = type(obj).__module__
    if mod.startswith("numpy"):
        import numpy as np
        if isinstance(obj, np.generic):
            return summarize(obj.item(), limit=limit, _depth=_depth)
        if isinstance(obj, np.ndarray):
            out: dict[str, Any] = {"type": "ndarray", "shape": list(obj.shape), "dtype": str(obj.dtype)}
            if obj.size and np.issubdtype(obj.dtype, np.number):
                finite = obj[np.isfinite(obj)] if np.issubdtype(obj.dtype, np.floating) else obj
                if finite.size:
                    out.update(min=_num(finite.min()), max=_num(finite.max()), mean=_num(finite.mean()))
                out["n_nan"] = int(np.isnan(obj).sum()) if np.issubdtype(obj.dtype, np.floating) else 0
            return out
    if mod.startswith("pandas"):
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            return {"type": "DataFrame", "rows": int(len(obj)), "columns": int(obj.shape[1]),
                    "column_names": [str(c) for c in obj.columns[:12]]}
        if isinstance(obj, pd.Series):
            return summarize(obj.to_numpy(), limit=limit, _depth=_depth) | {"type": "Series", "name": str(obj.name)}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {"type": type(obj).__name__} | {f.name: summarize(getattr(obj, f.name), limit=80, _depth=_depth + 1)
                                               for f in dataclasses.fields(obj)[:12]}
    return f"<{type(obj).__name__}>"


def summarize_args(fn: Callable, args: tuple, kwargs: dict, *, skip: Iterable[str] = (),
                   include: Iterable[str] | None = None) -> dict[str, Any]:
    """Bind a call's arguments to ``fn``'s signature and summarise each one (``self`` is dropped)."""
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
    except TypeError:
        return {"args": summarize(list(args)), "kwargs": summarize(kwargs)}
    skip = set(skip) | {"self", "cls"}
    keep = set(include) if include is not None else None
    out = {}
    for name, value in bound.arguments.items():
        if name in skip or (keep is not None and name not in keep):
            continue
        out[name] = REDACTED if SECRET_KEY_RE.search(name) and value else summarize(value)
    return out


# ======================================================================================
# The run context and the tool-call record
# ======================================================================================

_current: contextvars.ContextVar["ToolCall | None"] = contextvars.ContextVar("af_ddg_current_call", default=None)


class _RunState:
    """Identity and counters of the current run (one per process)."""

    def __init__(self) -> None:
        """Start with an anonymous run; :func:`setup_json_logging` names it."""
        self.run_id = "unconfigured"
        self.run_name = "unconfigured"
        self.started = time.perf_counter()
        self._seq = itertools.count(1)
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self.failures: Counter = Counter()
        self.elapsed_ms: Counter = Counter()

    def next_seq(self) -> int:
        """Thread-safe running number of tool calls in this run."""
        with self._lock:
            return next(self._seq)

    def reset(self, run_name: str, run_id: str) -> None:
        """Begin a new run: new id, counters back to zero."""
        self.__init__()
        self.run_name, self.run_id = run_name, run_id


RUN = _RunState()


class ToolCall:
    """One tool call. Use through :func:`tool_call`; set ``.output`` before the block ends."""

    def __init__(self, tool: str, args: dict[str, Any], summarizer: Callable[[Any], Any] | None = None,
                 level: int = logging.INFO):
        """Record the tool name and (already summarised) arguments; nothing is logged yet."""
        self.tool, self.args, self.summarizer, self.level = tool, sanitize(args), summarizer, level
        self.seq = RUN.next_seq()
        self.call_id = f"c{self.seq:06d}"
        parent = _current.get()
        self.parent_id = parent.call_id if parent else None
        self.depth = parent.depth + 1 if parent else 0
        self.output: Any = None
        self.status = "success"
        self.error: dict[str, str] | None = None
        self.extra: dict[str, Any] = {}
        self._t0 = 0.0
        self._token: contextvars.Token | None = None

    def fail(self, error_type: str, message: str) -> None:
        """Mark a call as failed without an exception (e.g. an MCP result with isError=true)."""
        self.status = "failure"
        self.error = {"type": error_type, "message": _truncate(sanitize_text(str(message)))}

    def __enter__(self) -> "ToolCall":
        """Start the clock and make this call the parent of nested calls."""
        self._token = _current.set(self)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        """Stop the clock, write the JSON record and re-raise any exception."""
        elapsed = (time.perf_counter() - self._t0) * 1000.0
        if self._token is not None:
            _current.reset(self._token)
        if exc is not None:
            self.status = "failure"
            self.error = {"type": type(exc).__name__, "message": _truncate(sanitize_text(str(exc)))}
        try:
            summary = self.summarizer(self.output) if self.summarizer else summarize(self.output)
        except Exception as sexc:                                   # a summary must never break the run
            summary = f"<summary failed: {type(sexc).__name__}>"
        summary = sanitize(summary)
        if len(json.dumps(summary, default=str)) > 2000:            # bounded size per record
            summary = _truncate(json.dumps(summary, default=str))
        RUN.counts[self.tool] += 1
        RUN.elapsed_ms[self.tool] += elapsed
        if self.status != "success":
            RUN.failures[self.tool] += 1
        record = {"event": "tool_call", "run_id": RUN.run_id, "seq": self.seq, "call_id": self.call_id,
                  "parent_id": self.parent_id, "depth": self.depth, "tool": self.tool,
                  "arguments": self.args,            # written as "args" (LogRecord reserves the name 'args')
                  "output_summary": summary, "elapsed_ms": round(elapsed, 3), "status": self.status}
        if self.error:
            record["error"] = self.error
        if self.extra:
            record.update(sanitize(self.extra))
        level = self.level if self.status == "success" else max(self.level, logging.WARNING)
        tool_log.log(level, "tool_call %s %s %.1f ms", self.tool, self.status, elapsed, extra=record)
        return False


def tool_call(tool_name: str, /, *, summarizer: Callable[[Any], Any] | None = None, level: int = logging.INFO,
              **args: Any) -> ToolCall:
    """Context manager for one tool call: ``with tool_call("http.get", url=u) as call: call.output = r``.

    Keyword arguments are the call's inputs (any names, including ``tool``); they
    are summarised and sanitised.
    """
    return ToolCall(tool_name, {k: (REDACTED if SECRET_KEY_RE.search(k) and v else summarize(v))
                                for k, v in args.items()}, summarizer, level)


def logged_tool(tool: str, *, summarizer: Callable[[Any], Any] | None = None, skip: Iterable[str] = (),
                include: Iterable[str] | None = None, level: int = logging.INFO) -> Callable:
    """Decorator: every call of the function becomes one logged tool call (sync or async).

    ``skip`` / ``include`` choose which arguments are logged (e.g. skip a client
    object); ``summarizer`` turns the return value into the output summary.
    """
    def deco(fn: Callable) -> Callable:
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args, **kwargs):
                with ToolCall(tool, summarize_args(fn, args, kwargs, skip=skip, include=include), summarizer, level) as c:
                    c.output = await fn(*args, **kwargs)
                    return c.output
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with ToolCall(tool, summarize_args(fn, args, kwargs, skip=skip, include=include), summarizer, level) as c:
                c.output = fn(*args, **kwargs)
                return c.output
        return wrapper
    return deco


def current_call_id() -> str | None:
    """call_id of the innermost open tool call (None outside any call)."""
    c = _current.get()
    return c.call_id if c else None


def event(name: str, message: str, *, level: int = logging.INFO, logger: str = ROOT_LOGGER, **fields: Any) -> None:
    """Write a non-tool JSON event (e.g. 'missing_field', 'retry'), linked to the open tool call."""
    record = {"event": name, "run_id": RUN.run_id, "parent_id": current_call_id()}
    record.update(sanitize({k: summarize(v) for k, v in fields.items()}))
    logging.getLogger(logger).log(level, message, extra=record)


# ======================================================================================
# Logging set-up: JSON lines to a file, short human-readable lines on the console
# ======================================================================================


class _SanitizeFilter(logging.Filter):
    """Last line of defence: redact secrets in every record's message and arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Render the message once, sanitise it and drop the raw args."""
        try:
            msg = record.getMessage()
        except Exception:                                           # pragma: no cover
            msg = str(record.msg)
        record.msg, record.args = sanitize_text(msg), None
        return True


class _ContextFilter(logging.Filter):
    """Give every record (also plain progress messages) an event name, the run_id and the open call."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Add the missing context fields in place."""
        if not hasattr(record, "event"):
            record.event = "message"
        if not hasattr(record, "run_id"):
            record.run_id = RUN.run_id
        if not hasattr(record, "parent_id"):
            record.parent_id = current_call_id()
        return True


class _ConsoleFilter(logging.Filter):
    """Keep tool-call records and per-field 'missing' events off the console unless verbose."""

    def __init__(self, verbose: bool):
        """``verbose=True`` lets every record through."""
        super().__init__()
        self.verbose = verbose

    def filter(self, record: logging.LogRecord) -> bool:
        """True if the record should be printed on the console."""
        if self.verbose:
            return True
        if record.name == TOOL_LOGGER:
            return record.levelno >= logging.ERROR
        return record.name != ROOT_LOGGER + ".missing"


def _json_default(obj: Any) -> Any:
    """JSON fallback: ISO-8601 for dates and times, ``str()`` for anything else."""
    if isinstance(obj, (dt.datetime, dt.date, dt.time)):
        return obj.isoformat()
    return str(obj)


def make_json_formatter(run_id: str = "") -> logging.Formatter:
    """``pythonjsonlogger`` JsonFormatter with the field names used in this project.

    ``timestamp`` is ISO-8601 in UTC (from ``record.created``); ``arguments`` is
    renamed to ``args`` on output because ``LogRecord`` reserves that attribute.
    """
    return JsonFormatter(
        "%(levelname)s %(name)s %(message)s",
        rename_fields={"levelname": "level", "name": "logger", "arguments": "args"},
        timestamp=True,
        static_fields={"run_id": run_id} if run_id else None,
        json_ensure_ascii=False,
        json_default=_json_default,
    )


def new_run_id(run_name: str) -> str:
    """'<name>-<UTC time>-<4 hex>': unique per run, sortable by time."""
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    salt = hashlib.sha256(f"{now}{os.getpid()}{time.perf_counter_ns()}".encode()).hexdigest()[:4]
    return f"{run_name}-{now}-{salt}"


def setup_json_logging(logfile: Path | str, *, run_name: str, verbose: bool = False,
                       console: bool = True, run_info: dict[str, Any] | None = None) -> str:
    """Configure the ``af_ddg`` loggers for one run and write the ``run_start`` event.

    * ``logfile``: JSON Lines, one object per record, every level (overwritten per run);
    * console: INFO and above, human-readable, without the per-call records.

    Returns the run_id.
    """
    _collect_env_secrets()
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    run_id = new_run_id(run_name)
    RUN.reset(run_name, run_id)
    root = logging.getLogger(ROOT_LOGGER)
    root.setLevel(logging.DEBUG)
    root.propagate = False
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    fh = logging.FileHandler(logfile, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.addFilter(_SanitizeFilter())
    fh.addFilter(_ContextFilter())
    fh.setFormatter(make_json_formatter())          # run_id is added to each record by _ContextFilter
    root.addHandler(fh)
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.DEBUG if verbose else logging.INFO)
        ch.addFilter(_SanitizeFilter())
        ch.addFilter(_ConsoleFilter(verbose))
        ch.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
        root.addHandler(ch)
    argv = " ".join(summarize(Path(a)) if os.path.isabs(a) else a for a in sys.argv)   # no home paths in logs
    info = {"argv": argv, "python": platform.python_version(), "platform": platform.platform(),
            "cwd": Path.cwd().name, "log_file": summarize(logfile),
            "env": {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                    "MKL_NUM_THREADS", "SOURCE_DATE_EPOCH")}}
    info.update(run_info or {})
    event("run_start", f"run {run_id} started", **info)
    return run_id


def finish_run(status: str = "success", **fields: Any) -> dict[str, Any]:
    """Write the ``run_end`` event with per-tool call counts, failures and total time; return the summary."""
    summary = {"status": status,
               "tool_calls_total": int(sum(RUN.counts.values())),
               "tool_calls_failed": int(sum(RUN.failures.values())),
               "tool_calls_by_tool": {k: {"calls": int(RUN.counts[k]), "failed": int(RUN.failures[k]),
                                          "elapsed_ms": round(RUN.elapsed_ms[k], 1)} for k in sorted(RUN.counts)},
               "wall_time_s": round(time.perf_counter() - RUN.started, 3)}
    summary.update(fields)
    event("run_end", f"run {RUN.run_id} finished: {status}, {summary['tool_calls_total']} tool calls "
                     f"({summary['tool_calls_failed']} failed)", **summary)
    return summary


def close_logging() -> None:
    """Flush and close the handlers of the ``af_ddg`` logger (call at the end of a run)."""
    root = logging.getLogger(ROOT_LOGGER)
    for h in list(root.handlers):
        h.flush()
        root.removeHandler(h)
        h.close()
    root.propagate = True                     # back to the default, e.g. for pytest's caplog


# ======================================================================================
# Reading logs back: used by the tests, `make trace` and the reproducibility check
# ======================================================================================

#: fields that legitimately differ between two runs of identical code on identical data
VOLATILE_FIELDS = {"timestamp", "run_id", "elapsed_ms", "wall_time_s", "fetched_at", "cwd", "log_file",
                   "argv", "platform", "first_access_utc", "last_access_utc", "checked_at_utc", "age_s",
                   "message",           # the human-readable message repeats the structured fields plus the time
                   "root", "outdir"}    # project / scratch folders differ between the runs being compared


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """All records of a JSON Lines log file (raises if any line is not valid JSON)."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{i} is not valid JSON: {exc}") from exc
    return out


def _strip_volatile(obj: Any) -> Any:
    """Drop the run-specific fields (times, ids) from a record, recursively."""
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_FIELDS}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def trace_fingerprint(path: Path | str) -> str:
    """SHA-256 over the log with run-specific fields removed.

    Two runs of the same code on the same inputs must make the same tool calls,
    with the same arguments, outputs and statuses, in the same order, so their
    fingerprints are equal. Used by ``make check-repro``.
    """
    h = hashlib.sha256()
    for rec in read_jsonl(path):
        if rec.get("event") in ("tool_call", "missing_field", "retry"):
            h.update(json.dumps(_strip_volatile(rec), sort_keys=True, default=str).encode())
            h.update(b"\n")
    return h.hexdigest()


REQUIRED_TOOL_FIELDS = ("timestamp", "tool", "args", "output_summary", "elapsed_ms", "status")


def check_log(path: Path | str) -> dict[str, Any]:
    """Validate a log: every tool_call record has the required fields; return counts.

    Raises AssertionError listing the first offending record otherwise.
    """
    recs = read_jsonl(path)
    calls = [r for r in recs if r.get("event") == "tool_call"]
    for r in calls:
        missing = [f for f in REQUIRED_TOOL_FIELDS if f not in r]
        assert not missing, f"tool_call seq={r.get('seq')} lacks {missing}"
        assert r["status"] in ("success", "failure"), r
        assert isinstance(r["elapsed_ms"], (int, float)) and r["elapsed_ms"] >= 0, r
    ids = {r["call_id"] for r in calls}
    orphans = [r["call_id"] for r in calls if r.get("parent_id") and r["parent_id"] not in ids]
    assert not orphans, f"tool calls whose parent is not in the log: {orphans[:5]}"
    starts = [r for r in recs if r.get("event") == "run_start"]
    ends = [r for r in recs if r.get("event") == "run_end"]
    return {"records": len(recs), "tool_calls": len(calls),
            "failed": sum(r["status"] == "failure" for r in calls),
            "tools": dict(sorted(Counter(r["tool"] for r in calls).items())),
            "complete_run": bool(starts and ends)}


# ======================================================================================
# Command line: read a log without running the code
# ======================================================================================


def print_tree(path: Path | str, *, tool_prefix: str | None = None, max_lines: int = 60,
               failures_only: bool = False) -> None:
    """Print the call tree of a log (start order, indented by depth), with status, time and a short summary."""
    calls = sorted((r for r in read_jsonl(path) if r.get("event") == "tool_call"), key=lambda r: r["seq"])
    shown = 0
    for r in calls:
        if tool_prefix and not r["tool"].startswith(tool_prefix):
            continue
        if failures_only and r["status"] == "success":
            continue
        args = json.dumps(r.get("args"), ensure_ascii=False, default=str)
        out = json.dumps(r.get("output_summary"), ensure_ascii=False, default=str)
        mark = "OK " if r["status"] == "success" else "ERR"
        print(f"{'  ' * r.get('depth', 0)}{r['call_id']} {mark} {r['tool']} {r['elapsed_ms']:.1f} ms "
              f"args={_truncate(args, 90)} -> {_truncate(out, 110)}"
              + (f"  !! {r['error']['type']}: {r['error']['message'][:100]}" if r.get("error") else ""))
        shown += 1
        if shown >= max_lines:
            print(f"… ({len(calls)} tool calls in total; use --max to show more)")
            break


def _main(argv: list[str] | None = None) -> int:
    """``python obs_ly.py check|tree|summary LOG``: validate a log, print its call tree, or its counts."""
    import argparse
    ap = argparse.ArgumentParser(description="Read an AF-ΔΔG JSON log (check / tree / summary).")
    ap.add_argument("command", choices=["check", "tree", "summary"])
    ap.add_argument("log", type=Path)
    ap.add_argument("--tool", default=None, help="tree: only tools whose name starts with this")
    ap.add_argument("--failures", action="store_true", help="tree: only failed calls")
    ap.add_argument("--max", type=int, default=60, help="tree: at most this many lines")
    a = ap.parse_args(argv)
    if a.command == "tree":
        print_tree(a.log, tool_prefix=a.tool, max_lines=a.max, failures_only=a.failures)
        return 0
    report = check_log(a.log)
    if a.command == "summary":
        end = [r for r in read_jsonl(a.log) if r.get("event") == "run_end"]
        report["run_end"] = end[-1] if end else None
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
