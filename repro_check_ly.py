"""Reproducibility check for Assignment 10: run everything twice and prove the outputs are identical — Thanh Ly.

    make check-repro          # or: python repro_check_ly.py

What it does
------------
1. **Analysis (always, offline).** Runs ``analysis_ly.py`` twice into two scratch
   folders and compares, file by file, with each other *and* with the committed
   ``results/key_result_*`` files: CSV, Markdown and JSON byte for byte, the PNG
   byte for byte and pixel for pixel. It also compares the two JSON logs'
   trace fingerprints (``obs_ly.trace_fingerprint``: same tool calls, same
   arguments, same outputs, same order; only times and ids removed).
2. **Data pipeline (when ``data/cache`` exists).** Runs ``data_pipeline_ly.py
   --offline`` twice on a scratch copy of the HTTP cache and checks that both
   runs give the content hash recorded in the committed ``provenance_ly.json``,
   and that their trace fingerprints are equal. (From a fresh clone there is no
   cache; ``make data`` rebuilds it from the APIs, ~10 min, and records the same
   comparison in ``provenance_ly.json → reproducibility``.)

The report is printed and written to ``results/reproducibility_check_ly.json``.
Exit code 0 only if every comparison passes. The committed files are never
modified by this script, except for that report.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import obs_ly as obs  # noqa: E402

RESULT_FILES = ["results/key_result_ly.csv", "results/key_result_ly.md", "results/key_result_ly.json",
                "results/key_result_predictions_s669_ly.csv", "results/key_result_ly.png"]
ENV = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def sha256(path: Path) -> str:
    """SHA-256 of a file's bytes ('absent' if it does not exist)."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "absent"


def pixels(path: Path) -> str:
    """SHA-256 of a PNG's decoded pixels."""
    import analysis_ly
    return analysis_ly.png_pixels_sha256(path) if path.exists() else "absent"


def run(cmd: list[str]) -> None:
    """Run a command quietly in the project folder; fail loudly with its output."""
    p = subprocess.run(cmd, cwd=HERE, env=ENV, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stdout.write(p.stdout[-3000:] + p.stderr[-3000:])
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")


def check_analysis(scratch: Path) -> dict:
    """Two analysis runs vs each other vs the committed files."""
    runs = []
    for i in (1, 2):
        out = scratch / f"analysis_run{i}"
        run([sys.executable, "analysis_ly.py", "--outdir", str(out)])
        runs.append(out)
    files = {}
    for rel in RESULT_FILES:
        a, b, c = runs[0] / rel, runs[1] / rel, HERE / rel
        entry = {"run1": sha256(a)[:16], "run2": sha256(b)[:16], "committed": sha256(c)[:16]}
        entry["runs_identical"] = sha256(a) == sha256(b)
        entry["matches_committed"] = sha256(a) == sha256(c)
        if rel.endswith(".png"):
            pa, pb, pc = pixels(a), pixels(b), pixels(c)
            entry.update(pixels_run1=pa[:16], pixels_committed=pc[:16], pixels_identical=pa == pb == pc)
            # bytes can differ across machines (zlib build); the pixels must not
            entry["ok"] = entry["runs_identical"] and entry["pixels_identical"]
        else:
            entry["ok"] = entry["runs_identical"] and entry["matches_committed"]
        files[rel] = entry
    fp = [obs.trace_fingerprint(r / "logs" / "key_result_ly.jsonl") for r in runs]
    logs = [obs.check_log(r / "logs" / "key_result_ly.jsonl") for r in runs]
    return {"files": files, "trace_fingerprints": [f[:16] for f in fp], "traces_identical": fp[0] == fp[1],
            "tool_calls_per_run": [l["tool_calls"] for l in logs],
            "ok": all(e["ok"] for e in files.values()) and fp[0] == fp[1]}


def check_pipeline(scratch: Path) -> dict:
    """Two offline pipeline runs on a copy of the cache vs the committed provenance record."""
    cache = HERE / "data" / "cache" / "http_cache_ly.sqlite"
    if not cache.exists():
        return {"skipped": "no data/cache (fresh clone): run `make data` once, then `make check-repro`", "ok": True}
    committed = json.loads((HERE / "provenance_ly.json").read_text(encoding="utf-8"))
    want = committed["outputs"]["variants"]["content_sha256"]
    out = {"committed_content_sha256": want, "runs": []}
    fps = []
    for i in (1, 2):
        root = scratch / f"pipeline_run{i}"
        (root / "data" / "cache").mkdir(parents=True)
        shutil.copy2(cache, root / "data" / "cache" / cache.name)
        shutil.copy2(HERE / "provenance_ly.json", root / "provenance_ly.json")
        run([sys.executable, "data_pipeline_ly.py", "--offline", "--root", str(root)])
        prov = json.loads((root / "provenance_ly.json").read_text(encoding="utf-8"))
        got = prov["outputs"]["variants"]["content_sha256"]
        fps.append(obs.trace_fingerprint(root / "logs" / "pipeline_ly.jsonl"))
        out["runs"].append({"content_sha256": got, "matches_committed": got == want,
                            "csv_sha256": sha256(root / "data" / "processed" / "variants_ly.csv")[:16],
                            "tool_calls": obs.check_log(root / "logs" / "pipeline_ly.jsonl")["tool_calls"]})
    out["committed_csv_sha256"] = sha256(HERE / "data" / "processed" / "variants_ly.csv")[:16]
    out["trace_fingerprints"] = [f[:16] for f in fps]
    out["traces_identical"] = fps[0] == fps[1]
    out["ok"] = (all(r["matches_committed"] for r in out["runs"]) and fps[0] == fps[1]
                 and out["runs"][0]["csv_sha256"] == out["runs"][1]["csv_sha256"] == out["committed_csv_sha256"])
    return out


def main() -> int:
    """Run both checks, print and save the report; exit 1 if anything differs."""
    with tempfile.TemporaryDirectory(prefix="afddg_repro_") as tmp:
        scratch = Path(tmp)
        report = {"analysis": check_analysis(scratch), "pipeline": check_pipeline(scratch)}
    import analysis_ly
    report["versions"] = analysis_ly._versions()
    report["ok"] = report["analysis"]["ok"] and report["pipeline"]["ok"]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "reproducibility_check_ly.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    a = report["analysis"]
    print("analysis, run twice:")
    for rel, e in a["files"].items():
        extra = f", pixels identical {e['pixels_identical']}" if "pixels_identical" in e else ""
        print(f"  {rel:45s} runs identical {e['runs_identical']}, matches committed {e['matches_committed']}{extra}"
              f"  -> {'OK' if e['ok'] else 'DIFFERENT'}")
    print(f"  trace fingerprints identical: {a['traces_identical']} ({a['tool_calls_per_run'][0]} tool calls per run)")
    p = report["pipeline"]
    if "skipped" in p:
        print("pipeline:", p["skipped"])
    else:
        print("pipeline, run twice offline from the cache:")
        for i, r in enumerate(p["runs"], 1):
            print(f"  run {i}: content SHA-256 {r['content_sha256'][:16]}… matches committed provenance: "
                  f"{r['matches_committed']}; CSV {r['csv_sha256']} ({r['tool_calls']} tool calls)")
        print(f"  committed CSV {p['committed_csv_sha256']}; trace fingerprints identical: {p['traces_identical']}")
    print("REPRODUCIBLE" if report["ok"] else "NOT REPRODUCIBLE: see results/reproducibility_check_ly.json")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
