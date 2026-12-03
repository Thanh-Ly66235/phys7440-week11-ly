"""Key result of the AF-ΔΔG project: S669 RMSE of AF-ΔΔG vs the Week 8 baseline (Assignment 10) — Thanh Ly.

This script turns the pipeline's normalised table into the single most important
number of the project so far: the RMSE (kcal/mol) of the AlphaFold-informed model
AF-ΔΔG on the frozen S669 test set, next to the Week 8 PhysChem-Ridge baseline,
with protein-bootstrap 95 % confidence intervals and the paired ΔRMSE test of the
evaluation protocol (Assignment 8). It is the same analysis as sections 5a–5c of
``lab_notebook_ly.ipynb``, as a script, so that one command reproduces it:

    make result                       # or: python analysis_ly.py

Inputs (all committed to the repository, so this runs offline from a fresh clone):
    data/processed/variants_ly.parquet      normalised table written by data_pipeline_ly.py
    provenance_ly.json                      its content hash (checked before anything is fitted)
    baseline/baseline_results_ly.json       frozen Week 8 ridge penalty
    baseline/baseline_predictions_s669_ly.csv   frozen Week 8 predictions (must be reproduced exactly)

Outputs:
    results/key_result_ly.png               figure: parity plot + RMSE with 95 % CIs
    results/key_result_ly.csv / .md         table: one row per model
    results/key_result_ly.json              every number, plus input hashes, seeds and versions
    results/key_result_predictions_s669_ly.csv   per-variant predictions
    logs/key_result_ly.jsonl                JSON log of every tool call of this run

Randomness (see REPRODUCIBILITY.md): ``random.seed(42)`` and ``numpy.random.seed(42)``
are called first; the protocol's own explicit seed 7440 drives the bootstrap
generators and the gradient-boosting ``random_state``; BLAS/OpenMP are limited to
one thread so floating-point reductions happen in a fixed order.
"""
from __future__ import annotations

import os

# Fixed thread counts must be set before numpy / scikit-learn are imported (fixed summation order).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse                                                       # noqa: E402
import hashlib                                                        # noqa: E402
import importlib.metadata                                             # noqa: E402
import json                                                           # noqa: E402
import logging                                                        # noqa: E402
import platform                                                       # noqa: E402
import random                                                         # noqa: E402
import sys                                                            # noqa: E402
from pathlib import Path                                              # noqa: E402

import numpy as np                                                    # noqa: E402

RANDOM_SEED = 42                     # global seeds (assignment 10, step 2)
random.seed(RANDOM_SEED)             # at the top of the main script, before any other project code runs
np.random.seed(RANDOM_SEED)

import matplotlib                                                     # noqa: E402

matplotlib.use("Agg")                # no display needed; deterministic raster backend
import matplotlib.pyplot as plt                                       # noqa: E402
import pandas as pd                                                   # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor            # noqa: E402
from sklearn.linear_model import Ridge                                # noqa: E402
from sklearn.model_selection import PredefinedSplit, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline                            # noqa: E402
from sklearn.preprocessing import StandardScaler                      # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_pipeline_ly as dp                                         # noqa: E402
import features_ly as F                                               # noqa: E402
import obs_ly as obs                                                  # noqa: E402
import scoring_ly as S                                                # noqa: E402

PROTOCOL_SEED = 7440                 # frozen in the Week 8 protocol: bootstrap resamples and model random_state
N_BOOT = 2000
AF_FEATURES = ["plddt", "plddt_window", "burial_cn10", "rel_position", "am_pathogenicity", "am_position_mean"]
GRID = [dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl)
        for lr in (0.03, 0.1) for leaves in (7, 15) for msl in (20, 50)]
MODEL_NAMES = {"null": "Null (S2648 mean)", "baseline": "PhysChem-Ridge baseline (Week 8)",
               "hgb_seq": "HGB, sequence only (control)", "af_ddg": "AF-ΔΔG (sequence + AlphaFold)"}
OUT = {"figure": "results/key_result_ly.png", "table_csv": "results/key_result_ly.csv",
       "table_md": "results/key_result_ly.md", "json": "results/key_result_ly.json",
       "predictions": "results/key_result_predictions_s669_ly.csv", "log": "logs/key_result_ly.jsonl"}

log = logging.getLogger("af_ddg.analysis")


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png_pixels_sha256(path: Path) -> str:
    """SHA-256 of a PNG's decoded RGBA pixels: equal for equal images even if two zlib builds compress differently."""
    img = plt.imread(str(path))
    return hashlib.sha256(np.ascontiguousarray((img * 255).round().astype(np.uint8)).tobytes()
                          + str(img.shape).encode()).hexdigest()


def round_floats(obj, digits: int = 10):
    """Round every float to ``digits`` significant digits, so the JSON is identical across machines
    (BLAS and libm builds may differ in the last bit; Assignment 9 vs 10 machines agreed to 3e-16)."""
    if isinstance(obj, float):
        return obj if obj != obj or obj in (float("inf"), float("-inf")) else float(f"{obj:.{digits}g}")
    if isinstance(obj, dict):
        return {k: round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, digits) for v in obj]
    if isinstance(obj, np.generic):
        return round_floats(obj.item(), digits)
    return obj


# ======================================================================================
# Tool calls of the analysis (each one is a JSON record in logs/key_result_ly.jsonl)
# ======================================================================================


@obs.logged_tool("analysis.load_variants", include=["root"],
                 summarizer=lambda out: {"rows": len(out[0]), "train_rows": len(out[1]), "test_rows": len(out[2]),
                                         "content_sha256": out[3]})
def load_variants(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Read the normalised table, check its content hash against provenance_ly.json, split train/test."""
    variants = dp.load_variants(root)
    content = dp.content_sha256(variants)
    prov = json.loads((root / "provenance_ly.json").read_text(encoding="utf-8"))
    expected = prov["outputs"]["variants"]["content_sha256"]
    if content != expected:
        raise RuntimeError(f"data/processed/variants_ly.parquet has content hash {content}, but provenance_ly.json "
                           f"records {expected}: the table and its provenance do not belong together")
    V = dp.sentinels_to_nan(variants)
    train = V[V.dataset == "S2648"].reset_index(drop=True)
    test = V[V.dataset == "S669"].reset_index(drop=True)
    return variants, train, test, content


@obs.logged_tool("analysis.featurise", include=["which"])
def featurise(mutations: pd.Series, which: str) -> pd.DataFrame:
    """The 10 Week 8 sequence descriptors (features_ly.featurise)."""
    return F.featurise(mutations).reset_index(drop=True)


@obs.logged_tool("analysis.cluster_folds", include=["n_folds"],
                 summarizer=lambda out: {"folds": int(out[1].get_n_splits()), "fold_sizes": out[2]})
def cluster_folds(groups: pd.Series, n_folds: int = 5) -> tuple[dict, PredefinedSplit, list[int]]:
    """The Week 8 folds: whole sequence clusters (CLID), largest first, into the lightest fold."""
    sizes = groups.groupby(groups).size().sort_values(ascending=False, kind="mergesort")
    fold_of, load = {}, np.zeros(n_folds, dtype=int)
    for clid, n in sizes.items():
        k = int(np.argmin(load))
        fold_of[clid] = k
        load[k] += n
    return fold_of, PredefinedSplit(groups.map(fold_of).to_numpy()), load.tolist()


def make_hgb(**params) -> HistGradientBoostingRegressor:
    """AF-ΔΔG model class: gradient boosting, fixed regularisation, protocol seed."""
    return HistGradientBoostingRegressor(max_iter=300, l2_regularization=1.0, random_state=PROTOCOL_SEED, **params)


def make_ridge(alpha: float):
    """Week 8 PhysChem-Ridge: standardised descriptors + ridge with the frozen penalty."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


@obs.logged_tool("analysis.cross_val_predict", include=["model", "params"],
                 summarizer=lambda out: {"cv_rmse_kcal_mol": round(out[1], 6), "n": int(len(out[0]))})
def cv_predict(model: str, params: dict, X: pd.DataFrame, y: np.ndarray, cv: PredefinedSplit) -> tuple[np.ndarray, float]:
    """Cluster-grouped 5-fold cross-validated predictions on S2648 and their RMSE."""
    est = make_ridge(params["alpha"]) if model == "ridge" else make_hgb(**params)
    p = cross_val_predict(est, X, y, cv=cv)
    return p, S.rmse(y, p)


@obs.logged_tool("analysis.fit", include=["model", "params"],
                 summarizer=lambda est: {"estimator": type(est).__name__,
                                         "n_iter": int(getattr(est, "n_iter_", 0) or 0) or None})
def fit(model: str, params: dict, X: pd.DataFrame, y: np.ndarray):
    """Fit one frozen model on all of S2648."""
    est = make_ridge(params["alpha"]) if model == "ridge" else make_hgb(**params)
    return est.fit(X, y)


@obs.logged_tool("analysis.predict", include=["model"])
def predict(model: str, est, X: pd.DataFrame) -> np.ndarray:
    """Predictions of a fitted model on S669 (kcal/mol)."""
    return est.predict(X)


@obs.logged_tool("analysis.check_week8_baseline", include=[],
                 summarizer=lambda d: d)
def check_week8_baseline(test: pd.DataFrame, pred_base: np.ndarray, root: Path) -> dict[str, float]:
    """The baseline rebuilt from the pipeline table must equal the frozen Week 8 predictions."""
    frozen_pred = pd.read_csv(root / "baseline" / "baseline_predictions_s669_ly.csv")
    if not (frozen_pred.mutation.to_numpy() == test.source_mutation.to_numpy()).all():
        raise RuntimeError("S669 row order differs from the frozen Week 8 predictions")
    max_dev = float(np.abs(frozen_pred.pred_baseline.to_numpy() - pred_base).max())
    if not (np.allclose(frozen_pred.ddg, test.ddg_kcal_mol) and max_dev < 1e-9):
        raise RuntimeError(f"the rebuilt baseline differs from Week 8 (max |Δ| = {max_dev:.2e} kcal/mol)")
    return {"max_abs_deviation_kcal_mol": max_dev, "n": int(len(test))}


@obs.logged_tool("analysis.score", include=["model"])
def score(model: str, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Point metrics of the protocol (RMSE primary) for one model."""
    return S.score(y, p)


@obs.logged_tool("analysis.bootstrap_ci", include=["model", "seed", "n_boot"])
def bootstrap_ci(model: str, y, p, groups, seed: int, n_boot: int) -> dict[str, float]:
    """95 % CI of the RMSE from resampling whole proteins (seeded generator)."""
    return S.bootstrap_ci(y, p, groups, seed=seed, n_boot=n_boot)


@obs.logged_tool("analysis.paired_bootstrap_delta", include=["new", "ref", "subset", "seed", "n_boot"])
def paired_delta(new: str, ref: str, subset: str, y, p_new, p_ref, groups, seed: int, n_boot: int) -> dict[str, float]:
    """ΔRMSE = RMSE(new) − RMSE(ref) with its paired protein-bootstrap 95 % CI."""
    return S.paired_bootstrap_delta(y, p_new, p_ref, groups, seed=seed, n_boot=n_boot)


# ======================================================================================
# Figure and table
# ======================================================================================

INK, INK_2, GRID_C = "#191919", "#666666", "#e6e6e6"
C_AF, C_REF = "#257de0", "#8c8c8c"          # highlighted model (categorical slot 1) vs reference grey


@obs.logged_tool("analysis.write_figure", include=["path"],
                 summarizer=lambda out: {"path": out[0], "bytes": out[1], "sha256": out[2][:16]})
def write_figure(path: Path, y: np.ndarray, preds: dict[str, np.ndarray], cis: dict[str, dict], delta: dict,
                 n_af: int) -> tuple[str, int, str]:
    """Two panels: (a) parity plot of AF-ΔΔG and the baseline, (b) RMSE with 95 % CIs vs the success threshold."""
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.titlecolor": INK, "axes.linewidth": 0.6,
                         "svg.hashsalt": "af-ddg", "path.simplify": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    better = delta["ci_high"] < 0
    fig.suptitle(f"S669 test set (n = {len(y)}): AF-ΔΔG {'beats' if better else 'does not beat'} the Week 8 baseline   "
                 f"(ΔRMSE = {delta['delta']:+.3f} kcal/mol, paired 95 % CI [{delta['ci_low']:+.3f}, {delta['ci_high']:+.3f}])",
                 x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")

    # (a) parity plot
    pb, pa = preds["baseline"], preds["af_ddg"]
    lo = float(np.floor(min(y.min(), pa.min(), pb.min()) - 0.5))
    hi = float(np.ceil(max(y.max(), pa.max(), pb.max()) + 0.5))
    lim = np.array([lo, hi])
    a.fill_between(lim, lim - S.RT_LN10, lim + S.RT_LN10, color="#e6e6e6", lw=0, zorder=0)
    a.plot(lim, lim, color=INK_2, lw=0.8, zorder=1)
    a.scatter(y, pb, s=9, color=C_REF, alpha=0.55, lw=0, zorder=2,
              label=f"PhysChem-Ridge baseline (RMSE {S.rmse(y, pb):.2f})")
    a.scatter(y, pa, s=9, color=C_AF, alpha=0.75, lw=0, zorder=3,
              label=f"AF-ΔΔG (RMSE {S.rmse(y, pa):.2f})")
    a.fill_between([], [], [], color="#e6e6e6", lw=0, label="per-variant tolerance ±RT ln 10 = ±1.36 kcal/mol")
    a.set(xlim=lim, ylim=lim, xlabel="experimental ΔΔG (kcal/mol)", ylabel="predicted ΔΔG (kcal/mol)")
    a.set_title("(a) predicted vs experimental, every S669 variant", loc="left", fontsize=10)
    a.grid(color=GRID_C, lw=0.5)
    a.set_axisbelow(True)
    a.legend(loc="upper left", fontsize=8.5, frameon=False, markerscale=1.8)
    a.text(0.99, 0.02, "ΔΔG < 0 = destabilising", transform=a.transAxes, ha="right", va="bottom", fontsize=8,
           color=INK_2)

    # (b) RMSE with protein-bootstrap 95 % CIs
    keys = ["null", "baseline", "hgb_seq", "af_ddg"]
    ypos = np.arange(len(keys))[::-1]
    for yy, k in zip(ypos, keys):
        c = cis[k]
        col = C_AF if k == "af_ddg" else C_REF
        b.plot([c["ci_low"], c["ci_high"]], [yy, yy], color=col, lw=2.0, solid_capstyle="round", zorder=2)
        b.scatter([c["value"]], [yy], s=70, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        b.text(c["ci_high"] + 0.03, yy, f"{c['value']:.2f}  [{c['ci_low']:.2f}, {c['ci_high']:.2f}]",
               va="center", ha="left", fontsize=8.5, color=INK)
    b.axvline(S.SUCCESS_RMSE_KCAL, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    b.text(S.SUCCESS_RMSE_KCAL - 0.02, ypos[0] + 0.55, "success threshold\nRT ln 10 = 1.36", ha="right", va="top",
           fontsize=8, color=INK)
    labels = [MODEL_NAMES[k] + (f"\n{n_af} of {len(y)} with AF features" if k == "af_ddg" else "") for k in keys]
    b.set_yticks(ypos, labels, fontsize=9)
    for t, k in zip(b.get_yticklabels(), keys):
        t.set_color(INK if k in ("af_ddg", "baseline") else INK_2)
    xmax = max(cis[k]["ci_high"] for k in keys) + 0.55
    b.set(xlim=(1.0, xmax), ylim=(-0.6, len(keys) - 0.3), xlabel="RMSE on S669 (kcal/mol), lower is better")
    b.set_title("(b) RMSE with protein-bootstrap 95 % CI (2000 resamples, seed 7440)", loc="left", fontsize=10)
    b.grid(axis="x", color=GRID_C, lw=0.5)
    b.set_axisbelow(True)
    for ax in (a, b):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "Trained on S2648 only; S669 scored once per frozen model. Reproduce: make result "
                         "(python analysis_ly.py).", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path.name, path.stat().st_size, sha256_file(path)


def results_table(scores: dict, cis: dict, deltas: dict, n_af: int) -> pd.DataFrame:
    """One row per model: RMSE with CI, ΔRMSE vs the baseline with CI, secondary metrics."""
    rows = []
    for k in ("null", "baseline", "hgb_seq", "af_ddg"):
        sc, ci, d = scores[k], cis[k], deltas.get(k)
        rows.append({"model": MODEL_NAMES[k], "n": sc["n"],
                     "rmse_kcal_mol": round(sc["rmse_kcal_mol"], 6),
                     "rmse_ci95_low": round(ci["ci_low"], 6), "rmse_ci95_high": round(ci["ci_high"], 6),
                     "delta_rmse_vs_baseline": None if d is None else round(d["delta"], 6),
                     "delta_ci95_low": None if d is None else round(d["ci_low"], 6),
                     "delta_ci95_high": None if d is None else round(d["ci_high"], 6),
                     "mae_kcal_mol": round(sc["mae_kcal_mol"], 6), "pearson_r": round(sc["pearson_r"], 6),
                     "spearman_rho": round(sc["spearman_rho"], 6),
                     "meets_success_threshold": bool(sc["rmse_kcal_mol"] <= S.SUCCESS_RMSE_KCAL)})
    return pd.DataFrame(rows)


@obs.logged_tool("analysis.write_table", include=["csv_path", "md_path"])
def write_table(table: pd.DataFrame, csv_path: Path, md_path: Path, verdict: str, n_af: int) -> dict[str, str]:
    """Write the result table as CSV and as a Markdown table (for the README)."""
    table.to_csv(csv_path, index=False, lineterminator="\n")
    fmt = lambda v, d=2: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{d}f}"
    lines = ["| model | RMSE (kcal/mol) | 95 % CI | ΔRMSE vs baseline [95 % CI] | Pearson r | meets 1.36 |",
             "|---|---|---|---|---|---|"]
    for r in table.itertuples(index=False):
        d = ("–" if r.delta_rmse_vs_baseline is None or np.isnan(r.delta_rmse_vs_baseline) else
             f"{fmt(r.delta_rmse_vs_baseline, 3)} [{fmt(r.delta_ci95_low, 3)}, {fmt(r.delta_ci95_high, 3)}]")
        lines.append(f"| {r.model} | **{r.rmse_kcal_mol:.3f}** | {r.rmse_ci95_low:.2f}–{r.rmse_ci95_high:.2f} | {d} | "
                     f"{round(r.pearson_r, 2) + 0.0:.2f} | {'yes' if r.meets_success_threshold else 'no'} |")
    lines += ["", f"n = 669 S669 variants (87 proteins); {n_af} have AlphaFold features, the rest use the baseline "
                  "prediction (protocol rule). " + verdict + "."]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv_sha256": sha256_file(csv_path)[:16], "md_sha256": sha256_file(md_path)[:16]}


def _versions() -> dict[str, str]:
    """Versions of everything that can change the numbers."""
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "pyarrow", "python-json-logger"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


# ======================================================================================
# Main
# ======================================================================================


def run(root: Path = HERE, outdir: Path | None = None) -> dict:
    """The whole analysis; returns the result record written to results/key_result_ly.json.

    Inputs are read from ``root``; outputs go to ``outdir`` (default ``root``), which
    lets ``repro_check_ly.py`` regenerate the result in a scratch folder and compare.
    """
    outdir = Path(outdir) if outdir is not None else root
    with obs.tool_call("analysis.run", root=root, outdir=outdir) as run_call:
        variants, train, test, content = load_variants(root)
        frozen = json.loads((root / "baseline" / "baseline_results_ly.json").read_text())
        alpha = float(frozen["ridge_alpha"])
        y_tr, y_te = train.ddg_kcal_mol.to_numpy(), test.ddg_kcal_mol.to_numpy()
        groups_te = test.group.to_numpy()

        # 5a. Week 8 baseline rebuilt from the pipeline table (must equal the frozen predictions)
        X_tr_seq, X_te_seq = featurise(train.source_mutation, "train S2648"), featurise(test.source_mutation, "test S669")
        baseline = fit("ridge", {"alpha": alpha}, X_tr_seq, y_tr)
        pred_base = predict("ridge", baseline, X_te_seq)
        week8 = check_week8_baseline(test, pred_base, root)

        # 5b. AF-ΔΔG and the sequence-only control: hyperparameters by grouped CV on S2648 only
        X_tr = pd.concat([X_tr_seq, train[AF_FEATURES]], axis=1)
        X_te = pd.concat([X_te_seq, test[AF_FEATURES]], axis=1)
        _, cv, _ = cluster_folds(train.group)
        cv_rows = []
        for name, X in (("hgb_seq", X_tr_seq), ("af_ddg", X_tr)):
            for params in GRID:
                _, r = cv_predict(name, params, X, y_tr, cv)
                cv_rows.append({"model": name, **params, "cv_rmse": r})
        cv_table = pd.DataFrame(cv_rows)
        best = cv_table.loc[cv_table.groupby("model")["cv_rmse"].idxmin()].set_index("model")
        _, cv_ridge = cv_predict("ridge", {"alpha": alpha}, X_tr_seq, y_tr, cv)
        params = {m: {"learning_rate": float(best.loc[m, "learning_rate"]),
                      "max_leaf_nodes": int(best.loc[m, "max_leaf_nodes"]),
                      "min_samples_leaf": int(best.loc[m, "min_samples_leaf"])} for m in ("hgb_seq", "af_ddg")}
        af_model = fit("hgb", params["af_ddg"], X_tr, y_tr)
        seq_model = fit("hgb", params["hgb_seq"], X_tr_seq, y_tr)

        # 5c. score once on S669 (protocol: baseline prediction where AlphaFold features are missing)
        has_af = test.plddt.notna().to_numpy()
        preds = {"null": np.full_like(y_te, y_tr.mean()), "baseline": pred_base,
                 "hgb_seq": predict("hgb_seq", seq_model, X_te_seq),
                 "af_ddg": np.where(has_af, predict("af_ddg", af_model, X_te), pred_base)}
        scores = {k: score(k, y_te, p) for k, p in preds.items()}
        cis = {k: bootstrap_ci(k, y_te, p, groups_te, seed=PROTOCOL_SEED, n_boot=N_BOOT) for k, p in preds.items()}
        deltas = {k: paired_delta(k, "baseline", "all 669", y_te, preds[k], pred_base, groups_te,
                                  seed=PROTOCOL_SEED, n_boot=N_BOOT) for k in ("null", "hgb_seq", "af_ddg")}
        delta_ctrl = paired_delta("af_ddg", "hgb_seq", "all 669", y_te, preds["af_ddg"], preds["hgb_seq"], groups_te,
                                  seed=PROTOCOL_SEED, n_boot=N_BOOT)
        delta_sub = paired_delta("af_ddg", "baseline", "with AlphaFold features", y_te[has_af], preds["af_ddg"][has_af],
                                 pred_base[has_af], groups_te[has_af], seed=PROTOCOL_SEED, n_boot=N_BOOT)
        verdict = S.verdict(scores["af_ddg"]["rmse_kcal_mol"], deltas["af_ddg"]["ci_high"])
        log.info("AF-ΔΔG RMSE %.3f kcal/mol vs baseline %.3f; ΔRMSE %+.3f [%+.3f, %+.3f]",
                 scores["af_ddg"]["rmse_kcal_mol"], scores["baseline"]["rmse_kcal_mol"],
                 deltas["af_ddg"]["delta"], deltas["af_ddg"]["ci_low"], deltas["af_ddg"]["ci_high"])

        # outputs
        paths = {k: outdir / v for k, v in OUT.items()}
        paths["figure"].parent.mkdir(parents=True, exist_ok=True)
        fig_info = write_figure(paths["figure"], y_te, preds, cis, deltas["af_ddg"], int(has_af.sum()))
        table = results_table(scores, cis, deltas, int(has_af.sum()))
        write_table(table, paths["table_csv"], paths["table_md"], verdict, int(has_af.sum()))
        with obs.tool_call("analysis.write_predictions", path=OUT["predictions"]) as call:
            test.assign(pred_baseline=pred_base, pred_hgb_sequence=preds["hgb_seq"], pred_af_ddg=preds["af_ddg"])[
                ["variant_id", "protein", "uniprot_accession", "source_mutation", "ddg_kcal_mol", "plddt",
                 "burial_cn10", "pred_baseline", "pred_hgb_sequence", "pred_af_ddg"]
            ].to_csv(paths["predictions"], index=False, lineterminator="\n", float_format="%.10g")
            call.output = {"rows": int(len(test)), "sha256": sha256_file(paths["predictions"])[:16]}
        result = {
            "title": "Key result: S669 RMSE of AF-ΔΔG vs the Week 8 baseline (PHYS 7440, Assignment 10)",
            "reproduce": "make result   (= python analysis_ly.py)",
            "question": "Does AF-ΔΔG predict ΔΔG on S669 better than the sequence-only Week 8 baseline?",
            "answer": verdict,
            "inputs": {"variants_content_sha256": content,
                       "variants_parquet_sha256": sha256_file(root / "data" / "processed" / "variants_ly.parquet"),
                       "baseline_results_sha256": sha256_file(root / "baseline" / "baseline_results_ly.json"),
                       "code_sha256": {f: sha256_file(root / f) for f in ("analysis_ly.py", "scoring_ly.py",
                                                                           "features_ly.py", "data_pipeline_ly.py")}},
            "random_seeds": {"python_random": RANDOM_SEED, "numpy_global": RANDOM_SEED,
                             "bootstrap_generator": PROTOCOL_SEED, "hgb_random_state": PROTOCOL_SEED,
                             "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                                         "MKL_NUM_THREADS")}},
            "versions": _versions(),
            "n_test": int(len(test)), "n_test_with_alphafold_features": int(has_af.sum()),
            "n_train": int(len(train)), "n_train_with_alphafold_features": int(train.plddt.notna().sum()),
            "week8_baseline_check": week8,
            "hyperparameters": params, "ridge_alpha": alpha,
            "cv_rmse_s2648": {"ridge": cv_ridge, "hgb_seq": float(best.loc["hgb_seq", "cv_rmse"]),
                              "af_ddg": float(best.loc["af_ddg", "cv_rmse"])},
            "scores": {MODEL_NAMES[k]: v for k, v in scores.items()},
            "rmse_ci95": {MODEL_NAMES[k]: v for k, v in cis.items()},
            "delta_rmse_vs_baseline": {MODEL_NAMES[k]: v for k, v in deltas.items()},
            "delta_rmse_af_ddg_vs_sequence_control": delta_ctrl,
            "delta_rmse_af_ddg_vs_baseline_on_af_subset": delta_sub,
            "outputs": {"figure": OUT["figure"], "figure_sha256": fig_info[2],
                        "figure_pixels_sha256": png_pixels_sha256(paths["figure"]), "table_csv": OUT["table_csv"],
                        "table_md": OUT["table_md"], "predictions": OUT["predictions"], "log": OUT["log"]},
        }
        result = round_floats(result)
        paths["json"].write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
        run_call.output = {"af_ddg_rmse": scores["af_ddg"]["rmse_kcal_mol"],
                           "baseline_rmse": scores["baseline"]["rmse_kcal_mol"],
                           "delta": deltas["af_ddg"], "verdict": verdict}
    return result


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Key result: AF-ΔΔG vs the Week 8 baseline on S669.")
    ap.add_argument("--root", type=Path, default=HERE, help="project folder with the inputs (default: this file's folder)")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="write results/ and logs/ here instead of the project folder (used by repro_check_ly.py)")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print every tool call")
    args = ap.parse_args(argv)
    outdir = args.outdir or args.root
    obs.setup_json_logging(outdir / OUT["log"], run_name="key-result", verbose=args.verbose,
                           run_info={"random_seeds": {"python_random": RANDOM_SEED, "numpy_global": RANDOM_SEED,
                                                      "protocol_seed": PROTOCOL_SEED},
                                     "versions": _versions()})
    try:
        result = run(args.root, outdir)
    except Exception as exc:
        log.error("analysis failed: %s: %s", type(exc).__name__, exc)
        obs.finish_run("failure", error=f"{type(exc).__name__}: {exc}")
        obs.close_logging()
        return 1
    log.info("wrote %s, %s, %s (log: %s)", OUT["figure"], OUT["table_csv"], OUT["json"], OUT["log"])
    log.info(result["answer"])
    obs.finish_run("success", figure_sha256=result["outputs"]["figure_sha256"])
    obs.close_logging()
    return 0


if __name__ == "__main__":
    sys.exit(main())
