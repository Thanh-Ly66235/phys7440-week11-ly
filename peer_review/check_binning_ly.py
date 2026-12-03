"""Reviewer's check for comment C1 of the Week 11 peer review (Thanh Ly, PHYS 7440).

Independent re-implementation of layer C of Andrea Aguilar-Mayorga's `atm_nu_double_ratio`
(commit da2c7bb), written from the README and the committed data files, NOT by importing her code.
It answers two questions:

  1. Does an independent implementation reproduce the committed R values?  (It does, to 4 decimals.)
  2. How much does R_C depend on how the HKKM2014 prediction is averaged inside each Super-K bin?

Usage (any folder; numpy >= 2.0):
    python peer_review/check_binning_ly.py  <path to>/atm_nu_double_ratio/data
Output of the run quoted in the review: peer_review/check_binning_output_ly.txt
"""

import csv
import gzip
import io
import re
import sys

import numpy as np

SAMPLES = {"sub-GeV": (0.1, 1.33), "multi-GeV": (1.33, 30.0)}
WEIGHTINGS = {"sigma": 1, "flux": 0}            # k in  ∫ Φ(E) E^k dE
HONDA_COLUMNS = {"numu": [1, 2], "nue": [3, 4]}  # ν + ν̄ columns of the Honda table


def read_sk(path):
    """Super-K HEPData CSV -> bin edges and centre (log10 E/GeV), E²Φ and absolute error."""
    lines = [ln for ln in open(path) if ln.strip() and not ln.startswith("#")]
    rows = list(csv.reader(io.StringIO("".join(lines))))[1:]
    t = np.array([[float(x.strip("%")) for x in r[:5]] for r in rows])
    return {"logE": t[:, 0], "lo": t[:, 1], "hi": t[:, 2], "y": t[:, 3], "err": t[:, 4] / 100 * t[:, 3]}


def read_honda(path):
    """HKKM2014 table -> energy grid (GeV) and 20 zenith blocks (cosz_min, cosz_max, table)."""
    blocks = []
    for line in gzip.open(path, "rt"):
        if line.startswith("average"):
            m = re.search(r"cosZ\s*=\s*([-\d.]+)\s*--\s*([-\d.]+)", line)
            blocks.append([float(m.group(1)), float(m.group(2)), []])
        elif line.strip() and line.strip()[0].isdigit():
            blocks[-1][2].append([float(x) for x in line.split()])
    energies = np.array(blocks[0][2])[:, 0]
    for b in blocks:  # same grid in every block
        assert np.array_equal(np.array(b[2])[:, 0], energies)
    return energies, [(a, b, np.array(t)) for a, b, t in blocks]


def bin_weight(a, b, k):
    """∫ E^(k-2) dE between 10**a and 10**b GeV (E²Φ constant in the bin)."""
    ea, eb = 10.0**a, 10.0**b
    return np.log(eb / ea) if k == 1 else (eb ** (k - 1) - ea ** (k - 1)) / (k - 1)


data = sys.argv[1] if len(sys.argv) > 1 else "data"
SK = {"numu": read_sk(f"{data}/sk_numu_flux.csv"), "nue": read_sk(f"{data}/sk_nue_flux.csv")}
E, BLOCKS = read_honda(f"{data}/honda2014_kamioka_cosz20_solmin.d.gz")
LOGE = np.log10(E)
# Direction average with weights |Δcosθ|/2, ν + ν̄, then E²Φ in GeV cm⁻² s⁻¹ sr⁻¹ (×E², ×1e-4).
PHI = {f: sum(sum(t[:, c] for c in cols) * abs(b - a) for a, b, t in BLOCKS) / 2
       for f, cols in HONDA_COLUMNS.items()}
E2PHI = {f: E**2 * PHI[f] * 1e-4 for f in PHI}


# ---------------------------------------------------------------- prescriptions for the prediction
def per_bin_grid_mean(f):
    """Her rule (compare.to_sk_bins): mean of the grid points with lo <= log10 E < hi."""
    out, n = [], []
    for lo, hi in zip(SK[f]["lo"], SK[f]["hi"]):
        inside = (LOGE >= lo) & (LOGE < hi)
        out.append(E2PHI[f][inside].mean())
        n.append(int(inside.sum()))
    return np.array(out), n


def per_bin_log_mean(f, n=400):
    """Log-uniform bin mean of E²Φ (log-log interpolation): the exact weight for k = 1."""
    return np.array([predicted_integral(f, lo, hi, 1, n) / (np.log(10) * (hi - lo))
                     for lo, hi in zip(SK[f]["lo"], SK[f]["hi"])])


def per_bin_at_sk_energy(f):
    """E²Φ interpolated at Super-K's own bin energy (first CSV column)."""
    return 10.0 ** np.interp(SK[f]["logE"], LOGE, np.log10(E2PHI[f]))


def predicted_integral(f, a, b, k, n=400):
    """The fix proposed in C1: ∫ Φ_pred E^k dE over [10**a, 10**b] GeV, E²Φ log-log interpolated.
    Φ E^k dE = E²Φ · E^(k-1) · ln10 · dlog10E."""
    x = np.linspace(a, b, n + 1)
    e2phi = 10.0 ** np.interp(x, LOGE, np.log10(E2PHI[f]))
    return np.trapezoid(e2phi * (10.0**x) ** (k - 1) * np.log(10), x)


# ---------------------------------------------------------------- double ratio
def double_ratio(e_min, e_max, k, per_bin=None):
    """R and its uncorrelated error. Data side exactly as layer C (E²Φ constant per clipped bin).
    Prediction side: per_bin constants (as layer C) or, if per_bin is None, predicted_integral()."""
    acc = {}
    for f in SK:
        meas = pred = var = 0.0
        for i, (lo, hi, y, err) in enumerate(zip(SK[f]["lo"], SK[f]["hi"], SK[f]["y"], SK[f]["err"])):
            a, b = max(lo, np.log10(e_min)), min(hi, np.log10(e_max))
            if b <= a:
                continue
            w = bin_weight(a, b, k)
            meas += y * w
            var += (err * w) ** 2
            pred += per_bin[f][i] * w if per_bin is not None else predicted_integral(f, a, b, k)
        acc[f] = (meas, pred, np.sqrt(var))
    (mu, mu_p, mu_e), (e, e_p, e_e) = acc["numu"], acc["nue"]
    r = (mu / e) / (mu_p / e_p)
    return r, r * np.hypot(mu_e / mu, e_e / e)


if __name__ == "__main__":
    print(f"Honda grid: {len(E)} points, {E[0]:.4f}-{E[-1]:.0f} GeV, step in log10 E = {np.median(np.diff(LOGE)):.4f}")
    for f in SK:
        _, n = per_bin_grid_mean(f)
        print(f"{f:5s} Honda points per Super-K bin (her rule): {n}")
        print(f"{f:5s} log10 E of the grid point nearest each lower edge: "
              f"{[round(float(LOGE[np.argmin(abs(LOGE - lo))]), 6) for lo in SK[f]['lo']]}")

    print("\nPer-bin bias of her grid-point mean vs the log-uniform bin mean (%):")
    for f in SK:
        print(f"  {f:5s}", np.round(100 * (per_bin_grid_mean(f)[0] / per_bin_log_mean(f) - 1), 1).tolist())

    prescriptions = {
        "her rule (committed)": {f: per_bin_grid_mean(f)[0] for f in SK},
        "log-uniform bin mean": {f: per_bin_log_mean(f) for f in SK},
        "at Super-K bin energy": {f: per_bin_at_sk_energy(f) for f in SK},
        "exact integral (C1 fix)": None,
    }
    print("\nR (uncorrelated error); relative difference from her rule")
    reference = {}
    for name, per_bin in prescriptions.items():
        for sample, (lo, hi) in SAMPLES.items():
            for wname, k in WEIGHTINGS.items():
                r, err = double_ratio(lo, hi, k, per_bin)
                ref = reference.setdefault((sample, wname), r)
                print(f"  {name:24s} {sample:9s} {wname:5s} R = {r:.4f} ± {err:.4f}   {100 * (r / ref - 1):+.2f} %")

    print("\nPower-law check of the bin-mean rule (Φ ∝ E^-2.7, i.e. E²Φ ∝ E^-0.7, bin [-0.6, -0.4)):")
    e = np.logspace(-1, 4, 101)
    y = e**-0.7
    exact = (10**0.42 - 10**0.28) / (0.7 * np.log(10) * 0.2)
    inside = (np.log10(e) >= -0.6) & (np.log10(e) < -0.4)
    x = np.linspace(-0.6, -0.4, 401)
    fixed = np.trapezoid(10 ** np.interp(x, np.log10(e), np.log10(y)), x) / 0.2
    print(f"  grid points used {np.round(np.log10(e[inside]), 2).tolist()}: mean/exact - 1 = {100 * (y[inside].mean() / exact - 1):+.2f} %")
    print(f"  log-log trapezoid (400 steps):          mean/exact - 1 = {fixed / exact - 1:+.1e}")
