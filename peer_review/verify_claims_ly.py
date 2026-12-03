"""Reviewer's checks for comments C4 and C5 of the Week 11 peer review (Thanh Ly, PHYS 7440).

Small, self-contained experiments with NumPy and Matplotlib (no code from the reviewed repository):
  C4  Matplotlib's PDF backend writes the creation time into the file, so two saves of the same
      figure differ; metadata={"CreationDate": None} makes them byte-identical.
  C5  A NaN passes a range check written as (r < lo) | (r > hi); the mean of an empty bin is NaN
      (only a RuntimeWarning); json.dumps writes NaN, which is not valid JSON.

Usage:  python peer_review/verify_claims_ly.py
"""

import io
import json
import time
import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def pdf_bytes(**savefig_kwargs):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", dpi=200, **savefig_kwargs)
    plt.close(fig)
    return buf.getvalue()


# C4
first = pdf_bytes(); time.sleep(1.1); second = pdf_bytes()
fixed_1 = pdf_bytes(metadata={"CreationDate": None}); time.sleep(1.1); fixed_2 = pdf_bytes(metadata={"CreationDate": None})
print(f"C4  Matplotlib {matplotlib.__version__}: default PDFs identical: {first == second}; "
      f"with CreationDate=None identical: {fixed_1 == fixed_2}")

# C5
ratio = np.array([0.95, np.nan, 1.02])
print(f"C5  NaN flagged by (r < 0.8) | (r > 1.2): {bool(((ratio < 0.8) | (ratio > 1.2)).any())}; "
      f"with ~np.isfinite(r) added: {bool((~np.isfinite(ratio) | (ratio < 0.8) | (ratio > 1.2)).any())}")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    empty_mean = np.array([]).mean()
print(f"C5  mean of an empty bin: {empty_mean} ({caught[0].category.__name__ if caught else 'no warning'}); "
      f"json.dumps gives {json.dumps({'R': float('nan')})}")
