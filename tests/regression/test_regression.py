"""Regression tests against the code released with arXiv v2 (tag ``arxiv-v2``).

On the reference platform (macOS on Apple silicon, with the versions in ``uv.lock``)
the outputs must match the golden files bit for bit. Floating-point results can differ
in the last digits on other CPUs and BLAS builds, and these differences grow during
neural-network training, so other platforms are checked with a tolerance instead.
Set ``SURVOPE_EXACT=1`` or ``0`` to override the choice.
"""

import json
import os
import platform
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_golden  # noqa: E402

HAS_DATA = (make_golden.REPO / "data" / "starbucks" / "transcript.json").exists()
REFERENCE_PLATFORM = platform.system() == "Darwin" and platform.machine() == "arm64"
EXACT = os.environ.get("SURVOPE_EXACT", "1" if REFERENCE_PLATFORM else "0") == "1"

# Tolerances for non-reference platforms: (rtol, atol) per golden file.
# Measured in CI (2026-11-29, max relative difference from the golden files):
# synthetic OPE 2e-13 (Windows) / 4e-16 (Linux), synthetic OPL 3e-7 / 5e-7.
# The Starbucks cases have not been measured off the reference platform.
TOLERANCE = {
    "synthetic_ope": (1e-9, 1e-12),
    "synthetic_opl": (1e-5, 1e-8),
    "starbucks_ope_metrics": (1e-6, 1e-9),
    "starbucks_copl_raw": (1e-3, 1e-6),
}
REPORT = os.environ.get("SURVOPE_DIFF_REPORT")  # optional JSON file collecting the diffs


def _record(name, golden, current):
    if not REPORT:
        return
    num = golden.select_dtypes("number").columns
    abs_diff = (current[num] - golden[num]).abs().astype(float)
    rel_diff = abs_diff / golden[num].abs().astype(float).clip(lower=1e-12)
    path = Path(REPORT)
    report = json.loads(path.read_text()) if path.exists() else {}
    report[name] = {
        "platform": f"{platform.system()} {platform.machine()}",
        "max_abs": float(np.nanmax(abs_diff.values)),
        "max_rel": float(np.nanmax(rel_diff.values)),
        "max_rel_by_column": {c: float(rel_diff[c].max()) for c in num},
    }
    path.write_text(json.dumps(report, indent=2))


def _check(name):
    golden = pd.read_csv(make_golden.GOLDEN / f"{name}.csv")
    current = make_golden.CASES[name]()
    # Round-trip through CSV so both sides are parsed identically.
    current = pd.read_csv(StringIO(current.to_csv(index=False)))
    _record(name, golden, current)
    if EXACT:
        pd.testing.assert_frame_equal(current, golden, check_exact=True)
    else:
        rtol, atol = TOLERANCE[name]
        pd.testing.assert_frame_equal(current, golden, check_exact=False, rtol=rtol, atol=atol)


def test_synthetic_ope():
    _check("synthetic_ope")


def test_synthetic_opl():
    _check("synthetic_opl")


@pytest.mark.starbucks
@pytest.mark.skipif(not HAS_DATA, reason="Starbucks data not found")
def test_starbucks_ope():
    _check("starbucks_ope_metrics")


@pytest.mark.starbucks
@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="Starbucks data not found")
def test_starbucks_copl():
    _check("starbucks_copl_raw")
