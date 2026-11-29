"""Generate golden outputs for the regression tests from a given source tree.

The golden files are produced once from the code released with arXiv 2603.22900v2
(git tag ``arxiv-v2``) and committed to ``tests/regression/golden/``. Refactored
code must reproduce them bit for bit (see ``test_regression.py``).

Usage (from the repository root)::

    git archive arxiv-v2 src | tar -x -C /tmp/arxiv-v2
    OMP_NUM_THREADS=1 python tests/regression/make_golden.py --src /tmp/arxiv-v2/src

The Starbucks cases need the Kaggle data in ``data/starbucks/``. Golden files were
produced with the versions pinned in ``uv.lock`` and ``OMP_NUM_THREADS=1``.
"""

import argparse
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
REPO = HERE.parents[1]

# Small but non-trivial settings. Each case touches every estimator / learner.
OPE_BASE = dict(
    n_actions=10,
    context_dim=10,
    censoring_correction=-0.4,
    tau=2.0,
    beta=1.0,
    n_test=2000,
    mu_standardization="population",
)
OPE_CASES = [
    dict(n_train=500, rho=0.3, epsilon=0.0),
    dict(n_train=1000, rho=0.1, epsilon=0.2),
]
OPE_SEEDS = [0, 1, 2]

OPL_BASE = dict(
    include_cost=False,
    gradient_methods=["IPS", "DR", "IPCW-IPS", "IPCW-DR"],
    n_actions=10,
    context_dim=10,
    censoring_correction=-0.4,
    hidden_dims=[64, 64],
    tau=2.0,
    n_test=2000,
    mu_standardization="population",
    lr=0.01,
    lambda_lr=0.005,
    n_epochs=15,
    batch_size=256,
    val_split=0.3,
    patience=10,
)
OPL_CASES = [
    dict(n_train=1000, rho=0.3, beta=1.0),
    dict(n_train=1000, rho=0.1, beta=0.0),
]
OPL_SEEDS = [0, 1]

SB_OPE_SEEDS = 3
SB_COPL_SEEDS = (0, 1)


def _import_legacy(src, name):
    # The released scripts import both ``estimators`` (run from src/) and
    # ``src.estimators`` (project root on sys.path), so expose both.
    src = Path(src).resolve()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    if str(src.parent) not in sys.path:
        sys.path.append(str(src.parent))
    return importlib.import_module(name)


# Module names of the experiment code in the two layouts.
LEGACY = {
    "sim_ope": "simulation_ope",
    "sim_opl": "simulation_opl",
    "sb_ope": "starbucks_ope_pipeline",
    "sb_copl": "starbucks_constrained_opl_pipeline",
}
CURRENT = {
    "sim_ope": ("synthetic", "simulation_ope"),
    "sim_opl": ("synthetic", "simulation_opl"),
    "sb_ope": ("starbucks", "run_ope"),
    "sb_copl": ("starbucks", "run_copl"),
}


def load(key, src=None):
    """Import an experiment module from a legacy src/ tree or from experiments/."""
    if src is not None:
        return _import_legacy(src, LEGACY[key])
    sub, name = CURRENT[key]
    path = str(REPO / "experiments" / sub)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(name)


def synthetic_ope(src=None):
    sim_ope = load("sim_ope", src)

    rows = []
    for case in OPE_CASES:
        cfg = {**OPE_BASE, **case}
        for seed in OPE_SEEDS:
            res = sim_ope.run_single_ope_simulation(
                config=cfg, n_train=cfg["n_train"], rho=cfg["rho"], seed=seed
            )
            rows.append({**case, "seed": seed, **res})
    return pd.DataFrame(rows)


def synthetic_opl(src=None):
    sim_opl = load("sim_opl", src)
    rows = []
    for case in OPL_CASES:
        cfg = {**OPL_BASE, **case}
        for seed in OPL_SEEDS:
            res = sim_opl.run_single_opl_simulation(
                config=cfg, n_train=cfg["n_train"], rho=cfg["rho"], seed=seed
            )
            rows.append({**case, "seed": seed, **res})
    return pd.DataFrame(rows)


def _starbucks_workdir():
    """A temporary cwd whose data/starbucks holds links to the Kaggle JSONs."""
    tmp = Path(tempfile.mkdtemp(prefix="golden_sb_"))
    (tmp / "data" / "starbucks").mkdir(parents=True)
    for name in ["portfolio.json", "profile.json", "transcript.json"]:
        src, dst = REPO / "data" / "starbucks" / name, tmp / "data" / "starbucks" / name
        try:
            os.symlink(src, dst)
        except OSError:  # e.g. Windows without symlink privileges
            shutil.copy(src, dst)
    return tmp


def starbucks_ope(src=None):
    work = _starbucks_workdir()
    mod = load("sb_ope", src)
    mod.N_SEEDS = SB_OPE_SEEDS
    mod.DATA_DIR = work / "data" / "starbucks"
    if hasattr(mod, "OUTPUT_DIR"):  # current layout
        mod.OUTPUT_DIR = work / "out"
        mod.main()
        return pd.read_csv(mod.OUTPUT_DIR / "ope_metrics.csv")
    mod.main()  # arXiv v2 layout writes next to the data
    return pd.read_csv(mod.DATA_DIR / "ope_metrics_final.csv")


def starbucks_copl(src=None):
    work = _starbucks_workdir()
    cwd = os.getcwd()
    os.chdir(work)
    try:
        mod = load("sb_copl", src)
        out = work / "out"
        mod.run_copl_experiment(*SB_COPL_SEEDS, output_dir=out)
    finally:
        os.chdir(cwd)
    return pd.read_csv(out / "copl_results_raw.csv")


# golden file name -> producer
CASES = {
    "synthetic_ope": synthetic_ope,
    "synthetic_opl": synthetic_opl,
    "starbucks_ope_metrics": starbucks_ope,
    "starbucks_copl_raw": starbucks_copl,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="source tree to run (e.g. arxiv-v2/src)")
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    args = parser.parse_args()
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for c in args.cases:
        print(f"[golden] {c}", flush=True)
        CASES[c](args.src).to_csv(GOLDEN / f"{c}.csv", index=False)
