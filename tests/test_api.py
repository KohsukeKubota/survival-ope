"""Smoke tests of the public API on a small synthetic problem."""

import numpy as np
import pandas as pd
import pytest

import survope
from survope import (
    DMEstimator,
    DREstimator,
    IPCWDREstimator,
    IPCWIPSEstimator,
    IPSEstimator,
    NuisanceModelWrapper,
    OffPolicyGradientLearner,
    SurvivalDataGenerator,
)

N_ACTIONS, DIM, TAU = 5, 4, 2.0


@pytest.fixture(scope="module")
def problem():
    gen = SurvivalDataGenerator(n_actions=N_ACTIONS, context_dim=DIM, tau=TAU, rho=0.3,
                                random_state=0, n_reference=20000)
    log = gen.generate_log_data(n_samples=600)
    cols = [f"x_{i}" for i in range(DIM)]
    df = pd.DataFrame(log["context"], columns=cols)
    df["action"], df["T"], df["event"] = log["action"], log["T"], log["event"]
    nuisance = NuisanceModelWrapper()
    nuisance.fit_all(df, context_cols=cols, action_col="action", time_col="T", event_col="event")
    return gen, df, nuisance


def test_public_api():
    for name in survope.__all__:
        assert hasattr(survope, name)


def test_data_is_censored(problem):
    _, df, _ = problem
    assert 0.0 < 1 - df["event"].mean() < 1.0
    assert (df["T"] > 0).all()


@pytest.mark.parametrize(
    "estimator", [DMEstimator, IPSEstimator, DREstimator, IPCWIPSEstimator, IPCWDREstimator]
)
def test_estimators_return_finite_rmst(problem, estimator):
    _, df, nuisance = problem
    pi_e = np.full((len(df), N_ACTIONS), 1.0 / N_ACTIONS)
    value = estimator(nuisance, tau=TAU, n_time_grids=50).estimate(df, pi_e)
    assert np.isfinite(value)
    assert 0.0 < value <= TAU * 1.5


def test_learner_outputs_distribution(problem):
    gen, df, nuisance = problem
    learner = OffPolicyGradientLearner(context_dim=DIM, n_actions=N_ACTIONS,
                                       estimator_type="IPCW-DR", tau=TAU, n_epochs=3,
                                       random_state=0)
    learner.fit(df, nuisance)
    probs = learner.predict_prob(df[[f"x_{i}" for i in range(DIM)]].values)
    assert probs.shape == (len(df), N_ACTIONS)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
