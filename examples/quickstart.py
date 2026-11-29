"""Quickstart: evaluate and learn a policy from censored logged data with survope.

    python examples/quickstart.py
"""

import numpy as np
import pandas as pd

from survope import (
    DMEstimator,
    IPCWDREstimator,
    IPCWIPSEstimator,
    IPSEstimator,
    NuisanceModelWrapper,
    OffPolicyGradientLearner,
    SurvivalDataGenerator,
)

TAU = 2.0  # horizon of the restricted mean survival time (RMST)

# 1. Logged data with right-censored survival times.
gen = SurvivalDataGenerator(n_actions=10, context_dim=10, tau=TAU, rho=0.3, random_state=0)
log = gen.generate_log_data(n_samples=2000)
cols = [f"x_{i}" for i in range(10)]
df = pd.DataFrame(log["context"], columns=cols)
df["action"], df["T"], df["event"] = log["action"], log["T"], log["event"]
print(f"censoring rate: {1 - df['event'].mean():.1%}")

# 2. Nuisance models: propensity score, censoring and outcome (Cox) models.
nuisance = NuisanceModelWrapper()
nuisance.fit_all(df, context_cols=cols, action_col="action", time_col="T", event_col="event")

# 3. Off-policy evaluation of an epsilon-greedy target policy.
best = gen.get_true_rmst(gen._compute_lambda_L_and_C_base(log["context"])[0]).argmax(axis=1)
pi_e = np.full((len(df), 10), 0.1 / 10)
pi_e[np.arange(len(df)), best] += 0.9

test = gen.generate_test_data(n_test=20000)
print(f"true value: {gen.calc_ground_truth_policy_value(test_data=test, epsilon=0.1):.3f}")
for name, est in {
    "DM": DMEstimator,
    "IPS (naive)": IPSEstimator,
    "IPCW-IPS": IPCWIPSEstimator,
    "IPCW-DR": IPCWDREstimator,
}.items():
    value = est(nuisance, tau=TAU, n_time_grids=100).estimate(df, pi_e)
    print(f"{name:>12}: {value:.3f}")

# 4. Off-policy learning: maximize the RMST with the IPCW-DR policy gradient.
learner = OffPolicyGradientLearner(
    context_dim=10, n_actions=10, estimator_type="IPCW-DR", tau=TAU, n_epochs=100, random_state=0
)
learner.fit(df, nuisance)
pi = learner.predict_prob(test["context"])
print(f"RMST of a uniform random policy: {test['true_rmst'].mean():.3f}")
print(f"RMST of the learned policy:      {np.mean(np.sum(pi * test['true_rmst'], axis=1)):.3f}")
