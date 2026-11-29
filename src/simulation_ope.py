import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Optional

from data_generator import SurvivalDataGenerator
from estimators import (
    NuisanceModelWrapper,
    MisspecifiedModelWrapper,
    IPSEstimator,
    DREstimator,
    DMEstimator,
    IPCWIPSEstimator,
    IPCWDREstimator,
)


def run_single_ope_simulation(
    config: Dict[str, Any],
    n_train: int,
    rho: float,
    seed: int,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, float]:
    if logger:
        logger.info(
            f"--- [Seed {seed}] Start Simulation (n_train={n_train}, rho={rho}) ---"
        )
    gen = SurvivalDataGenerator(
        n_actions=config["n_actions"],
        context_dim=config["context_dim"],
        tau=config["tau"],
        rho=rho,
        beta=config["beta"],
        censoring_correlation=config.get("censoring_correction", 0.0),
        random_state=seed,
        mu_standardization=config.get("mu_standardization", "population"),
    )

    train_raw = gen.generate_log_data(n_samples=n_train)

    context_cols = [f"x_{i}" for i in range(config["context_dim"])]
    df_train = pd.DataFrame(train_raw["context"], columns=context_cols)
    df_train["action"] = train_raw["action"]
    df_train["T"] = train_raw["T"]
    df_train["event"] = train_raw["event"]
    df_train["ps"] = train_raw["propensity_score"]

    if logger:
        n_samples = len(df_train)
        n_censored = n_samples - df_train["event"].sum()
        censoring_rate = n_censored / n_samples
        avg_T = df_train["T"].mean()
        logger.info(
            f"  [Seed {seed}] Data Stats: N={n_samples}, "
            f"Censored={n_censored} ({censoring_rate:.2%}), Avg T={avg_T:.3f}"
        )
        if censoring_rate == 0:
            logger.warning(
                f"  [Seed {seed}] WARNING: No censoring events in training data!"
            )

    test_raw = gen.generate_test_data(n_test=config["n_test"])
    ground_truth = gen.calc_ground_truth_policy_value(
        test_data=test_raw, epsilon=config["epsilon"]
    )
    if logger:
        logger.info(f"  [Seed {seed}] Ground Truth Policy Value: {ground_truth:.3f}")

    lambda_L, _ = gen._compute_lambda_L_and_C_base(train_raw["context"])
    true_rmst_train = gen.get_true_rmst(lambda_L)
    best_actions = np.argmax(true_rmst_train, axis=1)

    n_samples = len(df_train)
    n_actions = config["n_actions"]
    eps = config["epsilon"]

    pi_e_probs = np.ones((n_samples, n_actions)) * (eps / n_actions)
    pi_e_probs[np.arange(n_samples), best_actions] += 1.0 - eps

    misspecify_ps = config.get("misspecify_ps", False)
    misspecify_outcome = config.get("misspecify_outcome", False)

    if logger:
        logger.info(
            f"[Seed {seed}] Fitting nuisance models... "
            f"(misspecify_ps={misspecify_ps}, misspecify_outcome={misspecify_outcome})"
        )

    if misspecify_ps or misspecify_outcome:
        wrapper = MisspecifiedModelWrapper(misspecify_ps, misspecify_outcome)
    else:
        wrapper = NuisanceModelWrapper()

    wrapper.fit_all(
        train_data=df_train,
        context_cols=context_cols,
        action_col="action",
        time_col="T",
        event_col="event",
    )
    if logger:
        logger.info(f"[Seed {seed}] Model fitting complete.")

    estimators = {
        "IPS": IPSEstimator(wrapper, tau=config["tau"], n_time_grids=100),
        "DR": DREstimator(wrapper, tau=config["tau"], n_time_grids=100),
        "DM": DMEstimator(wrapper, tau=config["tau"], n_time_grids=100),
        "IPCW-IPS": IPCWIPSEstimator(wrapper, tau=config["tau"], n_time_grids=100),
        "IPCW-DR": IPCWDREstimator(wrapper, tau=config["tau"], n_time_grids=100),
    }

    results = {"ground_truth": ground_truth}

    for name, est in estimators.items():
        try:
            val = est.estimate(df_train, pi_e_probs)
            results[name] = val
            if logger:
                logger.info(f"  [Seed {seed}] {name} Estimate: {val:.3f}")
        except Exception as e:
            if logger:
                logger.error(f"Error in {name} with seed {seed}: {e}")
            results[name] = np.nan
    if logger:
        formatted_results = {k: f"{v:.3f}" for k, v in results.items()}
        logger.info(f"--- [Seed {seed}] Simulation Results: {formatted_results} ---")

    return results
