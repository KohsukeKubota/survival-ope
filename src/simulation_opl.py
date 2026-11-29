import numpy as np
import pandas as pd
import logging
from scipy.special import softmax
from typing import Dict, Any, Optional
from pathlib import Path

from data_generator import SurvivalDataGenerator
from estimators import NuisanceModelWrapper
from learners import (
    RegressionLearner,
    ConstrainedRegressionLearner,
    OffPolicyGradientLearner,
    PrimalDualLearner,
)


def run_single_opl_simulation(
    config: Dict[str, Any],
    n_train: int,
    rho: float,
    seed: int,
    output_dir: Path = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, float]:
    if logger:
        logger.info(
            f"--- [Seed {seed}] Start Simulation (n_train={n_train}, rho={rho}) ---"
        )

    include_cost = config.get("include_cost", False)

    budget = config.get("budget", None)

    val_split = config.get("val_split", 0.3)
    patience = config.get("patience", 10)

    hidden_dims = config.get("hidden_dims", [32, 32])

    censoring_correlation = config.get("censoring_correction", 0.0)

    gen = SurvivalDataGenerator(
        n_actions=config["n_actions"],
        context_dim=config["context_dim"],
        tau=config["tau"],
        rho=rho,
        beta=config["beta"],
        kappa=config.get("kappa", 1.0),
        sigma_c=config.get("sigma_c", 0.1),
        censoring_correlation=censoring_correlation,
        random_state=seed,
        mu_standardization=config.get("mu_standardization", "population"),
    )

    if logger:
        logger.info(f"  [Seed {seed}] Generating training data...")

    train_raw = gen.generate_log_data(n_samples=n_train)
    context_cols = [f"x_{i}" for i in range(config["context_dim"])]
    df_train = pd.DataFrame(train_raw["context"], columns=context_cols)
    df_train["action"] = train_raw["action"]
    df_train["T"] = train_raw["T"]
    df_train["event"] = train_raw["event"]
    df_train["ps"] = train_raw["propensity_score"]

    if include_cost and "cost" in train_raw:
        df_train["cost"] = train_raw["cost"]

    if logger:
        logger.info(f"  [Seed {seed}] Generating test data...")

    test_raw = gen.generate_test_data(n_test=config["n_test"])
    X_test = test_raw["context"]
    true_rmst_test = test_raw["true_rmst"]

    true_cost_test = None
    if include_cost:
        true_cost_test = test_raw.get("true_cost")

    if logger:
        logger.info(f"  [Seed {seed}] Fitting nuisance models...")

    wrapper = NuisanceModelWrapper()
    wrapper.fit_all(
        train_data=df_train,
        context_cols=context_cols,
        action_col="action",
        time_col="T",
        event_col="event",
        cost_col="cost" if include_cost else None,
    )

    learners = {}

    if budget is None:
        reg_learner = RegressionLearner(
            context_dim=config["context_dim"],
            n_actions=config["n_actions"],
            tau=config["tau"],
        )
        learners["Regression"] = reg_learner
    else:
        reg_learner = ConstrainedRegressionLearner(
            context_dim=config["context_dim"],
            n_actions=config["n_actions"],
            tau=config["tau"],
            budget=budget,
        )
        learners["Regression"] = reg_learner

    gradient_methods = config.get("gradient_methods", ["IPCW-DR"])

    for method in gradient_methods:
        if budget is not None:
            learners[f"{method}"] = PrimalDualLearner(
                context_dim=config["context_dim"],
                n_actions=config["n_actions"],
                estimator_type=method,
                tau=config["tau"],
                budget=budget,
                lambda_lr=config.get("lambda_lr", 0.01),
                initial_lambda=config.get("initial_lambda", 0.0),
                lr=config.get("lr", 0.01),
                n_epochs=config.get("n_epochs", 150),
                batch_size=config.get("batch_size", 256),
                weight_decay=config.get("weight_decay", 1e-4),
                random_state=seed,
                hidden_dims=hidden_dims,
                safety_margin=config.get("safety_margin", 0.1),
            )
        else:
            penalty_lambda = config.get("penalty_lambda", 0.0) if include_cost else 0.0
            learners[method] = OffPolicyGradientLearner(
                context_dim=config["context_dim"],
                n_actions=config["n_actions"],
                estimator_type=method,
                tau=config["tau"],
                lr=config.get("lr", 0.01),
                n_epochs=config.get("n_epochs", 100),
                batch_size=config.get("batch_size", 256),
                random_state=seed,
                penalty_lambda=penalty_lambda,
                hidden_dims=hidden_dims,
            )

    results = {}

    lambda_L_test, _ = gen._compute_lambda_L_and_C_base(X_test)
    true_rmst_for_pi0 = gen.get_true_rmst(lambda_L_test)
    logits = config["beta"] * true_rmst_for_pi0
    pi_0_test = softmax(logits, axis=1)

    val_beh_rmst = np.mean(np.sum(pi_0_test * true_rmst_test, axis=1))
    results["Behavior_RMST"] = val_beh_rmst

    if include_cost and true_cost_test is not None:
        val_beh_cost = np.mean(np.sum(pi_0_test * true_cost_test, axis=1))
        results["Behavior_Cost"] = val_beh_cost

    if logger:
        logger.info(
            f"  [Seed {seed}] Training and evaluating learners: {list(learners.keys())}..."
        )
    for name, learner in learners.items():
        if logger:
            logger.info(f"    [Seed {seed}] Fitting {name}...")
        try:
            learner.fit(df_train, wrapper, val_split=val_split, patience=patience)

            if (
                hasattr(learner, "history")
                and learner.history
                and output_dir is not None
            ):
                hist_df = pd.DataFrame(learner.history)
                if not hist_df.empty:
                    if not output_dir.exists():
                        output_dir.mkdir(parents=True, exist_ok=True)
                    budget_str = (
                        f"_bud{config.get('budget')}"
                        if config.get("budget") is not None
                        else ""
                    )
                    ntrain_str = f"_n{n_train}"
                    filename = f"history_{name}{budget_str}{ntrain_str}_seed{seed}.csv"
                    hist_path = output_dir / filename
                    hist_df.to_csv(hist_path, index=False)

            pi_probs = learner.predict_prob(X_test, deterministic=False)

            val_rmst = np.mean(np.sum(pi_probs * true_rmst_test, axis=1))
            results[f"{name}_RMST"] = val_rmst

            if include_cost and true_cost_test is not None:
                val_cost = np.mean(np.sum(pi_probs * true_cost_test, axis=1))
                results[f"{name}_Cost"] = val_cost

                if logger:
                    cost_info = (
                        f", Cost={val_cost:.4f}"
                        if include_cost and true_cost_test is not None
                        else ""
                    )
                    logger.info(
                        f"    [Seed {seed}] {name} Done. RMST={val_rmst:.4f}{cost_info}"
                    )

        except Exception as e:
            msg = f"Error in OPL {name} with seed {seed}: {e}"
            if logger:
                logger.error(f"    [Seed {seed}] {msg}")
            else:
                print(msg)

            results[f"{name}_RMST"] = np.nan
            if include_cost:
                results[f"{name}_Cost"] = np.nan

    return results
