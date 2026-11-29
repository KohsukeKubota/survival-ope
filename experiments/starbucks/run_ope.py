from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    StarbucksDataProcessor,
    StarbucksGroundTruth,
    inject_covariate_dependent_censoring,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from survope import (
    DMEstimator,
    DREstimator,
    IPCWDREstimator,
    IPCWIPSEstimator,
    IPSEstimator,
    NuisanceModelWrapper,
)

DATA_DIR = Path("data/starbucks")
OUTPUT_DIR = Path("output/starbucks_ope")
RANDOM_STATE = 42
N_SEEDS = 100
SAMPLE_SIZE = 5000


def main():
    if not (DATA_DIR / "portfolio.json").exists():
        print(f"Error: Data files not found in {DATA_DIR}")
        return

    processor = StarbucksDataProcessor(DATA_DIR)
    df_all, user_cols, portfolio_cols = processor.execute_pipeline()

    all_feature_cols = user_cols + portfolio_cols + ["action"]
    portfolio_master = df_all[["action"] + portfolio_cols].drop_duplicates("action")

    df_env, df_pool = train_test_split(df_all, test_size=0.4, random_state=RANDOM_STATE)

    gt_env = StarbucksGroundTruth(random_state=RANDOM_STATE)
    gt_env.fit(df_env, [c for c in all_feature_cols if c in df_env.columns])

    TAU = 120.0

    results_list = []

    print(f"\nStarting Experiments ({N_SEEDS} trials, Sample Size={SAMPLE_SIZE})...")

    for seed in tqdm(range(N_SEEDS), desc="Experiments"):
        df_eval = df_pool.sample(n=SAMPLE_SIZE, random_state=seed)

        true_rmst_matrix = gt_env.predict_true_rmst(
            df_eval, portfolio_master, user_cols, n_actions=10, tau=TAU
        )
        best_actions = np.argmin(true_rmst_matrix, axis=1)
        EPSILON = 0.1
        n_samples = len(df_eval)
        n_actions = 10
        pi_e_probs = np.ones((n_samples, n_actions)) * (EPSILON / n_actions)
        pi_e_probs[np.arange(n_samples), best_actions] += 1.0 - EPSILON

        gt_value = np.mean(np.sum(pi_e_probs * true_rmst_matrix, axis=1))

        df_eval_censored = inject_covariate_dependent_censoring(
            df_eval, random_state=seed
        )

        df_eval_scaled = df_eval_censored.copy()
        numeric_cols = ["age", "income", "tenure_days"]
        safe_user_cols = [c for c in user_cols if c not in portfolio_cols]
        valid_numeric = [c for c in numeric_cols if c in safe_user_cols]

        scaler = StandardScaler()
        df_eval_scaled[valid_numeric] = scaler.fit_transform(
            df_eval_censored[valid_numeric]
        )

        wrapper = NuisanceModelWrapper()

        wrapper.fit_all(
            train_data=df_eval_scaled,
            context_cols=safe_user_cols,
            action_col="action",
            time_col="T",
            event_col="event",
        )

        estimators = {
            "DM": DMEstimator(wrapper, tau=TAU, n_time_grids=50),
            "IPS": IPSEstimator(wrapper, tau=TAU, n_time_grids=50),
            "DR": DREstimator(wrapper, tau=TAU, n_time_grids=50),
            "IPCW-IPS": IPCWIPSEstimator(wrapper, tau=TAU, n_time_grids=50),
            "IPCW-DR": IPCWDREstimator(wrapper, tau=TAU, n_time_grids=50),
        }

        res = {"seed": seed, "ground_truth": gt_value}
        for name, est in estimators.items():
            try:
                val = est.estimate(df_eval_scaled, pi_e_probs)
                res[name] = val
            except Exception:
                res[name] = np.nan
        results_list.append(res)

    df_results = pd.DataFrame(results_list)
    print("\n--- Aggregated Results (MSE, Bias^2, Variance) ---")

    metrics = []
    est_names = ["DM", "IPS", "DR", "IPCW-IPS", "IPCW-DR"]

    for est in est_names:
        if est not in df_results.columns:
            continue

        valid = df_results[[est, "ground_truth"]].dropna()
        if len(valid) == 0:
            continue

        preds = valid[est].values
        gts = valid["ground_truth"].values

        mse = np.mean((preds - gts) ** 2)
        bias_sq = (np.mean(preds) - np.mean(gts)) ** 2
        variance = np.var(preds)

        metrics.append(
            {"Estimator": est, "MSE": mse, "Bias^2": bias_sq, "Variance": variance}
        )

    df_metrics = pd.DataFrame(metrics)
    print(df_metrics.to_string(index=False, float_format="%.4f"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(OUTPUT_DIR / "ope_results_raw.csv", index=False)
    df_metrics.to_csv(OUTPUT_DIR / "ope_metrics.csv", index=False)
    print(f"Results saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Starbucks OPE experiment (Table 1).")
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS, help="number of trials")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()
    N_SEEDS = args.n_seeds
    OUTPUT_DIR = Path(args.output_dir)
    main()
