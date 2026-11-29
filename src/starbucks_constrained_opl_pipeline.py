import pandas as pd
import numpy as np
import torch
import copy
import json
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import sys
from tqdm import tqdm
import logging

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from estimators import NuisanceModelWrapper
from learners import (
    OffPolicyGradientLearner,
    PrimalDualLearner,
    RegressionLearner,
    ConstrainedRegressionLearner,
)
from starbucks_ope_pipeline import (
    StarbucksDataProcessor,
    StarbucksGroundTruth,
    inject_covariate_dependent_censoring,
)

DATA_DIR = Path("data/starbucks")
OUTPUT_DIR = Path("output/starbucks_copl")
RANDOM_STATE = 42

N_SEEDS = 100
SAMPLE_SIZE = 5000
N_TEST = 5000

LR = 0.001
LAMBDA_LR = 0.05
BATCH_SIZE = 512
N_EPOCHS = 500
HIDDEN_DIMS = [64, 64]
VAL_SPLIT = 0.3
SAFETY_MARGIN = 0.05
INITIAL_LAMBDA = 3.0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MinimizingPrimalDualLearner(PrimalDualLearner):
    def _calculate_batch_loss(
        self, batch, t_G_hat, t_S_hat, t_C_hat=None, current_lambda=None
    ):
        _, estimated_rmst, estimated_cost, avg_w, max_w = super()._calculate_batch_loss(
            batch, t_G_hat, t_S_hat, t_C_hat, current_lambda
        )

        lam = current_lambda if current_lambda is not None else self.penalty_lambda

        loss = estimated_rmst + lam * estimated_cost

        return loss, estimated_rmst, estimated_cost, avg_w, max_w

    def fit(
        self,
        df_train: pd.DataFrame,
        nuisance_wrapper: NuisanceModelWrapper,
        val_split: float = 0.3,
        patience: int = 20,
        **kwargs,
    ):
        self.use_cost_constraint = True
        self._init_history()
        self.history.update({"cost": [], "lambda": []})

        indices = np.arange(len(df_train))
        np.random.seed(42)
        np.random.shuffle(indices)
        split_idx = int(len(df_train) * (1 - val_split))

        df_t = df_train.iloc[indices[:split_idx]]
        df_v = df_train.iloc[indices[split_idx:]] if val_split > 0 else None

        train_loader, t_G_t, t_S_t, t_C_t = self._prepare_dataset(
            df_t, nuisance_wrapper
        )
        val_loader, t_G_v, t_S_v, t_C_v = (
            self._prepare_dataset(df_v, nuisance_wrapper)
            if df_v is not None
            else (None, None, None, None)
        )

        best_feasible_rmst = float("inf")
        best_state = None

        effective_budget = self.budget - self.safety_margin

        with tqdm(
            total=self.n_epochs, desc=f"PD-{self.estimator_type}", leave=False
        ) as pbar:
            for epoch in range(self.n_epochs):
                self.policy.train()
                epoch_loss, epoch_rmst, epoch_cost = 0.0, 0.0, 0.0
                total_norm, total_ipcw_w, max_ipcw_w_epoch = 0.0, 0.0, 0.0
                n_batches = 0

                for batch in train_loader:
                    loss, rmst, cost, avg_w, max_w = self._calculate_batch_loss(
                        batch, t_G_t, t_S_t, t_C_t, self.current_lambda
                    )
                    self.optimizer.zero_grad()
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                    self.optimizer.step()

                    epoch_loss += loss.item()
                    epoch_rmst += rmst.item()
                    epoch_cost += cost.item()
                    total_ipcw_w += avg_w
                    max_ipcw_w_epoch = max(max_ipcw_w_epoch, max_w)
                    n_batches += 1

                self.policy.eval()
                v_loss, v_rmst, v_cost = np.nan, np.nan, np.nan
                if val_loader:
                    with torch.no_grad():
                        v_metrics = [
                            self._calculate_batch_loss(
                                b, t_G_v, t_S_v, t_C_v, self.current_lambda
                            )
                            for b in val_loader
                        ]
                        v_loss = np.mean([m[0].item() for m in v_metrics])
                        v_rmst = np.mean([m[1].item() for m in v_metrics])
                        v_cost = np.mean([m[2].item() for m in v_metrics])

                check_rmst = (
                    v_rmst if not np.isnan(v_rmst) else (epoch_rmst / n_batches)
                )
                check_cost = (
                    v_cost if not np.isnan(v_cost) else (epoch_cost / n_batches)
                )

                violation = check_cost - effective_budget
                self.current_lambda = max(
                    0.0, self.current_lambda + self.lambda_lr * violation
                )

                if check_cost <= self.budget:
                    if check_rmst < best_feasible_rmst:
                        best_feasible_rmst = check_rmst
                        best_state = copy.deepcopy(self.policy.state_dict())

                self.history["epoch"].append(epoch)
                self.history["loss"].append(epoch_loss / n_batches)
                self.history["rmst"].append(check_rmst)
                self.history["cost"].append(check_cost)
                self.history["lambda"].append(self.current_lambda)

                pbar.set_postfix(
                    rmst=f"{check_rmst:.3f}",
                    cost=f"{check_cost:.3f}",
                    lam=f"{self.current_lambda:.2f}",
                )
                pbar.update(1)

        if best_state:
            self.policy.load_state_dict(best_state)
            if logger:
                logger.info(
                    f"Loaded best feasible model for {self.estimator_type}. RMST: {best_feasible_rmst:.4f}"
                )
        else:
            logger.warning(
                f"No feasible model found for {self.estimator_type}. Using last state."
            )


class MinimizingOffPolicyGradientLearner(OffPolicyGradientLearner):
    def _calculate_batch_loss(
        self, batch, t_G_hat, t_S_hat, t_C_hat=None, current_lambda=None
    ):
        _, estimated_rmst, estimated_cost, avg_w, max_w = super()._calculate_batch_loss(
            batch, t_G_hat, t_S_hat, t_C_hat, current_lambda
        )
        loss = estimated_rmst
        return loss, estimated_rmst, estimated_cost, avg_w, max_w


class MinimizingRegressionLearner(RegressionLearner):
    def predict_prob(self, x: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if self.nuisance_model is None:
            raise RuntimeError("Learner must be fitted first.")

        df_x = pd.DataFrame(x, columns=self.nuisance_model.context_cols)
        rmst_preds = self._predict_rmst(df_x)
        best_actions = np.argmin(rmst_preds, axis=1)

        n_samples = x.shape[0]
        policy_probs = np.zeros((n_samples, self.n_actions))
        policy_probs[np.arange(n_samples), best_actions] = 1.0
        return policy_probs


class MinimizingConstrainedRegressionLearner(ConstrainedRegressionLearner):
    def predict_prob(self, x: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if self.nuisance_model is None:
            raise RuntimeError("Learner must be fitted first.")

        n_samples = x.shape[0]
        df_x = pd.DataFrame(x, columns=self.nuisance_model.context_cols)

        rmst_preds = self._predict_rmst(df_x)
        cost_preds = self.nuisance_model.predict_cost(df_x)

        policy_probs = np.zeros((n_samples, self.n_actions))
        effective_budget = self.budget - self.safety_margin

        for i in range(n_samples):
            feasible_mask = cost_preds[i] <= effective_budget
            feasible_indices = np.where(feasible_mask)[0]

            if len(feasible_indices) > 0:
                feasible_rmst = rmst_preds[i][feasible_indices]
                best_idx_in_feasible = np.argmin(feasible_rmst)
                best_action = feasible_indices[best_idx_in_feasible]
            else:
                best_action = np.argmin(cost_preds[i])

            policy_probs[i, best_action] = 1.0
        return policy_probs


class BoostedGroundTruth(StarbucksGroundTruth):
    def __init__(self, high_cost_action, random_state=42):
        super().__init__(random_state)
        self.high_cost_action = high_cost_action

    def _apply_nonlinear_boost(self, X_df, action_array, values):
        new_values = values.astype(np.float64).copy()
        is_target_action = action_array == self.high_cost_action

        cond_income = X_df["income"] > 65000
        cond_age = X_df["age"] < 55
        target_mask = is_target_action & (cond_income | cond_age)

        if np.isscalar(new_values):
            if np.any(target_mask):
                new_values *= 0.1
        else:
            new_values[target_mask] *= 0.1
        return new_values


class CostGroundTruth:
    def __init__(self, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, df_env, feature_cols):
        self.feature_cols = feature_cols
        X = df_env[feature_cols]
        y = df_env["cost"]
        self.model.fit(X, y)

    def predict_true_cost(
        self, df_eval, portfolio_master, user_feature_cols, n_actions=10
    ):
        n_samples = len(df_eval)
        cost_matrix = np.zeros((n_samples, n_actions))
        portfolio_dict = portfolio_master.set_index("action").to_dict("index")

        for a in range(n_actions):
            X_counterfactual = df_eval[user_feature_cols].copy()
            X_counterfactual["action"] = a
            pf_feats = portfolio_dict[a]
            for col, val in pf_feats.items():
                X_counterfactual[col] = val
            cost_matrix[:, a] = self.model.predict(X_counterfactual[self.feature_cols])
        return cost_matrix


def run_copl_experiment(seed_start=0, seed_end=N_SEEDS, output_dir=OUTPUT_DIR):
    # Seeds are independent (each trial re-seeds its sampling, censoring and
    # torch initialisation), so the range can be split across processes and
    # the raw CSVs concatenated with summarize_copl_results().
    OUTPUT_DIR = Path(output_dir)
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processor = StarbucksDataProcessor(DATA_DIR)
    df_all, user_cols, portfolio_cols = processor.execute_pipeline()
    all_feature_cols = user_cols + portfolio_cols + ["action"]
    portfolio_master = df_all[["action"] + portfolio_cols].drop_duplicates("action")

    if "reward" in portfolio_master.columns:
        high_cost_idx = portfolio_master.loc[
            portfolio_master["reward"].idxmax(), "action"
        ]
    else:
        high_cost_idx = 0

    df_env, df_pool = train_test_split(df_all, test_size=0.4, random_state=RANDOM_STATE)

    gt_rmst = BoostedGroundTruth(
        high_cost_action=high_cost_idx, random_state=RANDOM_STATE
    )
    gt_rmst.fit(df_env, [c for c in all_feature_cols if c in df_env.columns])

    gt_cost = CostGroundTruth(random_state=RANDOM_STATE)
    gt_cost.fit(df_env, [c for c in all_feature_cols if c in df_env.columns])

    df_test_base = df_pool.sample(n=min(N_TEST, len(df_pool)), random_state=999)
    TAU = 120.0
    true_rmst_test = gt_rmst.predict_true_rmst(
        df_test_base, portfolio_master, user_cols, n_actions=10, tau=TAU
    )
    true_cost_test = gt_cost.predict_true_cost(
        df_test_base, portfolio_master, user_cols, n_actions=10
    )
    X_test_input = df_test_base[user_cols].values

    behavior_actions = df_test_base["action"].values
    behavior_cost_mean = true_cost_test[
        np.arange(len(df_test_base)), behavior_actions
    ].mean()
    behavior_rmst_mean = true_rmst_test[
        np.arange(len(df_test_base)), behavior_actions
    ].mean()

    BUDGET = behavior_cost_mean * 0.80

    logger.info(
        f"Behavior - RMST: {behavior_rmst_mean:.4f}, Cost: {behavior_cost_mean:.4f}"
    )
    logger.info(f"Target BUDGET: {BUDGET:.4f}")
    with open(OUTPUT_DIR / "copl_meta.json", "w") as f:
        json.dump(
            {
                "behavior_rmst": float(behavior_rmst_mean),
                "behavior_cost": float(behavior_cost_mean),
                "budget": float(BUDGET),
            },
            f,
            indent=2,
        )

    results = []
    logger.info(f"--- Starting Experiments (Seeds={seed_start}..{seed_end - 1}) ---")

    for seed in tqdm(range(seed_start, seed_end), desc="Experiment Seeds"):
        df_train_base = df_pool.sample(n=SAMPLE_SIZE, random_state=seed)
        df_train_base["T"] = gt_rmst._apply_nonlinear_boost(
            df_train_base, df_train_base["action"], df_train_base["T"].values
        )
        df_train = inject_covariate_dependent_censoring(
            df_train_base, random_state=seed
        )

        scaler = StandardScaler()
        df_train_scaled = df_train.copy()
        df_test_scaled = df_test_base.copy()
        num_cols = ["age", "income", "tenure_days"]
        if all(c in df_train.columns for c in num_cols):
            scaler.fit(df_train[num_cols])
            df_train_scaled[num_cols] = scaler.transform(df_train[num_cols])
            df_test_scaled[num_cols] = scaler.transform(df_test_base[num_cols])
        X_test_scaled = df_test_scaled[user_cols].values

        wrapper = NuisanceModelWrapper()
        wrapper.fit_all(
            train_data=df_train_scaled,
            context_cols=user_cols,
            action_col="action",
            time_col="T",
            event_col="event",
            cost_col="cost",
        )

        learners = {}

        learners["Unconstrained_Regression"] = MinimizingRegressionLearner(
            context_dim=len(user_cols), n_actions=10, tau=TAU
        )
        learners["Unconstrained_Regression"].fit(df_train_scaled, wrapper)

        for est_type in ["IPS", "DR", "IPCW-IPS", "IPCW-DR"]:
            learners[f"Unconstrained_{est_type}"] = MinimizingOffPolicyGradientLearner(
                context_dim=len(user_cols),
                n_actions=10,
                estimator_type=est_type,
                tau=TAU,
                lr=LR,
                n_epochs=N_EPOCHS,
                batch_size=BATCH_SIZE,
                hidden_dims=HIDDEN_DIMS,
                random_state=seed,
                penalty_lambda=0.0,
            )

        learners["Constrained_Regression"] = MinimizingConstrainedRegressionLearner(
            context_dim=len(user_cols),
            n_actions=10,
            tau=TAU,
            budget=BUDGET,
            safety_margin=SAFETY_MARGIN,
        )
        learners["Constrained_Regression"].fit(df_train_scaled, wrapper)

        for est_type in ["IPS", "DR", "IPCW-IPS", "IPCW-DR"]:
            learners[f"Constrained_{est_type}"] = MinimizingPrimalDualLearner(
                context_dim=len(user_cols),
                n_actions=10,
                estimator_type=est_type,
                tau=TAU,
                budget=BUDGET,
                lambda_lr=LAMBDA_LR,
                initial_lambda=INITIAL_LAMBDA,
                safety_margin=SAFETY_MARGIN,
                lr=LR,
                n_epochs=N_EPOCHS,
                batch_size=BATCH_SIZE,
                hidden_dims=HIDDEN_DIMS,
                random_state=seed,
            )

        for name, learner in learners.items():
            try:
                if isinstance(
                    learner,
                    (MinimizingOffPolicyGradientLearner, MinimizingPrimalDualLearner),
                ):
                    learner.fit(
                        df_train_scaled,
                        wrapper,
                        val_split=VAL_SPLIT,
                        patience=N_EPOCHS + 10,
                    )

                pi_probs = learner.predict_prob(X_test_scaled, deterministic=True)
                true_rmst_val = np.mean(np.sum(pi_probs * true_rmst_test, axis=1))
                true_cost_val = np.mean(np.sum(pi_probs * true_cost_test, axis=1))
                is_feasible = true_cost_val <= BUDGET
                lam_final = (
                    learner.current_lambda
                    if hasattr(learner, "current_lambda")
                    else 0.0
                )

                results.append(
                    {
                        "seed": seed,
                        "learner": name,
                        "est_type": (
                            "Constrained" if "Constrained" in name else "Unconstrained"
                        ),
                        "base_estimator": name.split("_")[1],
                        "true_rmst": true_rmst_val,
                        "true_cost": true_cost_val,
                        "budget": BUDGET,
                        "is_feasible": is_feasible,
                        "lambda_final": lam_final,
                    }
                )
            except Exception as e:
                logger.error(f"Error in {name}, seed {seed}: {e}")

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUTPUT_DIR / "copl_results_raw.csv", index=False)

    summarize_copl_results(df_res, OUTPUT_DIR, BUDGET)
    print(f"\nBehavior RMST: {behavior_rmst_mean:.4f}, Cost: {behavior_cost_mean:.4f}")


def summarize_copl_results(df_res, output_dir, budget):
    summary = (
        df_res.groupby(["learner"])
        .agg(
            {
                "true_rmst": ["mean", "std"],
                "true_cost": ["mean", "std"],
                "is_feasible": "mean",
                "lambda_final": "mean",
            }
        )
        .reset_index()
    )

    print("\n=== COPL Experiment Results ===")
    print(f"Target Budget: {budget:.4f}")
    print(summary.to_string())
    summary.to_csv(Path(output_dir) / "copl_summary.csv")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-end", type=int, default=N_SEEDS)
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument(
        "--merge",
        nargs="+",
        default=None,
        help="Concatenate copl_results_raw.csv from these shard dirs and summarize.",
    )
    args = parser.parse_args()
    if args.merge:
        df_all = pd.concat(
            [pd.read_csv(Path(d) / "copl_results_raw.csv") for d in args.merge],
            ignore_index=True,
        ).sort_values(["seed", "learner"])
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(out / "copl_results_raw.csv", index=False)
        summarize_copl_results(df_all, out, df_all["budget"].iloc[0])
        meta = Path(args.merge[0]) / "copl_meta.json"
        if meta.exists():
            shutil.copy(meta, out / "copl_meta.json")
    else:
        run_copl_experiment(args.seed_start, args.seed_end, args.output_dir)
