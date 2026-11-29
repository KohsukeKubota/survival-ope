import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from tqdm import tqdm

from estimators import (
    NuisanceModelWrapper,
    IPSEstimator,
    DREstimator,
    DMEstimator,
    IPCWIPSEstimator,
    IPCWDREstimator,
)

DATA_DIR = Path("data/starbucks")
RANDOM_STATE = 42
N_SEEDS = 100
SAMPLE_SIZE = 5000


class StarbucksDataProcessor:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.portfolio = None
        self.profile = None
        self.transcript = None
        self.offer_mapper = {}
        self.user_mapper = {}
        self.user_feature_cols = []
        self.portfolio_feature_cols = []

    def load_data(self):
        print("Loading JSON files...")
        self.portfolio = pd.read_json(
            self.data_dir / "portfolio.json", orient="records", lines=True
        )
        self.profile = pd.read_json(
            self.data_dir / "profile.json", orient="records", lines=True
        )
        self.transcript = pd.read_json(
            self.data_dir / "transcript.json", orient="records", lines=True
        )

    def process_portfolio(self):
        print("Processing Portfolio...")
        mlb = MultiLabelBinarizer()
        channels = mlb.fit_transform(self.portfolio["channels"])
        df_channels = pd.DataFrame(
            channels, columns=[f"channel_{c}" for c in mlb.classes_]
        )
        self.portfolio = pd.concat([self.portfolio, df_channels], axis=1)

        self.portfolio["duration_hours"] = self.portfolio["duration"] * 24

        unique_offers = self.portfolio["id"].unique()
        self.offer_mapper = {k: i for i, k in enumerate(unique_offers)}
        self.portfolio["action"] = self.portfolio["id"].map(self.offer_mapper)

        self.portfolio_feature_cols = ["difficulty", "reward", "duration_hours"] + list(
            df_channels.columns
        )

        self.portfolio.drop(columns=["channels", "id"], inplace=True)

    def process_profile(self):
        print("Processing Profile...")
        self.profile = self.profile[self.profile["age"] != 118].copy()

        self.profile["became_member_on"] = pd.to_datetime(
            self.profile["became_member_on"], format="%Y%m%d"
        )
        max_date = self.profile["became_member_on"].max()
        self.profile["tenure_days"] = (
            max_date - self.profile["became_member_on"]
        ).dt.days

        unique_users = self.profile["id"].unique()
        self.user_mapper = {k: i for i, k in enumerate(unique_users)}
        self.profile["user_id"] = self.profile["id"].map(self.user_mapper)

        self.profile["gender_M"] = (self.profile["gender"] == "M").astype(int)

        self.user_feature_cols = ["age", "income", "tenure_days", "gender_M"]

        self.profile.dropna(subset=self.user_feature_cols, inplace=True)

        self.profile.drop(columns=["id", "gender", "became_member_on"], inplace=True)

    def process_transcript(self):
        print("Processing Transcript...")

        def parse_offer_id(val):
            if "offer_id" in val:
                return val["offer_id"]
            if "offer id" in val:
                return val["offer id"]
            return None

        def parse_amount(val):
            return val.get("amount", 0)

        self.transcript["offer_id_hash"] = self.transcript["value"].apply(
            parse_offer_id
        )
        self.transcript["amount"] = self.transcript["value"].apply(parse_amount)

        self.transcript["user_id"] = self.transcript["person"].map(self.user_mapper)
        self.transcript["action"] = self.transcript["offer_id_hash"].map(
            self.offer_mapper
        )

        self.transcript = self.transcript.dropna(subset=["user_id"]).copy()
        self.transcript["user_id"] = self.transcript["user_id"].astype(int)

        self.transcript.drop(columns=["person", "value"], inplace=True)

    def create_episodes(self, target_event="transaction"):
        print(f"Creating Episodes (Target: {target_event})...")
        df = self.transcript.sort_values(["user_id", "time"])
        episodes = []
        user_groups = df.groupby("user_id")
        offer_durations = self.portfolio.set_index("action")["duration_hours"].to_dict()

        for uid, group in tqdm(user_groups, desc="User Processing"):
            group = group.to_dict("records")
            for i, event in enumerate(group):
                if event["event"] == "offer received":
                    action = event["action"]
                    start_time = event["time"]
                    duration = offer_durations.get(action, 0)
                    end_time = start_time + duration

                    observed_time = duration
                    status = 0

                    for future_event in group[i + 1 :]:
                        if future_event["time"] > end_time:
                            break
                        if target_event == "transaction":
                            if future_event["event"] == "transaction":
                                observed_time = future_event["time"] - start_time
                                status = 1
                                break
                        elif target_event == "offer viewed":
                            if (
                                future_event["event"] == "offer viewed"
                                and future_event["action"] == action
                            ):
                                observed_time = future_event["time"] - start_time
                                status = 1
                                break

                    episodes.append(
                        {
                            "user_id": uid,
                            "action": int(action),
                            "T": observed_time,
                            "event": status,
                        }
                    )

        df_episodes = pd.DataFrame(episodes)
        df_episodes = pd.merge(df_episodes, self.profile, on="user_id", how="left")
        df_episodes = pd.merge(df_episodes, self.portfolio, on="action", how="left")

        df_episodes["cost"] = df_episodes.apply(
            lambda row: row["reward"] if row["event"] == 1 else 0, axis=1
        )

        drop_cols = ["user_id", "offer_type"]
        df_episodes.drop(columns=drop_cols, inplace=True, errors="ignore")
        df_episodes.fillna(0, inplace=True)

        return df_episodes

    def execute_pipeline(self):
        self.load_data()
        self.process_portfolio()
        self.process_profile()
        self.process_transcript()
        df_final = self.create_episodes(target_event="transaction")
        return df_final, self.user_feature_cols, self.portfolio_feature_cols


class StarbucksGroundTruth:
    def __init__(self, random_state=42):
        self.model = RandomSurvivalForest(
            n_estimators=100,
            min_samples_leaf=10,
            max_depth=7,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.unique_times = None
        self.feature_cols = None

    def fit(self, df_env, feature_cols):
        print("Fitting Ground Truth Model (RSF)...")
        self.feature_cols = feature_cols
        X = df_env[feature_cols].copy()

        y = Surv.from_arrays(
            event=df_env["event"].astype(bool).values, time=df_env["T"].values
        )

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.unique_times = self.model.unique_times_
        print(f"GT Model C-index: {self.model.score(X_scaled, y):.4f}")

    def _apply_nonlinear_boost(self, X_df, action_array, values):
        new_values = values.astype(np.float64).copy()

        is_target_action = action_array == 0
        cond_income = X_df["income"] > 80000
        cond_age = X_df["age"] < 50
        cond_gender = X_df["gender_M"] == 1

        target_mask = is_target_action & cond_income & cond_age & cond_gender

        if np.isscalar(new_values):
            if target_mask.any():
                new_values *= 0.2
        else:
            new_values[target_mask] *= 0.2

        return new_values

    def predict_true_rmst(
        self, df_eval, portfolio_master, user_feature_cols, n_actions=10, tau=100.0
    ):
        n_samples = len(df_eval)
        rmst_matrix = np.zeros((n_samples, n_actions))

        valid_times = self.unique_times[self.unique_times <= tau]
        if len(valid_times) == 0:
            valid_times = np.array([0.0, tau])
        elif valid_times[0] > 0:
            valid_times = np.insert(valid_times, 0, 0.0)

        portfolio_dict = portfolio_master.set_index("action").to_dict("index")

        for a in range(n_actions):
            X_counterfactual = df_eval[user_feature_cols].copy()
            X_counterfactual["action"] = a

            pf_feats = portfolio_dict[a]
            for col, val in pf_feats.items():
                X_counterfactual[col] = val

            X_model_input = X_counterfactual[self.feature_cols]
            X_scaled = self.scaler.transform(X_model_input)
            surv_funcs = self.model.predict_survival_function(X_scaled)

            rmst_list = []
            for fn in surv_funcs:
                probs = fn(valid_times)
                rmst = np.trapezoid(probs, valid_times)
                rmst_list.append(rmst)

            rmst_vals = np.array(rmst_list)

            rmst_vals = self._apply_nonlinear_boost(
                X_counterfactual, np.full(n_samples, a), rmst_vals
            )

            rmst_matrix[:, a] = rmst_vals

        return rmst_matrix


def inject_covariate_dependent_censoring(df, random_state=42):
    rng = np.random.RandomState(random_state)
    income_norm = (df["income"] - df["income"].mean()) / df["income"].std()
    age_norm = (df["age"] - df["age"].mean()) / df["age"].std()
    base_lambda = 1.0 / 120.0

    covariate_effect = np.exp(-0.8 * income_norm - 0.3 * age_norm)

    lambdas = base_lambda * covariate_effect

    C = rng.exponential(scale=1.0 / lambdas)

    T_original = df["T"].values
    Event_original = df["event"].values

    is_censored_by_random = C < T_original
    T_new = np.where(is_censored_by_random, C, T_original)
    Event_new = np.where(is_censored_by_random, 0, Event_original)

    df_new = df.copy()
    df_new["T"] = T_new
    df_new["event"] = Event_new

    return df_new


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

    df_metrics.to_csv(DATA_DIR / "ope_metrics_final.csv", index=False)


if __name__ == "__main__":
    main()
