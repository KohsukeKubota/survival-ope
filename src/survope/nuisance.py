"""Nuisance models used by the estimators and learners.

:class:`NuisanceModelWrapper` fits, from logged data,

* the propensity score ``pi_0(a | x)`` (multinomial logistic regression),
* the censoring survival function ``G(t | x, a)`` (a Cox proportional hazards model per action),
* the outcome survival function ``S(x, a, t)`` (a Cox proportional hazards model per action),
* optionally the expected cost of each action (random forests, for constrained learning).
"""

import hashlib
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import interpolate_at_times
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class NuisanceModelWrapper:
    """Propensity score, censoring, outcome and cost models fitted on logged data.

    Call :meth:`fit_all` before passing the wrapper to an estimator or a learner.
    """

    def __init__(self):
        self.ps_model = LogisticRegression(
            solver="lbfgs",
            fit_intercept=False,
            penalty=None,
            max_iter=1000,
            random_state=42,
        )
        self.censoring_models: Dict[int, CoxPHFitter] = {}
        self.outcome_models: Dict[int, CoxPHFitter] = {}
        self.cost_models: Dict[int, RandomForestRegressor] = {}

        self.context_cols = []
        self.action_col = ""
        self.time_col = ""
        self.event_col = ""

        self.classes_: Optional[np.ndarray] = None
        self._ph_cache: Dict[tuple, np.ndarray] = {}

    def _partial_hazard(self, kind: str, a, model, context: pd.DataFrame) -> np.ndarray:
        # exp(x'beta) of a fitted Cox model, cached per (model, context).
        # S(t | x) = exp(-H0(t) * exp(x'beta)) exactly as in lifelines'
        # predict_survival_function, but without rebuilding a DataFrame for every t.
        values = np.ascontiguousarray(context.to_numpy(dtype=float))
        key = (kind, a, values.shape, hashlib.sha1(values.tobytes()).hexdigest())
        if key not in self._ph_cache:
            self._ph_cache[key] = model.predict_partial_hazard(context).values
        return self._ph_cache[key]

    def fit_ps(
        self, train_data: pd.DataFrame, context_cols: List[str], action_col: str
    ):
        X = train_data[context_cols]
        y_action = train_data[action_col]
        self.ps_model.fit(X, y_action)

        self.classes_ = self.ps_model.classes_

    def fit_censoring(
        self,
        train_data: pd.DataFrame,
        context_cols: List[str],
        action_col: str,
        time_col: str,
        event_col: str,
    ):
        unique_actions = np.sort(train_data[action_col].unique())

        self.classes_ = unique_actions

        for a in unique_actions:
            subset = train_data[train_data[action_col] == a].copy()
            if len(subset) < 5:
                continue

            df_subset = subset[context_cols].copy()
            df_subset[time_col] = subset[time_col]

            df_subset["censoring_event"] = 1 - subset[event_col]

            cph = CoxPHFitter(penalizer=1e-4)
            try:
                cph.fit(df_subset, duration_col=time_col, event_col="censoring_event")
                self.censoring_models[a] = cph
            except Exception as e:
                logger.warning(
                    f"Warning: Failed to fit censoring model for action {a}: {e}"
                )

    def fit_outcome(
        self,
        train_data: pd.DataFrame,
        context_cols: List[str],
        action_col: str,
        time_col: str,
        event_col: str,
    ):
        unique_actions = np.sort(train_data[action_col].unique())

        self.classes_ = unique_actions

        for a in unique_actions:
            subset = train_data[train_data[action_col] == a].copy()
            if len(subset) < 5:
                continue

            df_subset = subset[context_cols].copy()
            df_subset[time_col] = subset[time_col]
            df_subset["outcome_event"] = subset[event_col]

            model = CoxPHFitter(penalizer=1e-4)
            try:
                model.fit(df_subset, duration_col=time_col, event_col="outcome_event")
                self.outcome_models[a] = model
            except Exception as e:
                logger.warning(
                    f"Warning: Failed to fit outcome model for action {a}: {e}"
                )

    def fit_cost(
        self,
        train_data: pd.DataFrame,
        context_cols: List[str],
        action_col: str,
        cost_col: str,
    ):
        unique_actions = np.sort(train_data[action_col].unique())
        self.classes_ = unique_actions

        if hasattr(self.ps_model, "classes_"):
            all_ps_matrix = self.ps_model.predict_proba(train_data[context_cols])
        else:
            all_ps_matrix = None

        for a_idx, a in enumerate(unique_actions):
            if hasattr(self.ps_model, "classes_"):
                target_idx = np.where(self.ps_model.classes_ == a)[0]
                if len(target_idx) == 0:
                    continue
                col_idx = target_idx[0]
            else:
                col_idx = a_idx

            subset_mask = train_data[action_col] == a
            subset = train_data[subset_mask]
            if len(subset) < 5:
                continue

            X_subset = subset[context_cols]
            y_subset = subset[cost_col]

            if all_ps_matrix is not None:
                ps_subset = all_ps_matrix[subset_mask, col_idx]
                ps_subset = np.clip(ps_subset, 0.01, 1.0)
                inv_ps = 1.0 / ps_subset
            else:
                inv_ps = np.ones(len(y_subset))

            base_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=7,
                min_samples_leaf=10,
                oob_score=True,
                random_state=42,
            )
            base_model.fit(X_subset, y_subset)

            if base_model.oob_prediction_ is not None:
                base_preds = base_model.oob_prediction_
            else:
                base_preds = base_model.predict(X_subset)

            residuals = y_subset - base_preds
            y_dr = base_preds + inv_ps * residuals

            y_dr = np.clip(y_dr, np.percentile(y_dr, 1), np.percentile(y_dr, 99))

            final_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=7,
                min_samples_leaf=10,
                random_state=42,
            )
            try:
                final_model.fit(X_subset, y_dr)
                self.cost_models[a] = final_model
            except Exception as e:
                logger.warning(f"Failed to fit cost model for action {a}: {e}")

    def fit_all(
        self,
        train_data: pd.DataFrame,
        context_cols: List[str],
        action_col: str,
        time_col: str,
        event_col: str,
        cost_col: Optional[str] = None,
    ):
        """Fit all nuisance models.

        Args:
            train_data: logged data.
            context_cols: names of the context (covariate) columns.
            action_col: name of the integer action column.
            time_col: name of the observed time column ``T = min(L, C)``.
            event_col: name of the event indicator column (1 = event observed, 0 = censored).
            cost_col: optional name of a cost column; if given, cost models are fitted too.
        """
        self.context_cols = context_cols
        self.action_col = action_col
        self.time_col = time_col
        self.event_col = event_col
        self.cost_col = cost_col

        self.fit_ps(train_data, context_cols, action_col)
        self.fit_censoring(train_data, context_cols, action_col, time_col, event_col)
        self.fit_outcome(train_data, context_cols, action_col, time_col, event_col)

        if cost_col is not None and cost_col in train_data.columns:
            self.fit_cost(train_data, context_cols, action_col, cost_col)

    def predict_ps(self, context: pd.DataFrame) -> np.ndarray:
        """Propensity scores ``pi_0(a | x)``, shape ``(n, n_actions)``."""
        return self.ps_model.predict_proba(context)

    def predict_censoring_prob(
        self, context: pd.DataFrame, actions: np.ndarray, times: np.ndarray
    ) -> np.ndarray:
        """Probability of remaining uncensored ``G(t_i | x_i, a_i)``, shape ``(n,)``.

        Values are clipped to ``[1e-4, 1]`` to keep the inverse weights finite.
        """
        n_samples = len(context)
        probs = np.zeros(n_samples)
        unique_actions = np.unique(actions)

        for a in unique_actions:
            if a not in self.censoring_models:
                continue

            mask = actions == a
            if not np.any(mask):
                continue

            times_subset = times[mask]
            model = self.censoring_models[a]
            if model is None:
                logger.warning(
                    f"Predicting Censorig: No model found for action {a}. Fallback to 1.0."
                )
                continue

            try:
                v = self._partial_hazard("censoring", a, model, context)[mask]
                time_index = model.timeline
                idx = np.searchsorted(time_index, times_subset, side="right") - 1
                idx = np.clip(idx, 0, len(time_index) - 1)
                c_0 = interpolate_at_times(
                    model.baseline_cumulative_hazard_, time_index[idx]
                )
                probs[mask] = np.exp(-(c_0 * v))
            except Exception as e:
                logger.warning(
                    f"Predict Censoring Error for action {a}: {e}. Fallback to 1.0."
                )
                probs[mask] = 1.0

        return np.clip(probs, 1e-4, 1.0)

    def predict_survival_prob(self, context: pd.DataFrame, times: float) -> np.ndarray:
        """Outcome survival probabilities ``S(x, a, t)`` at time ``t``, shape ``(n, n_actions)``."""
        if self.classes_ is None:
            raise RuntimeError("Models must be fitted before prediction.")

        n_samples = len(context)
        n_actions = len(self.classes_)
        probs = np.zeros((n_samples, n_actions))

        for a_idx, a in enumerate(self.classes_):
            if a not in self.outcome_models:
                continue

            model = self.outcome_models[a]
            try:
                v = self._partial_hazard("outcome", a, model, context)
                c_0 = interpolate_at_times(
                    model.baseline_cumulative_hazard_, np.atleast_1d(float(times))
                )
                probs[:, a_idx] = np.exp(-(c_0 * v))
            except Exception:
                pass

        return probs

    def predict_cost(self, context: pd.DataFrame) -> np.ndarray:
        """Expected cost of each action, shape ``(n, n_actions)`` (zeros if not fitted)."""
        if self.classes_ is None:
            raise RuntimeError("Models must be fitted before prediction.")

        n_samples = len(context)
        n_actions = len(self.classes_)
        costs = np.zeros((n_samples, n_actions))

        for a_idx, a in enumerate(self.classes_):
            if a not in self.cost_models:
                continue

            model = self.cost_models[a]
            try:
                costs[:, a_idx] = model.predict(context)
            except Exception:
                pass

        return costs


class MisspecifiedModelWrapper(NuisanceModelWrapper):
    """Nuisance models with a deliberately wrong propensity score and/or outcome model.

    Used to check double robustness: a misspecified propensity score is uniform over the
    actions, and a misspecified outcome model always predicts a survival probability of 0.5.
    """

    def __init__(self, misspecify_ps: bool = False, misspecify_outcome: bool = False):
        super().__init__()
        self.misspecify_ps = misspecify_ps
        self.misspecify_outcome = misspecify_outcome

    def predict_ps(self, context: pd.DataFrame) -> np.ndarray:
        if self.misspecify_ps:
            if self.classes_ is None:
                raise RuntimeError("Models must be fitted before prediction.")

            n_samples = len(context)
            n_actions = len(self.classes_)

            return np.ones((n_samples, n_actions)) / n_actions
        else:
            return super().predict_ps(context)

    def predict_survival_prob(self, context: pd.DataFrame, times: float) -> np.ndarray:
        if self.misspecify_outcome:
            if self.classes_ is None:
                raise RuntimeError("Models must be fitted before prediction.")

            n_samples = len(context)
            n_actions = len(self.classes_)

            return np.full((n_samples, n_actions), 0.5)

        else:
            return super().predict_survival_prob(context, times)
