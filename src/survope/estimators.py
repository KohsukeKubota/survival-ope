"""Estimators of the restricted mean survival time (RMST) of a target policy.

All estimators share the interface of :class:`BaseRMSTEstimator`. They estimate the
survival probability ``V(pi_e, t)`` on a grid of time points and integrate it over
``[0, tau]`` with the trapezoidal rule, which gives the RMST ``V^tau(pi_e)`` (Eq. (3)
of the paper).

* :class:`DMEstimator`, :class:`IPSEstimator` and :class:`DREstimator` are the standard
  OPE estimators applied to the observed times. They treat censoring times as event
  times and are biased under censoring (Proposition 2.3).
* :class:`IPCWIPSEstimator` and :class:`IPCWDREstimator` are the proposed censoring-aware
  estimators (Eqs. (4), (5), and (B.1), (B.2) for the RMST versions).
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .nuisance import NuisanceModelWrapper


class BaseRMSTEstimator(ABC):
    """Base class of the RMST estimators.

    Args:
        nuisance_model: fitted :class:`~survope.NuisanceModelWrapper` that provides the
            propensity score, the censoring model and the outcome model.
        tau: horizon of the RMST.
        n_time_grids: number of equally spaced time points in ``[0, tau]`` used for the
            numerical integration of the survival curve.
    """

    def __init__(
        self, nuisance_model: NuisanceModelWrapper, tau: float, n_time_grids: 100
    ):
        self.nuisance_model = nuisance_model
        self.tau = tau
        self.time_grids = np.linspace(0, tau, n_time_grids)
        self.dt = tau / (n_time_grids - 1)

    @abstractmethod
    def _estimate_survival_at_t(
        self, t: float, df: pd.DataFrame, eval_policy_probs: np.ndarray
    ) -> float:
        pass

    def estimate(self, df: pd.DataFrame, eval_policy_probs: np.ndarray) -> float:
        """Estimate the RMST of the target policy from logged data.

        Args:
            df: logged data with the context columns used to fit the nuisance models and
                the columns ``action`` (integer action index), ``T`` (observed time, i.e.
                the minimum of the event and censoring times) and ``event`` (1 if the event
                was observed, 0 if censored).
            eval_policy_probs: array of shape ``(n, n_actions)`` with the action
                probabilities ``pi_e(a | x_i)`` of the target policy for each row of ``df``.

        Returns:
            The estimated RMST ``V^tau(pi_e)``.
        """
        vals = []
        for t in self.time_grids:
            v_t = self._estimate_survival_at_t(t, df, eval_policy_probs)
            vals.append(v_t)

        vals = np.array(vals)

        rmst = np.trapezoid(vals, dx=self.dt)

        return rmst


class IPSEstimator(BaseRMSTEstimator):
    """Naive inverse propensity scoring on the observed times (biased under censoring)."""

    def _estimate_survival_at_t(
        self, t: float, df: pd.DataFrame, eval_policy_probs: np.ndarray
    ) -> float:
        if not self.nuisance_model.context_cols:
            raise ValueError("Context columns unknown. Call fit_all() first.")
        X = df[self.nuisance_model.context_cols]
        actions = df["action"].values

        pi_0_matrix = self.nuisance_model.predict_ps(X)
        pi_0 = pi_0_matrix[np.arange(len(df)), actions]
        pi_0 = np.clip(pi_0, 1e-4, 1.0)
        pi_e_chosen = eval_policy_probs[np.arange(len(df)), actions]
        w = pi_e_chosen / pi_0

        T = df["T"].values
        indicator = (T > t).astype(float)
        return np.mean(w * indicator)


class DREstimator(BaseRMSTEstimator):
    """Naive doubly robust estimator on the observed times (biased under censoring)."""

    def _estimate_survival_at_t(
        self, t: float, df: pd.DataFrame, eval_policy_probs: np.ndarray
    ) -> float:
        if not self.nuisance_model.context_cols:
            raise ValueError("Context columns unknown. Call fit_all() first.")
        X = df[self.nuisance_model.context_cols]
        actions = df["action"].values

        pi_0_matrix = self.nuisance_model.predict_ps(X)
        pi_0 = pi_0_matrix[np.arange(len(df)), actions]
        pi_0 = np.clip(pi_0, 1e-4, 1.0)
        pi_e_chosen = eval_policy_probs[np.arange(len(df)), actions]
        w = pi_e_chosen / pi_0

        T = df["T"].values
        indicator = (T > t).astype(float)

        S_hat_all = self.nuisance_model.predict_survival_prob(X, t)
        S_hat_observed = S_hat_all[np.arange(len(df)), actions]
        S_hat_expectation = np.sum(eval_policy_probs * S_hat_all, axis=1)

        return np.mean(w * (indicator - S_hat_observed) + S_hat_expectation)


class DMEstimator(BaseRMSTEstimator):
    """Direct method: plugs the outcome (survival) model into the target policy."""

    def _estimate_survival_at_t(
        self, t: float, df: pd.DataFrame, eval_policy_probs: np.ndarray
    ) -> float:
        if not self.nuisance_model.context_cols:
            raise ValueError("Context columns unknown. Call fit_all() first.")

        X = df[self.nuisance_model.context_cols]

        S_hat_all = self.nuisance_model.predict_survival_prob(X, t)

        S_hat_expectation = np.sum(eval_policy_probs * S_hat_all, axis=1)

        return np.mean(S_hat_expectation)


class IPCWIPSEstimator(BaseRMSTEstimator):
    """IPCW-IPS: inverse propensity scoring with inverse probability of censoring weights.

    Each survival indicator ``1{T_i > t}`` is weighted by ``w(x_i, a_i) / G(t | x_i, a_i)``,
    where ``G`` is the probability of remaining uncensored (Eq. (4) of the paper). Unbiased
    when the propensity score is correct (see Theorem 3.1 for the exact conditions).
    """

    def _estimate_survival_at_t(
        self, t: float, df: pd.DataFrame, eval_policy_probs: np.ndarray
    ) -> float:
        if not self.nuisance_model.context_cols:
            raise ValueError("Context columns unknown. Call fit_all() first.")
        X = df[self.nuisance_model.context_cols]
        actions = df["action"].values

        pi_0_matrix = self.nuisance_model.predict_ps(X)
        pi_0 = pi_0_matrix[np.arange(len(df)), actions]
        pi_0 = np.clip(pi_0, 1e-4, 1.0)
        pi_e_chosen = eval_policy_probs[np.arange(len(df)), actions]
        w = pi_e_chosen / pi_0

        t_vec = np.full(len(df), t)
        G_hat_t = self.nuisance_model.predict_censoring_prob(X, actions, t_vec)

        T = df["T"].values
        indicator = (T > t).astype(float)
        return np.mean(w * indicator / G_hat_t)


class IPCWDREstimator(BaseRMSTEstimator):
    """IPCW-DR: doubly robust estimator with inverse probability of censoring weights.

    Adds the outcome model ``S(x, a, t)`` as a control variate to IPCW-IPS (Eq. (5) of the
    paper). Unbiased if either the propensity score or the outcome model is correct, and its
    variance is no larger than that of IPCW-IPS when the nuisance models are correct (see
    Theorems 3.1 and 3.2 for the exact conditions).
    """

    def _estimate_survival_at_t(
        self, t: float, df: pd.DataFrame, eval_policy_probs: np.ndarray
    ) -> float:
        if not self.nuisance_model.context_cols:
            raise ValueError("Context columns unknown. Call fit_all() first.")
        X = df[self.nuisance_model.context_cols]
        actions = df["action"].values

        pi_0_matrix = self.nuisance_model.predict_ps(X)
        pi_0 = pi_0_matrix[np.arange(len(df)), actions]
        pi_0 = np.clip(pi_0, 1e-4, 1.0)
        pi_e_chosen = eval_policy_probs[np.arange(len(df)), actions]
        w = pi_e_chosen / pi_0

        t_vec = np.full(len(df), t)
        G_hat_t = self.nuisance_model.predict_censoring_prob(X, actions, t_vec)

        T = df["T"].values
        indicator = (T > t).astype(float)
        Y_ipcw = indicator / G_hat_t

        S_hat_all = self.nuisance_model.predict_survival_prob(X, t)
        S_hat_observed = S_hat_all[np.arange(len(df)), actions]
        S_hat_expectation = np.sum(eval_policy_probs * S_hat_all, axis=1)

        return np.mean(w * (Y_ipcw - S_hat_observed) + S_hat_expectation)
