"""Synthetic data-generating process of the simulation studies (Section 4, Appendix C.1)."""

import numpy as np
from scipy.optimize import bisect
from scipy.special import expit, softmax
from scipy.stats import lognorm


class SurvivalDataGenerator:
    """Contexts, actions and right-censored log-normal survival times with known ground truth.

    Args:
        n_actions: number of actions.
        context_dim: dimension of the standard normal contexts.
        tau: horizon of the RMST.
        rho: target censoring rate; the censoring intensity is calibrated to it.
        beta: inverse temperature of the logging policy softmax(beta * x^T theta_pi)
            (Appendix C.1; varied in Appendix C.4).
        kappa, sigma_c: slope and noise scale of the synthetic action cost (used for budgets).
        censoring_correlation: dependence between the censoring and event times through
            the context (covariate-dependent censoring).
        random_state: seed; it fixes both the model parameters and the sampled data.
        mu_standardization: ``"population"`` standardizes the log-location of the event
            time with fixed population moments, ``"batch"`` with the moments of each sample.
        n_reference: number of reference draws for the population moments.
    """

    def __init__(
        self,
        n_actions: int = 10,
        context_dim: int = 10,
        tau: float = 2.0,
        rho: float = 0.3,
        beta: float = 1.0,
        kappa: float = 1.0,
        sigma_c: float = 1.0,
        censoring_correlation: float = 0.0,
        random_state: int = 42,
        mu_standardization: str = "population",
        n_reference: int = 200000,
    ):
        self.n_actions = n_actions
        self.context_dim = context_dim
        self.tau = tau
        self.rho = rho
        self.beta = beta
        self.kappa = kappa
        self.sigma_c = sigma_c
        self.censoring_correlation = censoring_correlation
        self.rng = np.random.RandomState(random_state)

        self.feature_dim = context_dim + n_actions + (context_dim * n_actions)

        scale_factor = 1.0 / np.sqrt(self.feature_dim)
        self.theta_L = self.rng.uniform(-1, 1, size=self.feature_dim) * scale_factor
        self.theta_C_independent = (
            self.rng.uniform(-1, 1, size=self.feature_dim) * scale_factor
        )

        self.theta_pi = self.rng.uniform(-1, 1, size=(context_dim, n_actions))

        self.theta_quadratic = self.rng.uniform(-0.5, 0.5, size=context_dim)

        # How the raw log-location of L is standardized.
        #   "population" (default): fixed mean/std of the context distribution,
        #                 estimated once from n_reference draws with a separate RNG,
        #                 so train / test / calibration batches share the same
        #                 data-generating process.
        #   "batch":      mean/std of the batch passed in (behaviour of the code
        #                 used for the submitted version; batches differ slightly).
        if mu_standardization not in ("batch", "population"):
            raise ValueError(f"Unknown mu_standardization: {mu_standardization}")
        self.mu_standardization = mu_standardization
        self.mu_raw_mean = None
        self.mu_raw_std = None
        if mu_standardization == "population":
            ref_rng = np.random.RandomState(random_state + 1_000_003)
            X_ref = ref_rng.normal(0, 1, size=(n_reference, self.context_dim))
            raw = self._raw_mu_L(X_ref)
            self.mu_raw_mean = raw.mean()
            self.mu_raw_std = raw.std()

        self.delta_C = 0.0
        self._calibrate_delta_c()

    def _compute_features(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        phi_x = np.tile(X[:, np.newaxis, :], (1, self.n_actions, 1))
        eye = np.eye(self.n_actions)
        phi_a = np.tile(eye[np.newaxis, :, :], (n_samples, 1, 1))

        phi_inter = np.zeros(
            (n_samples, self.n_actions, self.context_dim * self.n_actions)
        )
        for a in range(self.n_actions):
            start_idx = a * self.context_dim
            end_idx = (a + 1) * self.context_dim
            phi_inter[:, a, start_idx:end_idx] = X

        phi = np.concatenate([phi_x, phi_a, phi_inter], axis=2)
        return phi

    _CHUNK = 20000

    def _raw_terms_chunk(self, X: np.ndarray):
        phi = self._compute_features(X)
        n_samples = X.shape[0]

        linear_term_L = np.dot(phi, self.theta_L) * 0.1

        nonlinear_bias = np.zeros((n_samples, self.n_actions))

        for a in range(self.n_actions):
            idx1 = a % self.context_dim
            idx2 = (a + 1) % self.context_dim
            idx3 = (a + 2) % self.context_dim

            term = (X[:, idx1] * X[:, idx2]) + (X[:, idx3] ** 2)

            if a % 2 == 1:
                term = -term

            nonlinear_bias[:, a] = term

        nonlinear_bias = nonlinear_bias * 5.0

        mu_raw = linear_term_L + nonlinear_bias
        linear_term_C_indep = np.dot(phi, self.theta_C_independent)
        return mu_raw, linear_term_C_indep

    def _raw_terms(self, X: np.ndarray):
        # processed in row chunks to bound memory (phi is n x A x d_phi)
        parts = [
            self._raw_terms_chunk(X[i : i + self._CHUNK])
            for i in range(0, X.shape[0], self._CHUNK)
        ]
        mu_raw = np.concatenate([p[0] for p in parts], axis=0)
        lin_c = np.concatenate([p[1] for p in parts], axis=0)
        return mu_raw, lin_c

    def _raw_mu_L(self, X: np.ndarray) -> np.ndarray:
        return self._raw_terms(X)[0]

    def _compute_lambda_L_and_C_base(self, X: np.ndarray):
        mu_L, linear_term_C_indep = self._raw_terms(X)

        if self.mu_standardization == "population":
            mu_L = (mu_L - self.mu_raw_mean) / (self.mu_raw_std + 1e-6)
        else:
            mu_L = (mu_L - mu_L.mean()) / (mu_L.std() + 1e-6)
        mu_L = mu_L * 1.0 + 0.5

        log_scale_C_base = linear_term_C_indep + (self.censoring_correlation * mu_L)

        return mu_L, np.exp(log_scale_C_base)

    def _calibrate_delta_c(self, n_calibration: int = 20000):
        X_cal = self.rng.normal(0, 1, size=(n_calibration, self.context_dim))
        mu_L, scale_C_base = self._compute_lambda_L_and_C_base(X_cal)

        logits = np.dot(X_cal, self.theta_pi)
        pi_0 = softmax(self.beta * logits, axis=1)
        actions = np.array(
            [self.rng.choice(self.n_actions, p=pi_0[i]) for i in range(n_calibration)]
        )

        chosen_mu_L = mu_L[np.arange(n_calibration), actions]
        chosen_scale_C_base = scale_C_base[np.arange(n_calibration), actions]

        sigma_L = 1.0
        L = self.rng.lognormal(mean=chosen_mu_L, sigma=sigma_L)

        def objective(delta):
            scale_C = chosen_scale_C_base * np.exp(delta)
            C = self.rng.exponential(scale=scale_C)

            censoring_rate = np.mean(C < L)

            return censoring_rate - self.rho

        try:
            self.delta_C = bisect(objective, -10.0, 10.0, xtol=1e-3)
        except ValueError:
            print("Warning: Calibration failed to converge. Using heuristic.")
            mean_L = np.mean(L)
            mean_C_base = np.mean(chosen_scale_C_base)
            term1 = np.log((1.0 - self.rho) / self.rho)
            term2 = np.log(mean_L)
            term3 = np.log(mean_C_base)
            self.delta_C = term1 + term2 - term3

    def get_true_rmst(self, lambda_L: np.ndarray) -> np.ndarray:
        if lambda_L.shape[0] > self._CHUNK:
            return np.concatenate(
                [
                    self.get_true_rmst(lambda_L[i : i + self._CHUNK])
                    for i in range(0, lambda_L.shape[0], self._CHUNK)
                ],
                axis=0,
            )
        sigma_L = 1.0
        n_samples, n_actions = lambda_L.shape

        n_grids = 50

        t_grid = np.linspace(0, self.tau, n_grids)
        dt = self.tau / (50 - 1)

        mu = lambda_L[:, :, np.newaxis]

        t_grid_reshaped = t_grid[np.newaxis, np.newaxis, :]

        cdf_vals = lognorm.cdf(t_grid_reshaped, s=sigma_L, scale=np.exp(mu))

        s_vals = 1.0 - cdf_vals

        rmst = np.trapezoid(s_vals, dx=dt, axis=2)

        return rmst

    def _generate_cost(self, lambda_L: np.ndarray) -> np.ndarray:
        mu_L = lambda_L
        noise = self.rng.normal(0, self.sigma_c, size=mu_L.shape)
        return expit(self.kappa * mu_L + noise)

    def generate_log_data(self, n_samples: int) -> dict:
        """Sample logged data.

        Returns a dict with ``context`` (n, d), ``action`` (n,), ``T`` (observed time),
        ``event`` (1 = event observed), ``propensity_score``, ``cost``, and the latent
        ``true_L`` (event time) and ``true_C`` (censoring time).
        """
        X = self.rng.normal(0, 1, size=(n_samples, self.context_dim))

        mu_L, scale_C_base = self._compute_lambda_L_and_C_base(X)
        scale_C = scale_C_base * np.exp(self.delta_C)

        logits = np.dot(X, self.theta_pi)
        pi_0 = softmax(self.beta * logits, axis=1)

        actions = np.array(
            [self.rng.choice(self.n_actions, p=pi_0[i]) for i in range(n_samples)]
        )

        chosen_mu_L = mu_L[np.arange(n_samples), actions]
        chosen_scale_C = scale_C[np.arange(n_samples), actions]

        sigma_L = 1.0
        L = self.rng.lognormal(mean=chosen_mu_L, sigma=sigma_L)

        C = self.rng.exponential(scale=chosen_scale_C)

        T = np.minimum(L, C)
        r = (L <= C).astype(int)
        ps = pi_0[np.arange(n_samples), actions]

        cost_all = self._generate_cost(mu_L)
        chosen_cost = cost_all[np.arange(n_samples), actions]

        return {
            "context": X,
            "action": actions,
            "T": T,
            "event": r,
            "propensity_score": ps,
            "cost": chosen_cost,
            "true_L": L,
            "true_C": C,
        }

    def generate_test_data(self, n_test: int = 100000) -> dict:
        """Sample test contexts with the true RMST and cost of every action, shape (n_test, n_actions)."""
        X_test = self.rng.normal(0, 1, size=(n_test, self.context_dim))
        mu_L, _ = self._compute_lambda_L_and_C_base(X_test)
        true_rmst = self.get_true_rmst(mu_L)
        true_cost = self._generate_cost(mu_L)
        return {"context": X_test, "true_rmst": true_rmst, "true_cost": true_cost}

    def calc_ground_truth_policy_value(
        self, test_data: dict, epsilon: float = 0.0
    ) -> float:
        """True RMST of the epsilon-greedy policy around the best action on ``test_data``."""
        true_rmst = test_data["true_rmst"]
        n_test, n_actions = true_rmst.shape

        best_actions = np.argmax(true_rmst, axis=1)
        pi_e = np.ones((n_test, n_actions)) * (epsilon / n_actions)
        pi_e[np.arange(n_test), best_actions] += 1.0 - epsilon

        v_pi_e = np.mean(np.sum(pi_e * true_rmst, axis=1))
        return v_pi_e
