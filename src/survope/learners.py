"""Off-policy learners that maximize the RMST, with and without a budget constraint.

* :class:`RegressionLearner`: picks the action with the largest RMST predicted by the
  outcome model (model-based baseline).
* :class:`OffPolicyGradientLearner`: trains a softmax policy by gradient ascent on an
  estimated RMST. ``estimator_type`` selects the gradient: ``"IPS"``, ``"DR"`` (naive
  baselines), ``"IPCW-IPS"`` or ``"IPCW-DR"`` (proposed, Eqs. (6)-(8) of the paper).
* :class:`ConstrainedRegressionLearner` and :class:`PrimalDualLearner`: the budget-
  constrained counterparts (Section 3.2). The primal-dual learner updates a Lagrange
  multiplier on the estimated expected cost.

Learners expect the logged data in the format described in
:meth:`survope.BaseRMSTEstimator.estimate` and a fitted :class:`~survope.NuisanceModelWrapper`.
"""

import copy
import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tqdm import tqdm

from .nuisance import NuisanceModelWrapper
from .policy import LinearSoftmaxPolicy, NeuralSoftmaxPolicy

logger = logging.getLogger(__name__)


class BaseLearner(ABC):
    """Common interface of the learners: ``fit`` on logged data, then ``predict_prob``."""

    def __init__(self, context_dim: int, n_actions: int):
        self.context_dim = context_dim
        self.n_actions = n_actions
        self.history = {}

    @abstractmethod
    def fit(
        self, df_train: pd.DataFrame, nuisance_wrapper: NuisanceModelWrapper, **kwargs
    ):
        pass

    @abstractmethod
    def predict_prob(self, x: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Action probabilities of the learned policy, shape ``(n, n_actions)``.

        Args:
            x: contexts, shape ``(n, context_dim)``.
            deterministic: if True, return the greedy (argmax) policy.
        """


class RegressionLearner(BaseLearner):
    """Greedy policy on the RMST predicted by the outcome model of the nuisance wrapper."""

    def __init__(self, context_dim: int, n_actions: int, tau: float):
        super().__init__(context_dim, n_actions)
        self.tau = tau
        self.nuisance_model = None
        self.time_grids = np.linspace(0, tau, num=100)
        self.dt = tau / 99

    def fit(
        self, df_train: pd.DataFrame, nuisance_wrapper: NuisanceModelWrapper, **kwargs
    ):
        self.nuisance_model = nuisance_wrapper
        self.history = {}

    def _predict_rmst(self, df_x: pd.DataFrame) -> np.ndarray:
        n_samples = len(df_x)
        rmst_preds = np.zeros((n_samples, self.n_actions))
        trapz_weights = np.ones(100)
        trapz_weights[0] = 0.5
        trapz_weights[-1] = 0.5
        for i, t in enumerate(self.time_grids):
            probs_t = self.nuisance_model.predict_survival_prob(df_x, times=t)
            rmst_preds += probs_t * trapz_weights[i]
        rmst_preds *= self.dt
        return rmst_preds

    def predict_prob(self, x: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if self.nuisance_model is None:
            raise RuntimeError("Learner must be fitted first.")

        n_samples = x.shape[0]

        df_x = pd.DataFrame(x, columns=self.nuisance_model.context_cols)

        rmst_preds = self._predict_rmst(df_x)

        best_actions = np.argmax(rmst_preds, axis=1)
        policy_probs = np.zeros((n_samples, self.n_actions))
        policy_probs[np.arange(n_samples), best_actions] = 1.0

        return policy_probs


class ConstrainedRegressionLearner(RegressionLearner):
    """Greedy policy on the predicted RMST among actions whose predicted cost is within budget.

    Args:
        budget: upper bound on the expected cost.
        safety_margin: actions are feasible if their predicted cost is at most
            ``budget - safety_margin``. If no action is feasible, the cheapest one is chosen.
    """

    def __init__(
        self,
        context_dim: int,
        n_actions: int,
        tau: float,
        budget: float,
        safety_margin: float = 0.05,
    ):
        super().__init__(context_dim, n_actions, tau)
        self.budget = budget
        self.safety_margin = safety_margin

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
                best_idx_in_feasible = np.argmax(feasible_rmst)
                best_action = feasible_indices[best_idx_in_feasible]
            else:
                best_action = np.argmin(cost_preds[i])

            policy_probs[i, best_action] = 1.0

        return policy_probs


class OffPolicyGradientLearner(BaseLearner):
    """Policy-gradient learner that maximizes an estimated RMST.

    Args:
        context_dim: dimension of the context.
        n_actions: number of actions.
        estimator_type: ``"IPS"``, ``"DR"``, ``"IPCW-IPS"`` or ``"IPCW-DR"``.
        tau: horizon of the RMST.
        lr, n_epochs, batch_size, weight_decay: Adam optimizer settings.
        random_state: seed of the policy initialization.
        penalty_lambda: fixed weight of a cost penalty (used only if ``df_train`` has a
            ``cost`` column and the value is non-zero).
        hidden_dims: hidden layer sizes of an MLP policy; a linear softmax policy if None.
    """

    def __init__(
        self,
        context_dim: int,
        n_actions: int,
        estimator_type: str,
        tau: float,
        lr: float = 0.01,
        n_epochs: int = 100,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
        random_state: int = 42,
        penalty_lambda: float = 0.0,
        hidden_dims: Optional[List[int]] = None,
    ):
        super().__init__(context_dim, n_actions)
        self.estimator_type = estimator_type
        self.tau = tau
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.penalty_lambda = penalty_lambda
        self.use_cost_constraint = False

        torch.manual_seed((random_state))
        if hidden_dims is not None and len(hidden_dims) > 0:
            self.policy = NeuralSoftmaxPolicy(context_dim, n_actions, hidden_dims)
        else:
            self.policy = LinearSoftmaxPolicy(context_dim, n_actions)
        self.optimizer = optim.Adam(
            self.policy.parameters(), lr=lr, weight_decay=weight_decay
        )

        self.n_grids = 100
        self.time_grids = np.linspace(0, tau, num=self.n_grids)
        self.dt = tau / (self.n_grids - 1)

        self._init_history()

    def _init_history(self):
        self.history = {
            "epoch": [],
            "loss": [],
            "rmst": [],
            "grad_norm": [],
            "avg_ipcw_weight": [],
            "max_ipcw_weight": [],
            "val_loss": [],
        }

    def _prepare_dataset(
        self, df_train: pd.DataFrame, nuisance_wrapper: NuisanceModelWrapper
    ) -> Tuple[
        torch.utils.data.DataLoader, Optional[torch.Tensor], Optional[torch.Tensor]
    ]:
        X = df_train[nuisance_wrapper.context_cols].values
        actions = df_train["action"].values
        T = df_train["T"].values

        if self.use_cost_constraint:
            if "cost" in df_train.columns:
                cost = df_train["cost"].values
            else:
                raise ValueError(
                    "Cost column not found in training data for cost-constrained learning."
                )
        else:
            cost = np.zeros(len(df_train))

        pi_0_matrix = nuisance_wrapper.predict_ps(
            df_train[nuisance_wrapper.context_cols]
        )
        pi_0 = pi_0_matrix[np.arange(len(df_train)), actions]
        pi_0 = np.clip(pi_0, 1e-4, 1.0)

        t_X = torch.FloatTensor(X)
        t_actions = torch.LongTensor(actions)
        t_pi_0 = torch.FloatTensor(pi_0)
        t_T = torch.FloatTensor(T)
        t_cost = torch.FloatTensor(cost)

        n_samples = len(df_train)
        n_grids = len(self.time_grids)

        G_hat_matrix = np.zeros((n_samples, n_grids))

        S_hat_tensor = None
        if "DR" in self.estimator_type or "DM" in self.estimator_type:
            S_hat_tensor = np.zeros((n_samples, self.n_actions, n_grids))

        X_df = df_train[nuisance_wrapper.context_cols]
        for i, t in enumerate(self.time_grids):
            if "IPCW" in self.estimator_type:
                t_vec = np.full(n_samples, t)
                g_vals = nuisance_wrapper.predict_censoring_prob(X_df, actions, t_vec)
                G_hat_matrix[:, i] = np.clip(g_vals, 1e-4, 1.0)

            if S_hat_tensor is not None:
                s_vals = nuisance_wrapper.predict_survival_prob(X_df, times=t)
                S_hat_tensor[:, :, i] = s_vals

        t_C_hat = None
        if self.use_cost_constraint:
            c_hat_matrix = nuisance_wrapper.predict_cost(X_df)
            t_C_hat = torch.FloatTensor(c_hat_matrix)

        t_G_hat = (
            torch.FloatTensor(G_hat_matrix) if "IPCW" in self.estimator_type else None
        )
        t_S_hat = torch.FloatTensor(S_hat_tensor) if S_hat_tensor is not None else None

        dataset = torch.utils.data.TensorDataset(
            t_X, t_actions, t_pi_0, t_T, t_cost, torch.arange(n_samples)
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        return loader, t_G_hat, t_S_hat, t_C_hat

    def _calculate_batch_loss(
        self, batch, t_G_hat, t_S_hat, t_C_hat=None, current_lambda=None
    ):
        if current_lambda is None:
            current_lambda = self.penalty_lambda

        b_X, b_a, b_pi_0, b_T, b_cost, b_idx = batch
        device = b_X.device
        batch_size = b_X.size(0)
        n_grids = len(self.time_grids)

        probs = self.policy(b_X)

        pi_theta_chosen = probs.gather(1, b_a.view(-1, 1)).squeeze()

        w = (pi_theta_chosen / b_pi_0).view(-1, 1)

        t_vals = torch.as_tensor(
            self.time_grids, dtype=torch.float32, device=device
        ).view(1, -1)

        indicator = (b_T.view(-1, 1) > t_vals).float()

        val_t_matrix = None

        avg_w = 0.0
        max_w = 0.0

        if self.estimator_type == "IPS":
            val_t_matrix = w * indicator

        elif self.estimator_type == "IPCW-IPS":
            g_hat = t_G_hat[b_idx]
            ipcw_weight = 1.0 / g_hat

            val_t_matrix = w * indicator * ipcw_weight

            avg_w = torch.mean(ipcw_weight).item()
            max_w = torch.max(ipcw_weight).item()

        elif self.estimator_type == "DR":
            s_all = t_S_hat[b_idx]
            b_a_expanded = b_a.view(-1, 1, 1).expand(-1, 1, n_grids)
            s_obs = s_all.gather(1, b_a_expanded).squeeze(1)

            probs_expanded = probs.view(batch_size, self.n_actions, 1)
            s_exp = torch.sum(probs_expanded * s_all, dim=1)

            dr_term = w * (indicator - s_obs) + s_exp
            val_t_matrix = dr_term

        elif self.estimator_type == "IPCW-DR":
            g_hat = t_G_hat[b_idx]
            ipcw_weight = 1.0 / g_hat

            y_ipcw = indicator * ipcw_weight

            s_all = t_S_hat[b_idx]
            b_a_expanded = b_a.view(-1, 1, 1).expand(-1, 1, n_grids)
            s_obs = s_all.gather(1, b_a_expanded).squeeze(1)

            probs_expanded = probs.view(batch_size, self.n_actions, 1)
            s_exp = torch.sum(probs_expanded * s_all, dim=1)

            dr_term = w * (y_ipcw - s_obs) + s_exp
            val_t_matrix = dr_term

            avg_w = torch.mean(ipcw_weight).item()
            max_w = torch.max(ipcw_weight).item()

        trapz_weights = torch.ones(n_grids, device=device)
        trapz_weights[0], trapz_weights[-1] = 0.5, 0.5
        estimated_rmst = torch.mean(
            torch.sum(val_t_matrix * trapz_weights, dim=1) * self.dt
        )

        if self.use_cost_constraint:
            c_hat_all = t_C_hat[b_idx]

            c_hat_obs = c_hat_all.gather(1, b_a.view(-1, 1)).squeeze()

            c_model_exp = torch.sum(probs * c_hat_all, dim=1)

            w = torch.clamp(w, max=5.0)

            dr_cost_values = w.squeeze() * (b_cost - c_hat_obs) + c_model_exp
            dr_cost_values = torch.clamp(dr_cost_values, min=0.0)

            estimated_cost = torch.mean(dr_cost_values)

            objective = estimated_rmst - current_lambda * estimated_cost
            loss = -objective
            return loss, estimated_rmst, estimated_cost, avg_w, max_w
        else:
            loss = -estimated_rmst
            return loss, estimated_rmst, torch.tensor(0.0), avg_w, max_w

    def fit(
        self,
        df_train: pd.DataFrame,
        nuisance_wrapper: NuisanceModelWrapper,
        val_split: float = 0.0,
        patience: int = 10,
        **kwargs,
    ):
        """Train the policy.

        Args:
            df_train: logged data (see :meth:`survope.BaseRMSTEstimator.estimate`).
            nuisance_wrapper: fitted nuisance models.
            val_split: fraction of ``df_train`` held out for early stopping (0 disables it).
            patience: number of epochs without improvement before early stopping.
        """
        if (self.penalty_lambda != 0.0) and ("cost" in df_train.columns):
            self.use_cost_constraint = True
        else:
            self.use_cost_constraint = False

        self.history = {
            "epoch": [],
            "loss": [],
            "rmst": [],
            "grad_norm": [],
            "avg_ipcw_weight": [],
            "max_ipcw_weight": [],
            "val_loss": [],
        }

        df_t = df_train
        df_v = None

        if val_split > 0.0:
            n_val = int(len(df_train) * val_split)
            n_train_data = len(df_train) - n_val

            df_shuffled = df_train.sample(frac=1.0, random_state=42).reset_index(
                drop=True
            )
            df_t = df_shuffled.iloc[:n_train_data]
            df_v = df_shuffled.iloc[n_train_data:]

        train_loader, t_G_hat_train, t_S_hat_train, t_C_hat_train = (
            self._prepare_dataset(df_t, nuisance_wrapper)
        )

        val_loader = None
        t_G_hat_val = None
        t_S_hat_val = None
        t_C_hat_val = None
        if df_v is not None:
            val_loader, t_G_hat_val, t_S_hat_val, t_C_hat_val = self._prepare_dataset(
                df_v, nuisance_wrapper
            )

        self.policy.train()

        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = None

        with tqdm(
            total=self.n_epochs, desc=f"Training PD-{self.estimator_type}", leave=False
        ) as pbar:
            for epoch in range(self.n_epochs):
                total_loss = 0.0
                total_rmst = 0.0
                total_ipcw_w = 0.0
                max_ipcw_w = 0.0
                n_batches = 0

                for batch in train_loader:
                    loss, rmst, _, avg_w, max_w = self._calculate_batch_loss(
                        batch, t_G_hat_train, t_S_hat_train, t_C_hat_train
                    )

                    self.optimizer.zero_grad()
                    loss.backward()

                    total_norm = 0.0
                    for p in self.policy.parameters():
                        if p.grad is not None:
                            total_norm += p.grad.data.norm(2).item() ** 2
                    total_norm = total_norm**0.5

                    self.optimizer.step()

                    total_loss += loss.item()
                    total_rmst += rmst.item()
                    total_ipcw_w += avg_w
                    max_ipcw_w = max(max_ipcw_w, max_w)
                    n_batches += 1

                avg_loss = total_loss / n_batches
                avg_rmst = total_rmst / n_batches

                avg_val_loss = np.nan
                if val_loader is not None:
                    self.policy.eval()
                    val_loss_sum = 0.0
                    val_batches = 0

                    with torch.no_grad():
                        for batch in val_loader:
                            loss, _, _, _, _ = self._calculate_batch_loss(
                                batch, t_G_hat_val, t_S_hat_val, t_C_hat_val
                            )
                            val_loss_sum += loss.item()
                            val_batches += 1
                        avg_val_loss = val_loss_sum / val_batches
                        self.policy.train()

                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        patience_counter = 0
                        best_model_state = copy.deepcopy(self.policy.state_dict())
                    else:
                        patience_counter += 1

                    pbar.set_postfix(
                        loss=f"{avg_loss:.3f}",
                        val_loss=f"{avg_val_loss:.3f}",
                        rmst=f"{avg_rmst:.3f}",
                    )

                    if patience_counter >= patience:
                        pbar.write(f"Early stopping at epoch {epoch}.")
                        if best_model_state is not None:
                            self.policy.load_state_dict(best_model_state)
                        pbar.update(1)
                        break
                else:
                    pbar.set_postfix(loss=f"{avg_loss:.3f}", rmst=f"{avg_rmst:.3f}")

                self.history["epoch"].append(epoch)
                self.history["loss"].append(total_loss / n_batches)
                self.history["rmst"].append(total_rmst / n_batches)
                self.history["grad_norm"].append(total_norm)
                self.history["avg_ipcw_weight"].append(total_ipcw_w / n_batches)
                self.history["max_ipcw_weight"].append(max_ipcw_w)
                self.history["val_loss"].append(avg_val_loss)

                pbar.update(1)

    def predict_prob(self, x: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if deterministic:
            logits = self.policy.get_logits(x)
            best_actions = np.argmax(logits, axis=1)

            n_samples = x.shape[0]
            greedy_probs = np.zeros((n_samples, self.n_actions))
            greedy_probs[np.arange(n_samples), best_actions] = 1.0
            return greedy_probs

        else:
            return self.policy.get_action_probs(x)


class PrimalDualLearner(OffPolicyGradientLearner):
    """Primal-dual learner that maximizes the estimated RMST subject to a budget constraint.

    The policy parameters are updated by gradient ascent on the Lagrangian, and the
    multiplier ``lambda`` by projected gradient ascent on the estimated constraint violation.

    Args:
        budget: upper bound on the expected cost. Requires a ``cost`` column in the data.
        lambda_lr: step size of the multiplier update.
        initial_lambda: initial value of the multiplier.
        safety_margin: the multiplier targets the stricter budget ``budget - safety_margin``.
        **kwargs: passed to :class:`OffPolicyGradientLearner`.
    """

    def __init__(
        self,
        context_dim: int,
        n_actions: int,
        estimator_type: str,
        tau: float,
        budget: float,
        lambda_lr: float = 0.005,
        initial_lambda: float = 0.0,
        safety_margin: float = 0.05,
        **kwargs,
    ):
        super().__init__(
            context_dim,
            n_actions,
            estimator_type,
            tau,
            penalty_lambda=initial_lambda,
            **kwargs,
        )
        self.budget = budget
        self.lambda_lr = lambda_lr
        self.current_lambda = initial_lambda
        self.safety_margin = safety_margin
        self.history.update({"cost": [], "lambda": []})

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

        best_feasible_rmst = -float("inf")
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

                    current_norm = 0.0
                    for p in self.policy.parameters():
                        if p.grad is not None:
                            current_norm += p.grad.data.norm(2).item() ** 2
                    total_norm += current_norm**0.5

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
                    if check_rmst > best_feasible_rmst:
                        best_feasible_rmst = check_rmst
                        best_state = copy.deepcopy(self.policy.state_dict())

                self.history["epoch"].append(epoch)
                self.history["loss"].append(epoch_loss / n_batches)
                self.history["rmst"].append(check_rmst)
                self.history["grad_norm"].append(total_norm / n_batches)
                self.history["avg_ipcw_weight"].append(total_ipcw_w / n_batches)
                self.history["max_ipcw_weight"].append(max_ipcw_w_epoch)
                self.history["val_loss"].append(
                    v_loss if not np.isnan(v_loss) else np.nan
                )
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
