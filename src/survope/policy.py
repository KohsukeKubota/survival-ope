"""Softmax policies over discrete actions (linear and multilayer perceptron)."""

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearSoftmaxPolicy(nn.Module):
    """Softmax over a linear function of the context."""

    def __init__(self, context_dim: int, n_actions: int):
        super().__init__()
        self.linear = nn.Linear(context_dim, n_actions)

        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear(x)
        return F.softmax(logits, dim=1)

    def get_logits(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x)
            logits = self.linear(x_tensor).cpu().numpy()
        return logits

    def get_action_probs(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x)
            probs = self.forward(x_tensor).cpu().numpy()
        return probs


class NeuralSoftmaxPolicy(nn.Module):
    """Softmax over an MLP with ReLU hidden layers of sizes ``hidden_dims``."""

    def __init__(self, context_dim: int, n_actions: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        input_dim = context_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU())
            input_dim = h_dim

        layers.append(nn.Linear(input_dim, n_actions))
        self.network = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.network(x)
        return F.softmax(logits, dim=1)

    def get_logits(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x)
            logits = self.network(x_tensor).cpu().numpy()
        return logits

    def get_action_probs(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x)
            probs = self.forward(x_tensor).cpu().numpy()
        return probs
