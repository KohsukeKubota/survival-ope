"""survope: off-policy evaluation and learning for survival outcomes under censoring.

Reference implementation of Kubota, Takahashi and Saito,
"Off-Policy Evaluation and Learning for Survival Outcomes Under Censoring", IJCAI 2026.
"""

from .estimators import (
    BaseRMSTEstimator,
    DMEstimator,
    DREstimator,
    IPCWDREstimator,
    IPCWIPSEstimator,
    IPSEstimator,
)
from .learners import (
    BaseLearner,
    ConstrainedRegressionLearner,
    OffPolicyGradientLearner,
    PrimalDualLearner,
    RegressionLearner,
)
from .nuisance import MisspecifiedModelWrapper, NuisanceModelWrapper
from .policy import LinearSoftmaxPolicy, NeuralSoftmaxPolicy
from .synthetic import SurvivalDataGenerator

__version__ = "1.0.0"

__all__ = [
    "BaseRMSTEstimator",
    "DMEstimator",
    "IPSEstimator",
    "DREstimator",
    "IPCWIPSEstimator",
    "IPCWDREstimator",
    "NuisanceModelWrapper",
    "MisspecifiedModelWrapper",
    "BaseLearner",
    "RegressionLearner",
    "ConstrainedRegressionLearner",
    "OffPolicyGradientLearner",
    "PrimalDualLearner",
    "LinearSoftmaxPolicy",
    "NeuralSoftmaxPolicy",
    "SurvivalDataGenerator",
]
