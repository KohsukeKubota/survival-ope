# Off-Policy Evaluation and Learning for Survival Outcomes Under Censoring

[![IJCAI 2026](https://img.shields.io/badge/IJCAI-2026-1f4e79)](https://doi.org/10.24963/ijcai.2026/253)
[![arXiv](https://img.shields.io/badge/arXiv-2603.22900-b31b1b)](https://arxiv.org/abs/2603.22900)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**`survope`** is a Python library for off-policy evaluation (OPE) and learning
with right-censored survival outcomes. Estimate restricted mean survival time
(RMST) from logged actions with IPCW-IPS or IPCW-DR, then learn a policy
with an optional budget constraint.

[Run the Python example](examples/quickstart.py) · [Open the notebook](examples/quickstart.ipynb) · [Reproduce the experiments](#reproducing-the-paper) · [Cite the paper](#citation)

> Kohsuke Kubota, Mitsuhiro Takahashi, Yuta Saito.
> **Off-Policy Evaluation and Learning for Survival Outcomes Under Censoring.**
> *IJCAI 2026.* [[paper]](https://doi.org/10.24963/ijcai.2026/253) [[arXiv]](https://arxiv.org/abs/2603.22900) [[project page]](https://kkubota.com/publication/ijcai2026offpolicy/)

## Why censoring matters

Many decisions aim to extend the time until an event, such as patient survival or the time
until a customer churns. Logged data for such outcomes are usually *right-censored*: for
some users we only know that the event had not happened by the end of the observation.
Standard OPE estimators treat the censoring time as if it were the event time and therefore
**systematically underestimate** the value of a policy.

<p align="center">
  <img src="docs/images/teaser.png" width="560" alt="Naive estimators treat censored observations as events and underestimate the policy value">
</p>

Inverse probability of censoring weighting (IPCW) accounts for the chance of
remaining under observation. Both estimators assume action overlap, conditionally
independent censoring given context and action, and a correctly specified censoring model.

| | What it does |
|---|---|
| **IPCW-IPS** | Uses the logging policy’s action probabilities and censoring weights to estimate RMST |
| **IPCW-DR** | Doubly robust version that adds an outcome (survival) model and stays consistent if either the propensity score or the outcome model is correct |
| **Policy learning** | Policy gradients built on IPCW-IPS / IPCW-DR, including a primal-dual method for maximizing survival under a budget constraint |

## Installation

We use [uv](https://docs.astral.sh/uv/). `uv sync` installs the exact versions used for
the paper (Python 3.10, recorded in `uv.lock`).

```bash
git clone https://github.com/KohsukeKubota/survival-ope.git
cd survival-ope
uv sync --all-extras        # library + experiment dependencies
source .venv/bin/activate
```

With pip, `pip install -e ".[experiments]"` installs the package with compatible versions.
The code runs on Linux, macOS (Apple silicon) and Windows. On Linux and Windows, `uv sync`
installs the CPU build of PyTorch. Intel Macs are not supported, because PyTorch 2.9 provides
no builds for them.

## Quickstart

```python
import numpy as np
import pandas as pd
from survope import (SurvivalDataGenerator, NuisanceModelWrapper,
                     IPSEstimator, IPCWDREstimator, OffPolicyGradientLearner)

# logged data with right-censored survival times
gen = SurvivalDataGenerator(n_actions=10, context_dim=10, tau=2.0, rho=0.3, random_state=0)
log = gen.generate_log_data(n_samples=2000)
cols = [f"x_{i}" for i in range(10)]
df = pd.DataFrame(log["context"], columns=cols)
df["action"], df["T"], df["event"] = log["action"], log["T"], log["event"]

# propensity score, censoring and outcome models
nuisance = NuisanceModelWrapper()
nuisance.fit_all(df, context_cols=cols, action_col="action", time_col="T", event_col="event")

# Evaluate a uniform target policy. Replace each row with the probabilities
# your own policy assigns to actions 0 through 9 for that context.
pi_e = np.full((len(df), 10), 1.0 / 10)
v_naive = IPSEstimator(nuisance, tau=2.0, n_time_grids=100).estimate(df, pi_e)
v_ipcw_dr = IPCWDREstimator(nuisance, tau=2.0, n_time_grids=100).estimate(df, pi_e)
print(f"Uniform policy RMST (naive IPS = {v_naive:.3f}, IPCW-DR = {v_ipcw_dr:.3f})")

# learn a policy that maximizes the RMST
learner = OffPolicyGradientLearner(context_dim=10, n_actions=10, estimator_type="IPCW-DR", tau=2.0)
learner.fit(df, nuisance)
```

The [full script](examples/quickstart.py) and [step-by-step notebook](examples/quickstart.ipynb)
use an epsilon-greedy target policy based on the simulator's true RMST for each action.
For that policy, the script prints the following results.

```
censoring rate: 28.7%
true value: 1.816
          DM: 1.503
 IPS (naive): 1.641
    IPCW-IPS: 1.851
     IPCW-DR: 1.780
RMST of a uniform random policy: 1.358
RMST of the learned policy:      1.478
```

## Results at a glance

In the simulation studies, the naive estimators (IPS, DR) keep a large bias as the logged data
grow, while IPCW-DR achieves the smallest MSE once a moderate amount of data is available
(left, Figure 2(a) of the paper). Policies learned with the IPCW-DR gradient attain the highest
survival relative to the logging policy (right, Figure 3(a)).

<p align="center">
  <img src="docs/images/ope_comparison_n_train.png" width="62%" alt="OPE: MSE, squared bias and variance against the logged data size">
  <img src="docs/images/opl_comparison_n_train_Ratio.png" width="34%" alt="OPL: policy value relative to the logging policy against the training sample size">
</p>

## Repository layout

```
src/survope/          the library
  estimators.py       DM, IPS, DR, IPCW-IPS, IPCW-DR (RMST estimators)
  nuisance.py         propensity score (logistic), censoring and outcome (Cox PH) models
  learners.py         regression, policy-gradient and primal-dual (constrained) learners
  policy.py           softmax policies (linear / MLP)
  synthetic.py        synthetic data-generating process of Section 4
experiments/
  synthetic/          simulation studies (configs, runners, plotting)
  starbucks/          real-world case study on the Starbucks rewards data
examples/             quickstart script and notebook
tests/                unit tests and bit-for-bit regression tests against the paper code
```

## Reproducing the paper

Every command below is run from the repository root. Results are written to `output/`.

| Paper | Command |
|---|---|
| Figure 2 (a) OPE vs. sample size | `python experiments/synthetic/run.py ope_sample_size_comparison` |
| Figure 2 (b) OPE vs. censoring rate | `python experiments/synthetic/run.py ope_censoring_comparison` |
| Figure 2 (c) OPE vs. policy divergence | `python experiments/synthetic/run.py ope_epsilon_comparison` |
| Figure 3 (a) OPL vs. sample size | `python experiments/synthetic/run.py opl_sample_size_comparison` |
| Figure 3 (b) OPL vs. censoring rate | `python experiments/synthetic/run.py opl_censoring_comparison` |
| Figure 4 (appendix) OPL vs. logging policy quality | `python experiments/synthetic/run.py opl_beta_comparison` |
| Table 1 Starbucks OPE | `python experiments/starbucks/run_ope.py` |
| Table 2 Starbucks constrained OPL | `python experiments/starbucks/run_copl.py && python experiments/starbucks/visualize_copl.py` |

`python experiments/synthetic/run.py --all` runs the six synthetic experiments in parallel.

<details>
<summary>Running time and options</summary>

- The synthetic experiments use 100 seeds and a test set of 100,000 contexts, as in the paper.
  Each configuration takes several hours on a laptop CPU.
- `mu_standardization: population` (default) standardizes the log-location of the event time
  with fixed population moments, so that training, test and calibration samples share the same
  data-generating process. `batch` standardizes each sample by its own moments.
- The constrained OPL experiment trains 8 learners for 500 epochs in each of 100 trials.
  Trials are independent and can be split into seed ranges and merged:
  ```bash
  for s in 0 20 40 60 80; do
    python experiments/starbucks/run_copl.py --seed-start $s --seed-end $((s+20)) \
      --output-dir output/starbucks_copl/shard_$s &
  done; wait
  python experiments/starbucks/run_copl.py --output-dir output/starbucks_copl \
    --merge output/starbucks_copl/shard_{0,20,40,60,80}
  ```
</details>

### Starbucks data

The case study uses the
[Starbucks App Customer Reward Program data](https://www.kaggle.com/datasets/blacktile/starbucks-app-customer-reward-program-data)
from Kaggle. Place `portfolio.json`, `profile.json` and `transcript.json` in `data/starbucks/`:

```bash
mkdir -p data/starbucks
curl -L -o data/starbucks.zip \
  https://www.kaggle.com/api/v1/datasets/download/blacktile/starbucks-app-customer-reward-program-data
unzip data/starbucks.zip -d data/starbucks
```

## Tests

```bash
uv run pytest                       # unit tests and synthetic regression tests (about 1 minute)
uv run pytest -m starbucks          # Starbucks regression tests (needs the data, a few minutes)
```

The regression tests compare the outputs with those of the code released with arXiv v2
(git tag [`arxiv-v2`](../../tree/arxiv-v2)).

### Reproducibility

The numbers in the paper are reproduced **exactly** on macOS with Apple silicon and the
versions in `uv.lock`; CI checks this bit for bit. On other CPUs and operating systems,
floating-point results can differ in the last digits, and the differences grow during the
training of the policy networks, so the regression tests there use a tolerance.

## Citation

If you use this code, please cite the paper. GitHub's "Cite this repository" button
(from [`CITATION.cff`](CITATION.cff)) gives the same reference.

```bibtex
@inproceedings{kubota2026offpolicy,
  title     = {Off-Policy Evaluation and Learning for Survival Outcomes Under Censoring},
  author    = {Kubota, Kohsuke and Takahashi, Mitsuhiro and Saito, Yuta},
  booktitle = {Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, {IJCAI-26}},
  pages     = {2273--2281},
  year      = {2026},
  doi       = {10.24963/ijcai.2026/253}
}
```

## Maintainer

This repository is maintained by Kohsuke Kubota, the first author of the paper. Please use
[GitHub issues](../../issues) for questions and bug reports.

## License

MIT License. See [LICENSE](LICENSE).
