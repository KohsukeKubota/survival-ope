# Environment

This project is tested with Python 3.10 (3.10.20) on macOS (Apple silicon).
Install the required libraries with either `uv` or `pip`:

```bash
# with uv
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate

# or with pip
pip install -r requirements.txt
```

requirements.txt content:
```
numpy>=2.0.0
pandas>=2.2.0
scipy>=1.13.0
torch==2.9.1
scikit-learn>=1.5.0
lifelines>=0.28.0
scikit-survival>=0.22.0
matplotlib>=3.8.0
seaborn>=0.13.0
tqdm>=4.66.0
PyYAML>=6.0.0
```

Tested versions: numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, torch 2.9.1,
scikit-learn 1.7.2, lifelines 0.30.0, scikit-survival 0.25.0.


# Simulation Studies

Assuming the current directory is the root directory.
Each script writes its results to `output/<config name>_results/`
(`raw_results.csv`, `aggregated_metrics.csv`, figures and `execution.log`).

## OPE (Off-Policy Evaluation)
Execution:
```bash
bash commands/exec_sim_ope.sh config/simulation_params/sim_ope_sample_size_comparison.yaml
bash commands/exec_sim_ope.sh config/simulation_params/sim_ope_epsilon_comparison.yaml
bash commands/exec_sim_ope.sh config/simulation_params/sim_ope_censoring_comparison.yaml
```

Visualization (also run automatically at the end of each execution):
```bash
python src/visualize_ope.py --csv-path output/sim_ope_sample_size_comparison_results/aggregated_metrics.csv
python src/visualize_ope.py --csv-path output/sim_ope_censoring_comparison_results/aggregated_metrics.csv
python src/visualize_ope.py --csv-path output/sim_ope_epsilon_comparison_results/aggregated_metrics.csv
```

## OPL (Off-Policy Learning)
Execution:
```bash
bash commands/exec_sim_opl.sh config/simulation_params/sim_opl_sample_size_comparison.yaml
bash commands/exec_sim_opl.sh config/simulation_params/sim_opl_censoring_comparison.yaml
bash commands/exec_sim_opl.sh config/simulation_params/sim_opl_beta_comparison.yaml
```

Visualization (also run automatically at the end of each execution):
```bash
python src/visualize_opl.py --csv-path output/sim_opl_sample_size_comparison_results/aggregated_metrics.csv
python src/visualize_opl.py --csv-path output/sim_opl_censoring_comparison_results/aggregated_metrics.csv
python src/visualize_opl.py --csv-path output/sim_opl_beta_comparison_results/aggregated_metrics.csv
```

## Configuration notes
- `n_seeds: 100` and `n_test: 100000` follow the settings in the paper.
- `mu_standardization: population` standardizes the log-location of the event time
  with fixed population moments, so that the training, test and calibration samples
  share the same data-generating process. Setting it to `batch` standardizes each
  generated sample by its own moments instead.
- Running all conditions with 100 seeds takes several hours per configuration on a
  laptop CPU. The configurations are independent and can be run in parallel
  (e.g. with `OMP_NUM_THREADS=1` for each process).


# Real-World Case Study (Starbucks)
Data Preparation:
```bash
mkdir -p data/starbucks
curl -L -o data/starbucks-app-customer-reward-program-data.zip \
  https://www.kaggle.com/api/v1/datasets/download/blacktile/starbucks-app-customer-reward-program-data
unzip data/starbucks-app-customer-reward-program-data.zip -d data/starbucks
```

Execution and Visualization:
```bash
# OPE (Table 1) -> data/starbucks/ope_metrics_final.csv
python src/starbucks_ope_pipeline.py

# Constrained OPL (Table 2) -> output/starbucks_copl/
python src/starbucks_constrained_opl_pipeline.py
python src/starbucks_constrained_visualization.py
```

The constrained OPL experiment trains 8 gradient-based learners for 500 epochs in
each of the 100 trials. Trials are independent, so they can be split into seed
ranges, run in parallel and merged (the merged results are identical to a single run):
```bash
for s in 0 20 40 60 80; do
  python src/starbucks_constrained_opl_pipeline.py --seed-start $s --seed-end $((s+20)) \
    --output-dir output/starbucks_copl/shard_$s &
done
wait
python src/starbucks_constrained_opl_pipeline.py --output-dir output/starbucks_copl \
  --merge output/starbucks_copl/shard_{0,20,40,60,80}
python src/starbucks_constrained_visualization.py
```


# License

This code is released under the MIT License (see `LICENSE`).
