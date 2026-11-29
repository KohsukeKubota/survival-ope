import argparse
import itertools
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm
import yaml

from simulation_ope import run_single_ope_simulation
from utils import setup_shared_logger
from visualize_ope import visualize_ope_results


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--output-root", type=str, default="output")
parser.add_argument("--log-file-name", type=str, required=True)
args = parser.parse_args()


def main():
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    experiment_name = config.get("experiment_name", "experiment")
    base_params = config.get("base_params", {})
    varied_params = config.get("varied_params", {})

    n_seeds = config["base_params"]["n_seeds"]
    base_seed = config["base_params"]["base_seed"]

    config_stem = Path(args.config).stem
    dir_name = f"{config_stem}_results"
    output_dir = Path(args.output_root) / dir_name
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_shared_logger(output_dir / args.log_file_name)

    logger.info(f"Start Experiment: {config['experiment_name']}")
    logger.info(f"Config Path: {args.config}")
    logger.info(f"Output Directory: {output_dir}")

    param_names = list(varied_params.keys())
    param_values_list = list(varied_params.values())

    param_combinations = list(itertools.product(*param_values_list))

    total_iterations = len(param_combinations) * n_seeds
    logger.info(
        f"Total iterations: {total_iterations} ({len(param_combinations)} conditions x {n_seeds} seeds)"
    )

    all_results = []
    pbar = tqdm(total=total_iterations)

    for param_tuple in param_combinations:
        current_varied_params = dict(zip(param_names, param_tuple))

        sim_config = base_params.copy()
        sim_config.update(current_varied_params)

        for i in range(n_seeds):
            seed = base_seed + i

            try:
                n_train = sim_config["n_train"]
                rho = sim_config["rho"]

                res = run_single_ope_simulation(
                    config=sim_config,
                    n_train=n_train,
                    rho=rho,
                    seed=seed,
                    logger=logger,
                )

                res.update(current_varied_params)
                res["seed"] = seed
                all_results.append(res)

            except Exception as e:
                logger.error(
                    f"Error at params={current_varied_params}, seed={seed}: {e}"
                )

            pbar.update(1)

    pbar.close()

    if not all_results:
        logger.warning("No results collected.")
        return

    df_results = pd.DataFrame(all_results)
    df_results.to_csv(output_dir / "raw_results.csv", index=False)

    estimator_names = ["IPS", "DR", "DM", "IPCW-IPS", "IPCW-DR"]
    metrics = []

    group_keys = param_names

    if not group_keys:
        groups = [("all", df_results)]
    else:
        groups = df_results.groupby(group_keys)

    for key, group in groups:
        if not isinstance(key, tuple):
            key = (key,)

        row = {}
        if group_keys:
            row = dict(zip(group_keys, key))

        for est in estimator_names:
            if est not in group.columns:
                continue

            preds = group[est].values
            gts = group["ground_truth"].values

            mse = np.mean((preds - gts) ** 2)
            bias_sq = (np.mean(preds) - np.mean(gts)) ** 2
            variance = np.var(preds)

            row[f"{est}_MSE"] = mse
            row[f"{est}_Bias^2"] = bias_sq
            row[f"{est}_Variance"] = variance

        metrics.append(row)

    df_metrics = pd.DataFrame(metrics)
    cols = list(group_keys) + [c for c in df_metrics.columns if c not in group_keys]
    df_metrics = df_metrics[cols]

    csv_path = output_dir / "aggregated_metrics.csv"
    df_metrics.to_csv(csv_path, index=False)

    logger.info("\n--- Aggregated Results ---")
    logger.info(f"\n{df_metrics}")
    logger.info(f"Results saved to {output_dir}")

    try:
        visualize_ope_results(csv_path=csv_path)
    except Exception as e:
        logger.error(f"Visualization failed: {e}")


if __name__ == "__main__":
    main()
