import argparse
import itertools
import numpy as np
import pandas as pd
import re
import sys
from pathlib import Path
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.simulation_opl import run_single_opl_simulation
from src.utils import setup_shared_logger
from src.visualize_opl import visualize_opl_results, visualize_learning_curve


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

    for params_tuple in param_combinations:
        current_varied_params = dict(zip(param_names, params_tuple))
        sim_config = base_params.copy()
        sim_config.update(current_varied_params)

        param_desc = ", ".join([f"{k}={v}" for k, v in current_varied_params.items()])
        pbar.set_description(f"Params: [{param_desc}]")

        for i in range(n_seeds):
            seed = base_seed + i

            pbar.set_postfix(seed=seed, status="Running")

            try:
                n_train = sim_config["n_train"]
                rho = sim_config["rho"]

                res = run_single_opl_simulation(
                    config=sim_config,
                    n_train=n_train,
                    rho=rho,
                    seed=seed,
                    output_dir=output_dir,
                    logger=logger,
                )

                res.update(current_varied_params)
                res["seed"] = seed
                all_results.append(res)

            except Exception as e:
                logger.error(
                    f"Error at params={current_varied_params}, seed={seed}: {e}"
                )
                pbar.set_postfix(seed=seed, status="Error")

            pbar.update(1)

    pbar.close()

    if not all_results:
        logger.warning("No results collected.")
        return

    df_results = pd.DataFrame(all_results)
    df_results.to_csv(output_dir / "raw_results.csv", index=False)

    learner_names = set()
    target_suffixes = ["_RMST", "_Cost"]

    for col in df_results.columns:
        for suffix in target_suffixes:
            if col.endswith(suffix):
                learner_name = col[: -len(suffix)]
                learner_names.add(learner_name)
                break

    learner_names = sorted(list(learner_names))
    logger.info(f"Detected learners for aggregation: {learner_names}")

    metric_suffixes = ["_RMST", "_Cost"]
    metrics = []

    group_keys = param_names
    if not group_keys:
        groups = [("all", df_results)]
    else:
        groups = df_results.groupby(group_keys)

    for key, group in groups:
        if not isinstance(key, tuple):
            key = (key,)

        row = dict(zip(group_keys, key)) if group_keys else {}

        for name in learner_names:
            for suffix in metric_suffixes:
                col_name = f"{name}{suffix}"

                if col_name not in group.columns:
                    continue

                values = group[col_name].values
                values = values[~np.isnan(values)]

                if len(values) == 0:
                    continue

                row[f"{col_name}_Mean"] = np.mean(values)
                row[f"{col_name}_Std"] = np.std(values)

                if suffix == "_RMST" and name != "Behavior":
                    beh_col = "Behavior_RMST"
                    if beh_col in group.columns:
                        behavior_vals = group[beh_col].values
                        behavior_vals = behavior_vals[~np.isnan(behavior_vals)]
                        if len(behavior_vals) == len(values):
                            ratios = values / behavior_vals
                            row[f"{name}_Ratio"] = np.mean(ratios)

        metrics.append(row)

    df_metrics = pd.DataFrame(metrics)
    cols = list(group_keys) + [c for c in df_metrics.columns if c not in group_keys]
    df_metrics = df_metrics[cols]

    agg_csv_path = output_dir / "aggregated_metrics.csv"
    df_metrics.to_csv(agg_csv_path, index=False)

    logger.info("--- Aggregated Results ---")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    logger.info(f"\n{df_metrics}")
    logger.info(f"Results saved to {output_dir}")

    logger.info("Running visualization...")
    try:
        if agg_csv_path.exists():
            visualize_opl_results(csv_path=agg_csv_path)
            logger.info("Aggregated results visualization completed.")
    except Exception as e:
        logger.error(f"Visualization of aggregated results failed: {e}")

    try:
        history_files = list(output_dir.glob("history_*.csv"))

        if history_files:
            logger.info(
                f"Found {len(history_files)} learning history files. Generating plots..."
            )
            for h_file in history_files:
                try:
                    budget_val = 0.0
                    match = re.search(r"bud(\d+\.?\d*)", h_file.stem)
                    if match:
                        budget_val = float(match.group(1))
                    elif "budget" in base_params:
                        budget_val = float(base_params["budget"])

                    visualize_learning_curve(csv_path=str(h_file), budget=budget_val)

                except Exception as e:
                    logger.warning(
                        f"Failed to visualize learning curve for {h_file.name}: {e}"
                    )
            logger.info("Learning curve visualization completed.")
        else:
            logger.info("No learning history files found.")

    except Exception as e:
        logger.error(f"Error during learning curve visualization: {e}")


if __name__ == "__main__":
    main()
