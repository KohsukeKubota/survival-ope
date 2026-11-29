import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
import utils

utils.plot_settings()


def visualize_ope_results(
    csv_path: str,
    x_col: str = None,
    log_scale: bool = True,
    show_legend: bool = True,
    n_seeds: int = 100,
    show_ci: bool = True,
):
    path = Path(csv_path)
    if not path.exists():
        print(f"File not found: {csv_path}")
        return

    df = pd.read_csv(path)

    target_metrics = ["MSE", "Bias^2", "Variance"]

    if x_col is None:
        metric_related_cols = []
        for c in df.columns:
            for m in target_metrics:
                if m in c:
                    metric_related_cols.append(c)
                    break

        param_cols = [c for c in df.columns if c not in metric_related_cols]
        varying_params = [c for c in param_cols if df[c].nunique() > 1]

        if varying_params:
            x_col = varying_params[0]
        elif param_cols:
            x_col = param_cols[0]
        else:
            print("Could not determine x-axis column.")
            return

    print(f"X-axis: {x_col}")

    estimators_set = set()
    for c in df.columns:
        for m in target_metrics:
            if c.endswith(f"_{m}"):
                est = c[: -(len(m) + 1)]
                estimators_set.add(est)

    style_estimators = sorted(list(estimators_set))
    palette = sns.color_palette("colorblind", n_colors=len(style_estimators))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
    linestyles = ["-", "--", "-.", ":", "-"]

    style_map = {}
    for i, est in enumerate(style_estimators):
        style_map[est] = {
            "color": palette[i % len(palette)],
            "marker": markers[i % len(markers)],
            "linestyle": linestyles[i % len(linestyles)],
        }

    desired_order = ["DM", "IPS", "DR", "IPCW-IPS", "IPCW-DR"]
    plot_estimators = sorted(
        list(estimators_set),
        key=lambda x: (desired_order.index(x) if x in desired_order else 999, x),
    )

    rows = []
    for _, row in df.iterrows():
        x_val = row[x_col]
        for est in plot_estimators:
            for m in target_metrics:
                mean_col = f"{est}_{m}"
                std_col = f"{est}_{m}_Std"

                if mean_col in df.columns:
                    val = row[mean_col]
                    std = row[std_col] if std_col in df.columns else 0.0

                    rows.append(
                        {
                            "x": x_val,
                            "Estimator": est,
                            "Metric": m,
                            "Value": val,
                            "Std": std,
                        }
                    )

    long_df = pd.DataFrame(rows)

    if long_df.empty:
        print("No data to visualize.")
        return

    unique_metrics = [m for m in target_metrics if m in long_df["Metric"].unique()]
    n_metrics = len(unique_metrics)

    FONT_SIZES = {
        "title": 18,
        "label": 16,
        "tick": 14,
        "legend": 18,
    }

    fig, axes = plt.subplots(
        1, n_metrics, figsize=(5.0 * n_metrics, 3.5), constrained_layout=True
    )

    if n_metrics == 1:
        axes = [axes]
    elif isinstance(axes, np.ndarray):
        axes = axes.flatten()

    for ax, metric in zip(axes, unique_metrics):
        metric_df = long_df[long_df["Metric"] == metric]

        for est in plot_estimators:
            dat = metric_df[metric_df["Estimator"] == est].sort_values("x")
            if dat.empty:
                continue

            style = style_map.get(est, {})

            ax.plot(
                dat["x"],
                dat["Value"],
                marker=style.get("marker", "o"),
                label=est,
                color=style.get("color", "black"),
                linewidth=2.0,
                markersize=8,
                linestyle=style.get("linestyle", "-"),
            )

            if show_ci and dat["Std"].sum() > 0:
                se = dat["Std"] / np.sqrt(n_seeds)
                ci_width = 1.96 * se
                lower = dat["Value"] - ci_width
                upper = dat["Value"] + ci_width
                ax.fill_between(
                    dat["x"],
                    lower,
                    upper,
                    color=style.get("color", "black"),
                    alpha=0.2,
                    edgecolor=None,
                )

        if log_scale:
            ax.set_yscale("log")

        if pd.api.types.is_numeric_dtype(df[x_col]):
            ax.xaxis.set_major_formatter(ticker.ScalarFormatter())

        ax.set_title(metric, fontsize=FONT_SIZES["title"])
        ax.set_xlabel(x_col, fontsize=FONT_SIZES["label"])

        ax.tick_params(axis="both", which="major", labelsize=FONT_SIZES["tick"])

        ax.grid(True, linestyle="--", alpha=0.6)
        sns.despine(ax=ax)

    if show_legend:
        handles_dict = {}
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                if label not in handles_dict:
                    handles_dict[label] = handle

        final_handles = []
        final_labels = []
        for est in plot_estimators:
            if est in handles_dict:
                final_handles.append(handles_dict[est])
                final_labels.append(est)

        fig.legend(
            final_handles,
            final_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.25),
            ncol=len(final_handles),
            frameon=True,
            facecolor="#EEEEEE",
            edgecolor="black",
            fontsize=FONT_SIZES["legend"],
        )

    output_suffix = f"_{x_col}"
    pdf_path = path.parent / f"ope_comparison{output_suffix}.pdf"
    png_path = path.parent / f"ope_comparison{output_suffix}.png"

    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {pdf_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv-path", type=str, required=True, help="Path to aggregated_metrics.csv"
    )
    parser.add_argument("--x-col", type=str, default=None, help="Name of x-axis column")
    parser.add_argument(
        "--no-log-scale", action="store_true", help="Disable log scale for Y-axis"
    )
    parser.add_argument("--hide-legend", action="store_true", help="Hide legend")
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=100,
        help="Number of seeds for CI calculation (default: 100)",
    )
    parser.add_argument(
        "--no-ci", action="store_true", help="Do not show confidence intervals"
    )

    args = parser.parse_args()

    visualize_ope_results(
        csv_path=args.csv_path,
        x_col=args.x_col,
        log_scale=not args.no_log_scale,
        show_legend=not args.hide_legend,
        n_seeds=args.n_seeds,
        show_ci=not args.no_ci,
    )
