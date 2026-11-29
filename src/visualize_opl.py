import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path

import utils

utils.plot_settings()


def _parse_learner_and_metric(col_name: str, target_metrics: list) -> tuple:
    base = col_name[:-5] if col_name.endswith("_Mean") else col_name
    found_metric = "Unknown"
    learner = base
    for m in target_metrics:
        suffix = f"_{m}"
        if base.endswith(suffix):
            found_metric = m
            learner = base[: -len(suffix)]
            break
    return learner, found_metric


def get_consistent_styles():
    ope_to_opl = {
        "DM": "Regression",
        "IPS": "IPS",
        "DR": "DR",
        "IPCW-IPS": "IPCW-IPS",
        "IPCW-DR": "IPCW-DR",
    }

    ope_sorted_keys = ["DM", "DR", "IPCW-DR", "IPCW-IPS", "IPS"]

    palette = sns.color_palette("colorblind", n_colors=len(ope_sorted_keys))
    markers = ["o", "s", "^", "D", "v"]
    linestyles = ["-", "--", "-.", ":", "-"]

    palette_dict = {}
    markers_dict = {}
    dashes_dict = {}

    for i, ope_name in enumerate(ope_sorted_keys):
        opl_name = ope_to_opl.get(ope_name, ope_name)

        palette_dict[opl_name] = palette[i % len(palette)]
        markers_dict[opl_name] = markers[i % len(markers)]

        ls = linestyles[i % len(linestyles)]
        if ls == "-":
            dashes_dict[opl_name] = ""
        elif ls == "--":
            dashes_dict[opl_name] = (4, 1.5)
        elif ls == "-.":
            dashes_dict[opl_name] = (4, 1.5, 1, 1.5)
        elif ls == ":":
            dashes_dict[opl_name] = (1, 1)
        else:
            dashes_dict[opl_name] = ""

    return palette_dict, markers_dict, dashes_dict


def visualize_opl_results(
    csv_path: str,
    x_col: str = None,
    log_scale: bool = False,
    show_legend: bool = True,
    trim_margin: bool = False,
    y_min: float = None,
    y_max: float = None,
):
    path = Path(csv_path)
    if not path.exists():
        return

    df = pd.read_csv(path)
    target_metrics = ["Ratio", "Cost"]
    metric_cols = [c for c in df.columns if c.endswith("_Mean") or c.endswith("_Ratio")]
    param_cols = [
        c for c in df.columns if c not in metric_cols and not c.endswith("_Std")
    ]

    if x_col is None:
        varying_params = [c for c in param_cols if df[c].nunique() > 1]
        if not varying_params:
            return
        x_col = sorted(varying_params, key=lambda x: df[x].nunique(), reverse=True)[0]

    df_melted = df.melt(
        id_vars=param_cols, value_vars=metric_cols, var_name="L_M_S", value_name="Value"
    )
    df_melted[["Learner", "Metric"]] = df_melted["L_M_S"].apply(
        lambda x: pd.Series(_parse_learner_and_metric(x, target_metrics))
    )
    df_melted = df_melted[df_melted["Metric"].isin(target_metrics)]

    preferred_order = ["Regression", "IPS", "DR", "IPCW-IPS", "IPCW-DR"]
    present_learners = df_melted["Learner"].unique()

    learner_order = sorted(
        present_learners,
        key=lambda x: preferred_order.index(x) if x in preferred_order else 999,
    )

    palette_dict, markers_dict, dashes_dict = get_consistent_styles()

    FIG_WIDTH = 3.5
    FIG_HEIGHT = 2.0

    MARGIN_LEFT = 0.18
    MARGIN_RIGHT = 0.95
    MARGIN_BOTTOM = 0.20

    if not trim_margin:
        MARGIN_TOP = 0.75
    else:
        MARGIN_TOP = 0.95

    existing_metrics = [m for m in target_metrics if m in df_melted["Metric"].unique()]

    for metric in existing_metrics:
        subset = df_melted[df_melted["Metric"] == metric]
        if subset.empty:
            continue

        fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

        fig.subplots_adjust(
            left=MARGIN_LEFT, right=MARGIN_RIGHT, bottom=MARGIN_BOTTOM, top=MARGIN_TOP
        )

        sns.lineplot(
            data=subset,
            x=x_col,
            y="Value",
            hue="Learner",
            style="Learner",
            hue_order=learner_order,
            style_order=learner_order,
            palette=palette_dict,
            markers=markers_dict,
            dashes=dashes_dict,
            linewidth=1.5,
            markersize=6,
            ax=ax,
        )

        if log_scale:
            ax.set_yscale("log")

        if y_min is not None or y_max is not None:
            ax.set_ylim(bottom=y_min, top=y_max)

        ax.xaxis.set_major_locator(
            ticker.MaxNLocator(nbins="auto", steps=[1, 2, 5, 10])
        )
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())

        ax.set_xlabel(x_col, fontsize=10)
        ax.set_ylabel(metric, fontsize=10)

        ax.grid(True, linestyle="--", alpha=0.6)
        sns.despine(ax=ax)

        if show_legend and not trim_margin:
            if ax.get_legend():
                ax.get_legend().remove()

            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.05),
                ncol=3,
                fontsize=9,
                frameon=True,
                facecolor="#EEEEEE",
                edgecolor="black",
                borderaxespad=0,
                columnspacing=0.8,
                handletextpad=0.3,
                handlelength=1.2,
                borderpad=0.3,
            )
        else:
            if ax.get_legend():
                ax.get_legend().remove()

        suffix = f"_{x_col}_{metric}"
        if trim_margin:
            suffix += "_trimmed"
        elif not show_legend:
            suffix += "_hidden"

        pdf_path = path.parent / f"opl_comparison{suffix}.pdf"
        png_path = path.parent / f"opl_comparison{suffix}.png"

        plt.savefig(pdf_path, dpi=300)
        plt.savefig(png_path, dpi=300)
        plt.close(fig)

        print(f"Saved: {pdf_path.name}")


def visualize_learning_curve(csv_path: str, budget: float):
    path = Path(csv_path)
    if not path.exists():
        return
    df = pd.read_csv(path)
    available_cols = [c for c in ["cost", "lambda", "rmst"] if c in df.columns]

    if not available_cols:
        return

    df_melted = df.melt(
        id_vars=["epoch"],
        value_vars=available_cols,
        var_name="Metric",
        value_name="Value",
    )
    metric_labels = {"cost": "Cost", "lambda": "Lambda", "rmst": "RMST"}
    df_melted["Metric"] = df_melted["Metric"].map(metric_labels)

    sns.set_palette("colorblind")

    FIG_WIDTH = 3.5
    FIG_HEIGHT = 2.0
    MARGIN_LEFT = 0.18
    MARGIN_RIGHT = 0.95
    MARGIN_BOTTOM = 0.20
    MARGIN_TOP = 0.85

    unique_metrics = df_melted["Metric"].unique()

    for metric in unique_metrics:
        subset = df_melted[df_melted["Metric"] == metric]

        fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
        fig.subplots_adjust(
            left=MARGIN_LEFT, right=MARGIN_RIGHT, bottom=MARGIN_BOTTOM, top=MARGIN_TOP
        )

        sns.lineplot(data=subset, x="epoch", y="Value", linewidth=1.5, ax=ax)

        if metric == "Cost":
            ax.axhline(
                y=budget,
                color="red",
                linestyle="--",
                linewidth=1.0,
                label=f"B={budget}",
            )
            ax.legend(
                loc="upper right",
                fontsize=10,
                frameon=True,
                facecolor="lightgray",
                edgecolor="black",
            )

        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        sns.despine(ax=ax)

        suffix = f"_{metric}"
        pdf_path = path.parent / f"learning_curve_{path.stem}{suffix}.pdf"
        png_path = path.parent / f"learning_curve_{path.stem}{suffix}.png"

        plt.savefig(pdf_path, dpi=300)
        plt.savefig(png_path, dpi=300)
        plt.close(fig)

        print(f"Saved: {pdf_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--x-col", type=str, default=None)
    parser.add_argument("--hide-legend", action="store_true")
    parser.add_argument("--trim-margin", action="store_true")
    parser.add_argument("--budget", type=float, default=0.5)

    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)

    args = parser.parse_args()

    if "history" in args.csv_path:
        visualize_learning_curve(args.csv_path, args.budget)
    else:
        visualize_opl_results(
            args.csv_path,
            args.x_col,
            show_legend=not args.hide_legend,
            trim_margin=args.trim_margin,
            y_min=args.y_min,
            y_max=args.y_max,
        )
