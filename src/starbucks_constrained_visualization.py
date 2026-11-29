import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--dir", type=str, default=os.path.join("output", "starbucks_copl"))
base_dir = parser.parse_args().dir
os.makedirs(base_dir, exist_ok=True)

input_csv_path = os.path.join(base_dir, "copl_summary.csv")
output_plot_path = os.path.join(base_dir, "tradeoff_plot.png")

# Behavior-policy values and budget written by starbucks_constrained_opl_pipeline.py
meta_path = os.path.join(base_dir, "copl_meta.json")
if not os.path.exists(meta_path):
    print(f"Error: File not found at {meta_path}")
    exit(1)
with open(meta_path) as f:
    meta = json.load(f)
behavior_rmst = meta["behavior_rmst"]
behavior_cost = meta["behavior_cost"]
budget = meta["budget"]

if not os.path.exists(input_csv_path):
    print(f"Error: File not found at {input_csv_path}")
    exit(1)

try:
    df = pd.read_csv(input_csv_path, header=[0, 1], index_col=0)
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit(1)

new_columns = []
for col in df.columns.values:
    parts = [
        str(c).strip()
        for c in col
        if "Unnamed" not in str(c) and str(c).lower() != "nan" and str(c) != ""
    ]
    new_columns.append("_".join(parts))
df.columns = new_columns

learner_col = None
for col in df.columns:
    if "learner" in col.lower():
        learner_col = col
        break
if learner_col is None:
    learner_col = df.columns[0]
if learner_col != "learner":
    df.rename(columns={learner_col: "learner"}, inplace=True)
df["learner"] = df["learner"].astype(str)

df_constrained = df[df["learner"].str.startswith("Constrained_")].copy()
if df_constrained.empty:
    print("Warning: No records found with 'Constrained' in learner name.")
    exit(0)


def get_col(df, keywords):
    for col in df.columns:
        if all(k in col for k in keywords):
            return col
    return None


rmst_mean_col = get_col(df_constrained, ["rmst", "mean"])
rmst_std_col = get_col(df_constrained, ["rmst", "std"])
cost_mean_col = get_col(df_constrained, ["cost", "mean"])
cost_std_col = get_col(df_constrained, ["cost", "std"])

if not all([rmst_mean_col, rmst_std_col, cost_mean_col, cost_std_col]):
    print("Error: Could not identify necessary columns.")
    exit(1)

df_constrained["time_reduction_mean"] = behavior_rmst - df_constrained[rmst_mean_col]

plt.figure(figsize=(12, 8))
sns.set_style("whitegrid")

colors = sns.color_palette("viridis", n_colors=len(df_constrained))

marker_map = {
    "IPCW-DR": "D",
    "IPCW-IPS": "s",
    "DR": "^",
    "IPS": "o",
    "Regression": "v",
}

for i, row in df_constrained.iterrows():
    label_text = row["learner"].replace("Constrained_", "")

    marker = marker_map.get(label_text, "o")

    plt.errorbar(
        x=row[cost_mean_col],
        y=row["time_reduction_mean"],
        xerr=None,
        yerr=row[rmst_std_col],
        fmt=marker,
        markersize=12,
        capsize=5,
        label=label_text,
        color=colors[i],
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=10,
    )

plt.scatter(
    behavior_cost,
    0,
    color="gray",
    marker="X",
    s=250,
    label="Behavior Policy",
    zorder=5,
    edgecolors="black",
    linewidth=2,
)

plt.axvline(x=budget, color="red", linestyle="--", linewidth=2, alpha=0.7)
plt.axvspan(0, budget, alpha=0.1, color="green")

plt.title("Cost-Effectiveness Trade-off: Time Reduction vs. Cost", fontsize=18, pad=20)
plt.xlabel("Average Cost (Lower is Better)", fontsize=14)
plt.ylabel("Average Time Reduction (Higher is Better)", fontsize=14)

plt.xlim(2.0, 4.0)
plt.ylim(-5, 20)

handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(
    by_label.values(),
    by_label.keys(),
    loc="upper right",
    frameon=True,
    fontsize=11,
    fancybox=True,
    framealpha=0.9,
)

plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()

print(f"Saving plot to: {output_plot_path}")
plt.savefig(output_plot_path, dpi=300, bbox_inches="tight")
plt.close()
