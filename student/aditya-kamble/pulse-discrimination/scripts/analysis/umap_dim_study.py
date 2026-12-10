import pandas as pd
import matplotlib.pyplot as plt

from config.paths import ANALYSIS_DIR

# voltages = ("0V", "50V", "100V")
voltages = ("50V",)

dims = (2, 4, 8)

clusters = {"dbscan": ("tab:blue", "o"), "hdbscan": ("tab:red", "s")}

metrics = {
    "efficiency (%)": "Efficiency (%)",
    "purity (%)": "Purity (%)"
}

output = ANALYSIS_DIR / "umap_dim_study.png"

data = {}

methods = [f"umap{dim}d_{algo}" for dim in dims for algo in clusters]
methods += ["dbscan_direct", "hdbscan_direct"]

for voltage in voltages:
    csv_path = (
        ANALYSIS_DIR / voltage /
        f"syn_{voltage}_eff_purity.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} does not exist")

    df = pd.read_csv(csv_path)

    df = df[df["method_name"].isin(methods)]

    data[voltage] = df.set_index("method_name")

# plot
n_cols = len(voltages)
if n_cols == 0:
    raise ValueError("voltages must contain at least one entry")

fig_width = max(4.5, 3.8 * n_cols + 1.2)
fig, axes = plt.subplots(2, n_cols, figsize=(fig_width, 6), sharex=True, squeeze=False)

for j, voltage in enumerate(voltages):

    df = data[voltage]

    for i, (metric, ylabel) in enumerate(metrics.items()):

        ax = axes[i, j]

        for algo, (color, marker) in clusters.items():

            # UMAP dimensionality results
            values = [
                df.loc[f"umap{dim}d_{algo}", metric]
                if f"umap{dim}d_{algo}" in df.index
                else float("nan")
                for dim in dims
            ]

            ax.plot(
                dims, values,
                color=color,
                marker=marker,
                label=f"UMAP + {algo.upper()}"
            )

            # Direct clustering baseline
            baseline = f"{algo}_direct"

            if baseline in df.index:
                ax.axhline(
                    df.loc[baseline, metric],
                    color=color,
                    linestyle="--",
                    linewidth=1.2,
                    label=f"{algo.upper()} direct"
                )

        ax.set_xticks(dims)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25, linewidth=0.5)

        if j == 0:
            ax.set_ylabel(ylabel)

        if i == 0:
            ax.set_title(f"Si bias: {voltage}")

        if i == 1:
            ax.set_xlabel("UMAP dimension")

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    ncol=4,
    frameon=False
)

fig.tight_layout(rect=(0, 0.10, 1, 1))

fig.savefig(output, dpi=300, bbox_inches="tight")

print(f"Plot saved to: {output}")

plt.show()