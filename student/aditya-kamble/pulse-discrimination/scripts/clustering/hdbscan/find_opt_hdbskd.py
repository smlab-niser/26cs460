import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
import matplotlib.pyplot as plt

from config.paths import RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50       # specify voltage: 0V, 50V, 100V

dims = [4, 8, 12, 16, 20]
min_cluster_size_values = (20, 50, 100, 200, 400)
min_samples_values = (5, 10, 20, 50)
cluster_selection_method = "eom"  # "eom" or "leaf"

input_dir = RESULTS_DIR / f"{data_type}/{voltage}V/umapkd"
output_path = input_dir / "hdbscan"
output_path.mkdir(parents=True, exist_ok=True)


def heatmap(ax, df, col, title):
    table = df.pivot(index="min_samples", columns="min_cluster_size", values=col)
    vals = table.to_numpy(dtype=float)
    ax.imshow(vals, aspect="auto", cmap="Blues")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel("min_cluster_size")
    ax.set_ylabel("min_samples")
    ax.set_title(title)
    mid = (np.nanmin(vals) + np.nanmax(vals)) / 2
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center",
                    color="white" if vals[i, j] > mid else "black")


fig, axes = plt.subplots(len(dims), 2, figsize=(11, 4 * len(dims)), squeeze=False)
rows = []

for row, k in enumerate(dims):
    data = pd.read_parquet(input_dir / f"umap{k}d_{voltage}V_{data_type}.parquet")
    X = data[[f"umap_{i}" for i in range(k)]].to_numpy()
    if not np.isfinite(X).all():
        raise ValueError(f"{k}D embedding contains NaN or inf")
    print(f"\n{k}D: clustering {len(X)} events")

    dim_rows = []
    print(f"{'min_samples':>11} {'min_cluster_size':>16} {'clusters':>9} {'noise %':>8}")
    for min_samples in min_samples_values:
        for min_cluster_size in min_cluster_size_values:
            labels = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_method=cluster_selection_method,
                n_jobs=-1,
                copy=True,
            ).fit_predict(X)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_pct = 100 * np.mean(labels == -1)
            dim_rows.append(dict(n_components=k, min_samples=min_samples,
                                 min_cluster_size=min_cluster_size,
                                 n_clusters=n_clusters, noise_pct=noise_pct))
            print(f"{min_samples:>11} {min_cluster_size:>16} {n_clusters:>9} {noise_pct:>8.1f}")

    df = pd.DataFrame(dim_rows)
    rows.extend(dim_rows)
    heatmap(axes[row, 0], df, "n_clusters", f"{k}D: number of clusters")
    heatmap(axes[row, 1], df, "noise_pct", f"{k}D: noise %")

pd.DataFrame(rows).to_csv(output_path / f"opt_hdbscan_summary_{voltage}V_{data_type}.csv", index=False)
fig.tight_layout()
fig.savefig(output_path / f"opt_hdbscan_run_{voltage}V_{data_type}.png", dpi=150)
plt.show()
