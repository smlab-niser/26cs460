import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
import matplotlib.pyplot as plt

from config.paths import RESULTS_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

# tsne or umap
# dim_red = "tsne"
dim_red = "umap"

# input
if dim_red == "tsne":
    input_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}" / f"{dim_red}2d_{voltage}V_{data_type}.parquet"
    output_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}" / "hdbscan"
elif dim_red == "umap":
    input_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}2d" / f"{dim_red}2d_{voltage}V_{data_type}.parquet"
    output_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}2d" / "hdbscan"
output_path.mkdir(parents=True, exist_ok=True)

min_cluster_size_values = (20, 50, 100, 200, 400)
min_samples_values = (5, 10, 20, 50)
cluster_selection_method = "eom"  # "eom" or "leaf"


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


# load
data = pd.read_parquet(input_path)
X = data[[f"{dim_red}_x", f"{dim_red}_y"]].to_numpy()
if not np.isfinite(X).all():
    raise ValueError(f"{dim_red}_x / {dim_red}_y contain NaN or inf")
print(f"Clustering {len(X)} events")

rows, all_labels = [], {}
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
        all_labels[(min_samples, min_cluster_size)] = labels
        rows.append(dict(min_samples=min_samples, min_cluster_size=min_cluster_size,
                         n_clusters=n_clusters, noise_pct=noise_pct))
        print(f"{min_samples:>11} {min_cluster_size:>16} {n_clusters:>9} {noise_pct:>8.1f}")

df = pd.DataFrame(rows)
df.to_csv(output_path / f"opt_hdbscan_summary_{voltage}V_{data_type}.csv", index=False)

# heatmaps of cluster count and noise fraction
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
heatmap(axes[0], df, "n_clusters", "number of clusters")
heatmap(axes[1], df, "noise_pct", "noise %")
fig.tight_layout()
fig.savefig(output_path / f"opt_hdbscan_heatmaps_{voltage}V_{data_type}.png", dpi=150)

# scatter of every setting (noise in gray)
nr, nc = len(min_samples_values), len(min_cluster_size_values)
fig, axes = plt.subplots(nr, nc, figsize=(3.5 * nc, 3.5 * nr), squeeze=False)
cmap = plt.get_cmap("tab20")
for r, min_samples in enumerate(min_samples_values):
    for c, min_cluster_size in enumerate(min_cluster_size_values):
        labels = all_labels[(min_samples, min_cluster_size)]
        noise = labels == -1
        ax = axes[r, c]
        ax.scatter(X[noise, 0], X[noise, 1], s=2, c="lightgray")
        for label in sorted(set(labels) - {-1}):
            mask = labels == label
            ax.scatter(X[mask, 0], X[mask, 1], s=3, color=cmap(label % 20))
        ax.set_title(f"ms={min_samples}, mcs={min_cluster_size}\n"
                     f"{len(set(labels) - {-1})} clusters, noise {100 * noise.mean():.1f}%", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("HDBSCAN: min_samples (ms) x min_cluster_size (mcs)")
fig.tight_layout()
fig.savefig(output_path / f"opt_hdbscan_run_{voltage}V_{data_type}.png", dpi=150)
plt.show()
