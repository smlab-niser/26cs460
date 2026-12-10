import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
import matplotlib.pyplot as plt

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50      # specify voltage: 0V, 50V, 100V

use_flags = True   # true for timing_missing flags, false for 23 features only

input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V" / "hdbscan_direct"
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
ml_columns = [c for c in data.columns if c != "event_id"]
if not use_flags:
    ml_columns = [c for c in ml_columns if not c.startswith("timing_missing")]
X = data[ml_columns].to_numpy()
if not np.isfinite(X).all():
    raise ValueError("input has nan or inf")
print(f"Clustering {len(X)} events in {X.shape[1]-2} dimensions")

rows = []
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
        rows.append(dict(min_samples=min_samples, min_cluster_size=min_cluster_size,
                         n_clusters=n_clusters, noise_pct=noise_pct))
        print(f"{min_samples:>11} {min_cluster_size:>16} {n_clusters:>9} {noise_pct:>8.1f}")

df = pd.DataFrame(rows)
df.to_csv(output_path / f"opt_hdbscan_summary_{voltage}V_{data_type}.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
heatmap(axes[0], df, "n_clusters", "number of clusters")
heatmap(axes[1], df, "noise_pct", "noise %")
fig.tight_layout()
fig.savefig(output_path / f"opt_hdbscan_heatmaps_{voltage}V_{data_type}.png", dpi=150)
plt.show()
