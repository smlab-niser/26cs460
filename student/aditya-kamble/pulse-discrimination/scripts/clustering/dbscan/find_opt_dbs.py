import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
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
    output_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}" / "dbscan"
elif dim_red == "umap":
    input_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}2d" / f"{dim_red}2d_{voltage}V_{data_type}.parquet"
    output_path = RESULTS_DIR / f"{data_type}/{voltage}V/{dim_red}2d" / "dbscan"

output_path.mkdir(parents=True, exist_ok=True)

min_samples_values = (10, 20, 30, 50, 80)


def elbow_eps(k_dist):
    """Rough elbow of a sorted k-distance curve: the point furthest below the straight line
    joining the two ends of the normalised curve. The top 1% of the curve is clipped first so a
    few extreme outliers cannot dominate the scale."""
    k = np.minimum(k_dist, np.percentile(k_dist, 99))
    x = np.linspace(0, 1, len(k))
    y = (k - k[0]) / max(k[-1] - k[0], 1e-12)
    return float(k[np.argmax(x - y)])

# load
data = pd.read_parquet(input_path)
X = data[[f"{dim_red}_x", f"{dim_red}_y"]].to_numpy()
if not np.isfinite(X).all():
    raise ValueError(f"{dim_red}_x / {dim_red}_y contain NaN or inf")
print(f"Clustering {len(X)} events")

'''
neighbour distances for the largest min_samples; column (m - 1) is the distance to the 
m-th neighbour (the point itself counts as the first), so one search serves every min_samples
'''

distances, _ = NearestNeighbors(n_neighbors=max(min_samples_values)).fit(X).kneighbors(X)

n = len(min_samples_values)
fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), squeeze=False)
cmap = plt.get_cmap("tab20")

print(f"{'min_samples':>11} {'eps':>6} {'clusters':>9} {'noise %':>8}")
for col, min_samples in enumerate(min_samples_values):
    k_dist = np.sort(distances[:, min_samples - 1])
    eps = elbow_eps(k_dist)

    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise = labels == -1
    print(f"{min_samples:>11} {eps:>6.2f} {n_clusters:>9} {100 * noise.mean():>8.1f}")

    # top row: k-distance curve with the chosen eps
    ax = axes[0, col]
    ax.plot(k_dist)
    ax.axhline(eps, color="red", ls="--")
    ax.set_title(f"min_samples={min_samples}, eps={eps:.2f}", fontsize=10)
    ax.set_xlabel("points sorted by k-distance")
    if col == 0:
        ax.set_ylabel("k-distance")

    # bottom row: DBSCAN clusters (noise in gray)
    ax = axes[1, col]
    ax.scatter(X[noise, 0], X[noise, 1], s=2, c="lightgray")
    for label in range(n_clusters):
        mask = labels == label
        ax.scatter(X[mask, 0], X[mask, 1], s=3, color=cmap(label % 20))
    ax.set_title(f"{n_clusters} clusters, noise {100 * noise.mean():.1f}%", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

fig.suptitle(f"DBSCAN with eps from the k-distance elbow")
fig.tight_layout()
fig.savefig(output_path / f"opt_dbscan_run_{voltage}V_{data_type}.png", dpi=150)
plt.show()