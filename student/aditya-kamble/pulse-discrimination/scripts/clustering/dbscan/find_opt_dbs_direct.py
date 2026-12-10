import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50      # specify voltage: 0V, 50V, 100V

use_flags = True   # true for timing_missing flags, false for 23 features only

input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V" / "dbscan_direct"
output_path.mkdir(parents=True, exist_ok=True)

min_samples_values = (10, 20, 30, 50, 80)


def elbow_eps(k_dist):
    """Elbow of a sorted k-distance curve: the point furthest below the line joining the ends of
    the normalised curve. The top 1% is clipped first so extreme outliers don't dominate."""
    k = np.minimum(k_dist, np.percentile(k_dist, 99))
    x = np.linspace(0, 1, len(k))
    y = (k - k[0]) / max(k[-1] - k[0], 1e-12)
    return float(k[np.argmax(x - y)])


# load
data = pd.read_parquet(input_path)
ml_columns = [c for c in data.columns if c != "event_id"]
if not use_flags:
    ml_columns = [c for c in ml_columns if not c.startswith("timing_missing")]
X = data[ml_columns].to_numpy()
if not np.isfinite(X).all():
    raise ValueError("input has nan or inf")
print(f"Clustering {len(X)} events in {X.shape[1]-2} dimensions")

# column (m - 1) is the distance to the m-th neighbour (the point itself is the first)
distances, _ = NearestNeighbors(n_neighbors=max(min_samples_values)).fit(X).kneighbors(X)

n = len(min_samples_values)
fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
rows = []

print(f"{'min_samples':>11} {'eps':>6} {'clusters':>9} {'noise %':>8}")
for col, min_samples in enumerate(min_samples_values):
    k_dist = np.sort(distances[:, min_samples - 1])
    eps = elbow_eps(k_dist)

    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_pct = 100 * np.mean(labels == -1)
    print(f"{min_samples:>11} {eps:>6.2f} {n_clusters:>9} {noise_pct:>8.1f}")
    rows.append(dict(min_samples=min_samples, eps=eps, n_clusters=n_clusters, noise_pct=noise_pct))

    ax = axes[0, col]
    ax.plot(k_dist)
    ax.axhline(eps, color="red", ls="--")
    ax.set_title(f"min_samples={min_samples}, eps={eps:.2f}\n{n_clusters} clusters, noise {noise_pct:.1f}%", fontsize=10)
    ax.set_xlabel("points sorted by k-distance")
    if col == 0:
        ax.set_ylabel("k-distance")

pd.DataFrame(rows).to_csv(output_path / f"opt_dbscan_summary_{voltage}V_{data_type}.csv", index=False)
fig.suptitle("DBSCAN with eps from the k-distance elbow")
fig.tight_layout()
fig.savefig(output_path / f"opt_dbscan_run_{voltage}V_{data_type}.png", dpi=150)
plt.show()
