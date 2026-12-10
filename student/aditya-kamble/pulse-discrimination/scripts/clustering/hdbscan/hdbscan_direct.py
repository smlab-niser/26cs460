import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50      # specify voltage: 0V, 50V, 100V

use_flags = True   # true for timing_missing flags, false for 23 features only

input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V" / "hdbscan_direct"
output_path.mkdir(parents=True, exist_ok=True)

# HDBSCAN hyperparameters: fill in from find_opt_hdbs_direct.py
min_cluster_size = 100
min_samples = 5
cluster_selection_method = "eom"  # "eom" or "leaf"

# load and check data
data = pd.read_parquet(input_path)

if data.empty:
    raise ValueError("Input data is empty.")

if not data["event_id"].is_unique:
    raise ValueError("event_id must be unique.")

if min_cluster_size < 2 or min_samples < 1:
    raise ValueError("invalid HDBSCAN hyperparameters.")

ml_columns = [c for c in data.columns if c != "event_id"]
if not use_flags:
    ml_columns = [c for c in ml_columns if not c.startswith("timing_missing")]

X = data[ml_columns].to_numpy()

if not np.isfinite(X).all():
    raise ValueError("data contains NaN or inf")
print(f"Clustering {len(X)} events in {X.shape[1]-2} dimensions")

model = HDBSCAN(
    min_cluster_size=min_cluster_size,
    min_samples=min_samples,
    cluster_selection_method=cluster_selection_method,
    n_jobs=-1,
    copy=True,
)
labels = model.fit_predict(X)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = int(np.sum(labels == -1))

print(f"\nNumber of clusters: {n_clusters}")
print(f"Number of noise points: {n_noise}")
print(f"Noise fraction: {100 * n_noise / len(labels):.2f}%")

for label, count in pd.Series(labels).value_counts().sort_index().items():
    name = "noise" if label == -1 else f"cluster {label}"
    print(f"{name:>12}: {count:>6} ({100 * count / len(labels):.2f}%)")

# save: the input table plus the cluster number (-1 = noise) and membership probability
result = data.copy()
result["hdbscan_label"] = labels
result["hdbscan_prob"] = model.probabilities_
result.to_parquet(output_path / f"hdbscan_{voltage}V_{data_type}.parquet", index=False)
print(f"Wrote {len(result)} events to {output_path}")
