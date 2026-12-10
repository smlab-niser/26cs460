import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

from config.paths import RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50       # specify voltage: 0V, 50V, 100V

dims = [4, 8, 12, 16, 20]

# per-dimension hyperparameters: fill in from find_opt_hdbskd.py
default_params = dict(min_cluster_size=100, min_samples=5)
hdbscan_params = {d: dict(default_params) for d in dims}
# hdbscan_params[4] = dict(min_cluster_size=100, min_samples=50)
# hdbscan_params[8] = dict(min_cluster_size=100, min_samples=5)
# hdbscan_params[12] = dict(min_cluster_size=100, min_samples=50)
# hdbscan_params[16] = dict(min_cluster_size=100, min_samples=120)
# hdbscan_params[20] = dict(min_cluster_size=100, min_samples=5)

cluster_selection_method = "eom"  # "eom" or "leaf"

input_dir = RESULTS_DIR / f"{data_type}/{voltage}V/umapkd"
output_path = input_dir / "hdbscan"
output_path.mkdir(parents=True, exist_ok=True)

rows = []
for k in dims:
    p = hdbscan_params[k]
    if p["min_cluster_size"] < 2 or p["min_samples"] < 1:
        raise ValueError(f"invalid HDBSCAN hyperparameters for {k}D")

    data = pd.read_parquet(input_dir / f"umap{k}d_{voltage}V_{data_type}.parquet")
    if data.empty:
        raise ValueError(f"{k}D input data is empty.")
    if not data["event_id"].is_unique:
        raise ValueError("event_id must be unique.")

    x_columns = [f"umap_{i}" for i in range(k)]
    if not all(col in data.columns for col in x_columns):
        raise ValueError(f"missing columns: {x_columns}")

    X = data[x_columns].to_numpy()
    if not np.isfinite(X).all():
        raise ValueError("data contains NaN or inf")

    model = HDBSCAN(
        min_cluster_size=p["min_cluster_size"],
        min_samples=p["min_samples"],
        cluster_selection_method=cluster_selection_method,
        n_jobs=-1,
        copy=True,
    )
    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))

    print(f"\n[{k}D] min_cluster_size={p['min_cluster_size']}, min_samples={p['min_samples']}")
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    print(f"Noise fraction: {100 * n_noise / len(labels):.2f}%")
    for label, count in pd.Series(labels).value_counts().sort_index().items():
        name = "noise" if label == -1 else f"cluster {label}"
        print(f"{name:>12}: {count:>6} ({100 * count / len(labels):.2f}%)")

    # input table plus the cluster number (-1 = noise) and membership probability
    result = data.copy()
    result["hdbscan_label"] = labels
    result["hdbscan_prob"] = model.probabilities_
    result.to_parquet(output_path / f"hdbscan{k}d_{voltage}V_{data_type}.parquet", index=False)

    rows.append(dict(n_components=k, min_cluster_size=p["min_cluster_size"],
                     min_samples=p["min_samples"], n_clusters=n_clusters, n_noise=n_noise))

pd.DataFrame(rows).to_csv(output_path / f"hdbscankd_params_{voltage}V_{data_type}.csv", index=False)
