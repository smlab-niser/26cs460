import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from config.paths import RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50       # specify voltage: 0V, 50V, 100V

dims = [4, 8, 12, 16, 20]

# per-dimension hyperparameters: fill in from find_opt_dbskd.py
default_params = dict(eps=1.0, min_samples=80)
dbscan_params = {d: dict(default_params) for d in dims}
# dbscan_params[4] = dict(eps=1.15, min_samples=80)
# dbscan_params[8] = dict(eps=1.63, min_samples=80)
# dbscan_params[12] = dict(eps=1.49, min_samples=80)
# dbscan_params[16] = dict(eps=1.65, min_samples=80)
# dbscan_params[20] = dict(eps=1.77, min_samples=80)

input_dir = RESULTS_DIR / f"{data_type}/{voltage}V/umapkd"
output_path = input_dir / "dbscan"
output_path.mkdir(parents=True, exist_ok=True)

rows = []
for k in dims:
    p = dbscan_params[k]
    if p["eps"] <= 0 or p["min_samples"] < 1:
        raise ValueError(f"invalid DBSCAN hyperparameters for {k}D")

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

    labels = DBSCAN(eps=p["eps"], min_samples=p["min_samples"], n_jobs=-1).fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))

    print(f"\n[{k}D] eps={p['eps']}, min_samples={p['min_samples']}")
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    print(f"Noise fraction: {100 * n_noise / len(labels):.2f}%")
    for label, count in pd.Series(labels).value_counts().sort_index().items():
        name = "noise" if label == -1 else f"cluster {label}"
        print(f"{name:>12}: {count:>6} ({100 * count / len(labels):.2f}%)")

    # input table plus one column with the cluster number (-1 = noise)
    result = data.copy()
    result["dbscan_label"] = labels
    result.to_parquet(output_path / f"dbscan{k}d_{voltage}V_{data_type}.parquet", index=False)

    rows.append(dict(n_components=k, eps=p["eps"], min_samples=p["min_samples"],
                     n_clusters=n_clusters, n_noise=n_noise))

pd.DataFrame(rows).to_csv(output_path / f"dbscankd_params_{voltage}V_{data_type}.csv", index=False)
