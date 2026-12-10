import numpy as np
import pandas as pd
import umap

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn"  # specify data type: real or syn
voltage = 50      # specify voltage: 0V, 50V, 100V

# paths
input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V/umapkd"
output_path.mkdir(parents=True, exist_ok=True)

# dimensions to run
dims = [4, 8, 12, 16, 20]

# per-dimension hyperparameters: fill in from umapkd_para_study.py
default_params = dict(n_neighbors=50, min_dist=0.99, n_epochs=1000)
umap_params = {d: dict(default_params) for d in dims}
# umap_params[4]  = dict(n_neighbors=30, min_dist=0.50, n_epochs=1000)
# umap_params[12]  = dict(n_neighbors=100, min_dist=0.99, n_epochs=1000)
# umap_params[20]  = dict(n_neighbors=30, min_dist=0.99, n_epochs=1000)

metric = "euclidean"
random_state = 42
use_flags = True  # true for timing_missing flags, false for the features only

# load data
data = pd.read_parquet(input_path)
ml_columns = [c for c in data.columns if c != "event_id"]
if not use_flags:
    ml_columns = [c for c in ml_columns if not c.startswith("timing_missing")]

X = data[ml_columns].to_numpy()
if not np.isfinite(X).all():
    raise ValueError("input has nan or inf; run the scaling script first")
print(f"Running umap on {len(X)} samples with {len(ml_columns)} input columns")

used = {}
for k in dims:
    p = umap_params[k]
    if p["n_neighbors"] >= len(X):
        raise ValueError(f"n_neighbors ({p['n_neighbors']}) must be less than the number of samples ({len(X)})")

    reducer = umap.UMAP(
        n_neighbors=p["n_neighbors"],
        min_dist=p["min_dist"],
        n_components=k,
        n_jobs=1,
        metric=metric,
        random_state=random_state,
        n_epochs=p["n_epochs"],
    )
    embedding = reducer.fit_transform(X)

    # save with event_id: columns umap_0 ... umap_{k-1}
    result = pd.DataFrame(embedding, columns=[f"umap_{i}" for i in range(k)])
    result.insert(0, "event_id", data["event_id"].to_numpy())
    out_file = output_path / f"umap{k}d_{voltage}V_{data_type}.parquet"
    result.to_parquet(out_file, index=False)
    used[k] = p
    print(f"[{k:>2}D] wrote {len(result)} events to {out_file.name}")

# record what was used
params_df = pd.DataFrame.from_dict(used, orient="index")
params_df.index.name = "n_components"
params_df["metric"] = metric
params_df["random_state"] = random_state
params_df["use_flags"] = use_flags
params_df.to_csv(output_path / f"umapkd_params_{voltage}V_{data_type}.csv")