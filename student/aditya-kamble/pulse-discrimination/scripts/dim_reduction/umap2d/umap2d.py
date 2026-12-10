import numpy as np
import pandas as pd
import umap
import umap.plot
import matplotlib.pyplot as plt

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

# paths
input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V/umap2d"
output_path.mkdir(parents=True, exist_ok=True)

# UMAP hyperparamters
n_neighbors = 50
min_dist = 0.25
n_components = 2
metric = "euclidean"
random_state = 42
n_epochs = 500

use_flags = True # true for timing_missing flags, false for 23 features only

# load data
data = pd.read_parquet(input_path)
ml_columns = [c for c in data.columns if c != "event_id"]
if not use_flags:
    ml_columns = [c for c in ml_columns if not c.startswith("timing_missing")]

X = data[ml_columns].to_numpy()
if not np.isfinite(X).all():
    raise ValueError("input has nan or inf; run scaled_features_BC_50V.py first")

if n_neighbors >= len(X):
    raise ValueError(f"n_neighbors ({n_neighbors}) must be less than the number of samples ({len(X)})")
print(f"Running umap on {len(X)} samples with {len(ml_columns)-2} features")

#UMAP
reducer = umap.UMAP(
    n_neighbors=n_neighbors,
    min_dist=min_dist,
    n_components=n_components,
    n_jobs=1,
    metric=metric,
    random_state=random_state,
    n_epochs=n_epochs
)
embedding = reducer.fit_transform(X)

# save with event_id
result = pd.DataFrame({"event_id": data["event_id"]})
for i in range(n_components):
    result[f"umap_{'xyz'[i] if i < 3 else i}"] = embedding[:, i]
result.to_parquet(output_path / f"umap2d_{voltage}V_{data_type}.parquet", index=False)
print(f"Wrote {len(result)} events to {output_path}")

# plot (first two components)
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(embedding[:, 0], embedding[:, 1], s=4, alpha=0.5)
ax.set_xlabel("umap_x", fontsize=20)
ax.set_ylabel("umap_y", fontsize=20)
ax.set_title(f"UMAP {voltage}V", fontsize=22)
ax.tick_params(
    axis="both",
    which="major",
    labelsize=15,
    length=6,
    width=1.5
)
fig.tight_layout()
fig.savefig(output_path / f"umap2d_{voltage}V_{data_type}.png", dpi=150)
plt.show()
