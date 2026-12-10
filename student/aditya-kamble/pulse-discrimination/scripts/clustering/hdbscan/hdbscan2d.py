import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import HDBSCAN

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

# HDBSCAN hyperparameters
min_cluster_size = 100
min_samples = 50
cluster_selection_method = "eom"  # "eom" or "leaf"

# load and check data
data = pd.read_parquet(input_path)

if data.empty:
    raise ValueError("Input data is empty.")

if not data["event_id"].is_unique:
    raise ValueError("event_id must be unique.")

if min_cluster_size < 2 or min_samples < 1:
    raise ValueError("invalid HDBSCAN hyperparameters.")

# Select embedding coordinates
x_columns = [f"{dim_red}_x", f"{dim_red}_y"]

if not all(col in data.columns for col in x_columns):
    raise ValueError(f"missing columns: {x_columns}")

X = data[x_columns].to_numpy()

if not np.isfinite(X).all():
    raise ValueError("data contains NaN or inf")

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

# Plot HDBSCAN
fig, ax = plt.subplots(figsize=(7, 7))

noise = result[result["hdbscan_label"] == -1]

ax.scatter(
    noise[x_columns[0]],
    noise[x_columns[1]],
    s=3,
    c="lightgray",
    label=f"noise ({len(noise)})"
)

cmap = plt.get_cmap("tab20")
for label, group in result[result["hdbscan_label"] != -1].groupby("hdbscan_label"):
    ax.scatter(
        group[x_columns[0]],
        group[x_columns[1]],
        s=4,
        color=cmap(label % 20),
        label=f"cluster {label} ({len(group)})"
    )
ax.legend(markerscale=3, fontsize=12)
ax.set_title(f"HDBSCAN Clustering: {voltage}V ({data_type})", fontsize = 18)
ax.set_xlabel(x_columns[0], fontsize=15)
ax.set_ylabel(x_columns[1], fontsize=15)
ax.tick_params(axis="both", labelsize=15, length=6, width=1.5)
fig.savefig(output_path / f"hdbscan_{voltage}V_{data_type}.png", dpi=150, bbox_inches="tight")
plt.show()
