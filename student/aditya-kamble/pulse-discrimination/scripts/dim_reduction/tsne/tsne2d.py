import numpy as np
import pandas as pd
import math
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V/tsne"

use_flags = True  # true for timing_missing flags, false for 23 features only

# tsne hyperparameters
perplexity = 45
early_exaggeration = 12.0
learning_rate = "auto"
init = "pca"
random_state = 42
metric = "euclidean"
max_iter = 2000

use_flags = True # true for timing_missing flags, false for 23 features only

# load
data = pd.read_parquet(input_path)
ml_columns = [c for c in data.columns if c != "event_id"]
if not use_flags:
    ml_columns = [c for c in ml_columns if not c.startswith("timing_missing")]

X = data[ml_columns].to_numpy()
if not np.isfinite(X).all():
    raise ValueError("input has nan or inf; run scaled_features_BC_50V.py first")
print(f"{len(X)} events and {len(ml_columns)-2} features; perplexity: {perplexity}")

tsne = TSNE(
    n_components=2,
    perplexity=perplexity,
    early_exaggeration=early_exaggeration,
    learning_rate=learning_rate,
    init=init,
    random_state=random_state,
    n_jobs=-1,
    metric=metric,
    max_iter=max_iter,
)
embedding = tsne.fit_transform(X)
print(f"Done. KL divergence = {tsne.kl_divergence_:.3f}")

# save parquet
result = pd.DataFrame(
    {
        "event_id": data["event_id"],
        "tsne_x": embedding[:, 0],
        "tsne_y": embedding[:, 1],
    }
)
result.to_parquet(output_path / f"tsne2d_{voltage}V_{data_type}.parquet", index=False, compression="zstd")

# save plot
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(embedding[:, 0], embedding[:, 1], s=2, alpha=0.5)
ax.set_xlabel("t-SNE 1")
ax.set_ylabel("t-SNE 2")
ax.set_title(
    f"t-SNE ({data_type}, {voltage}V, p={perplexity:g}, iter={max_iter}, KL={tsne.kl_divergence_:.3f})"
)
fig.tight_layout()
fig.savefig(output_path / f"tsne2d_{voltage}V_{data_type}.png", dpi=150)
plt.show()