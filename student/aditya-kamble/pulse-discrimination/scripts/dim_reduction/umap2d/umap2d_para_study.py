import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

# paths
input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V/umap2d/para_study"
output_path.mkdir(parents=True, exist_ok=True)

use_flags = True

# run_stages = {"epochs", "n_neighbors", "min_dist"}
# run_stages = {"epochs"}
# run_stages = {"n_neighbors"}
run_stages = {"min_dist"}

# parameters that are constant in this study
metric = "euclidean"
random_state = 42
n_components = 2

# values carried from one stage to the next (UPDATE after each stage)
n_epochs_final = 500           # from the epochs stage
n_neighbors_final = 50         # from the n_neighbors stage
min_dist_base = 0.5            # used while sweeping n_neighbors

# epochs stage
epochs_list = [50, 100, 200, 500, 1000, 2000]
epochs_n_neighbors = 15

# n_neighbors stage
n_neighbors_list = [5, 10, 15, 30, 50, 100, 200]
knn_list = [10, 30, 100]

# min_dist stage
min_dist_list = [0.0, 0.1, 0.25, 0.5, 0.8, 0.99]

# load data
def load_X():
    data = pd.read_parquet(input_path)
    cols = [c for c in data.columns if c != "event_id"]
    if not use_flags:
        cols = [c for c in cols if not c.startswith("timing_missing")]
    X = data[cols].to_numpy()
    if not np.isfinite(X).all():
        raise ValueError("input has nan or inf")
    print(f"{len(X)} events, {X.shape[1]} columns used (use_flags={use_flags})")
    return X


# umap run
def run_umap(X, n_neighbors, min_dist, init="spectral", seed=random_state, n_epochs=None):
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        metric=metric,
        init=init,
        random_state=seed,      
        n_epochs=n_epochs,      
        n_jobs=1,
    )
    return reducer.fit_transform(X)


def knn_indices(A, k):
    return NearestNeighbors(n_neighbors=k).fit(A).kneighbors(return_distance=False)

def knn_overlap(idx_A, idx_B, k):
    a, b = idx_A[:, :k], idx_B[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))

def score_embedding(X, Z, idx_X):
    """Metrics against the ORIGINAL space; comparable across all umap parameters."""
    out = {}
    idx_Z = knn_indices(Z, max(knn_list))
    for k in knn_list:
        out[f"trust_{k}"] = trustworthiness(X, Z, n_neighbors=k)
        out[f"knn_{k}"] = knn_overlap(idx_X, idx_Z, k)
    return out

def scatter_grid(embs, keys, title_fmt, fname):
    ncols = min(4, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)
    for ax, key in zip(axes.ravel(), keys):
        ax.scatter(embs[key][:, 0], embs[key][:, 1], s=2, alpha=0.6)
        ax.set_title(title_fmt.format(key))
        ax.set_xlabel("umap_x")
        ax.set_ylabel("umap_y")
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path / fname, dpi=150)

def metric_plots(df, xcol, fname, logx=False, extra=None):
    ncols = 3 if extra else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    for ax, key, title in zip(axes[:2], ["trust", "knn"], ["Trustworthiness", "kNN overlap with high D"]):
        for k in knn_list:
            ax.plot(df[xcol], df[f"{key}_{k}"], marker="o", label=f"k={k}")
        ax.set_title(title)
        ax.set_xlabel(xcol)
        ax.legend()
        ax.grid(alpha=0.3)
        if logx:
            ax.set_xscale("log")
    if extra:
        axes[2].plot(df[xcol], df[extra], marker="o")
        axes[2].set_title(extra)
        axes[2].set_xlabel(xcol)
        axes[2].grid(alpha=0.3)
        if logx:
            axes[2].set_xscale("log")
    fig.supylabel("score")
    fig.tight_layout()
    fig.savefig(output_path / fname, dpi=150)


'''
choosing n_epochs
'''
def stage_epochs(X):
    print("\n EPOCHS STUDY")
    idx_X = knn_indices(X, max(knn_list))
    rows, embs = [], {}
    for e in epochs_list:
        Z = run_umap(X, epochs_n_neighbors, min_dist_base, n_epochs=e)
        embs[e] = Z
        r = {"n_epochs": e}
        r.update(score_embedding(X, Z, idx_X))
        rows.append(r)
        print(f"epochs {e:>5}: trust_30={r['trust_30']:.4f} knn_30={r['knn_30']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(output_path / "epochs_summary.csv", index=False)
    metric_plots(df, "n_epochs", "epochs_metrics.png", logx=True)
    scatter_grid(embs, epochs_list, "n_epochs={}", "epochs_embeddings.png")


'''
choosing n_neighbors  (the umap analogue of perplexity)
'''
def stage_n_neighbors(X):
    print("\n N_NEIGHBORS STUDY")
    idx_X = knn_indices(X, max(knn_list))
    rows, embs = [], {}
    nns = [n for n in n_neighbors_list if n < len(X)]
    for n in nns:
        Z = run_umap(X, n, min_dist_base, n_epochs=n_epochs_final)
        embs[n] = Z
        r = {"n_neighbors": n}
        r.update(score_embedding(X, Z, idx_X))
        rows.append(r)
        print(f"n_neighbors {n:>3}: trust_30={r['trust_30']:.4f} knn_30={r['knn_30']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(output_path / "n_neighbors_summary.csv", index=False)
    metric_plots(df, "n_neighbors", "n_neighbors_metrics.png")
    scatter_grid(embs, nns, "n_neighbors={}", "n_neighbors_embeddings.png")


'''
choosing min_dist
'''
def stage_min_dist(X):
    print("\n MIN_DIST STUDY")
    idx_X = knn_indices(X, max(knn_list))
    rows, embs = [], {}
    for md in min_dist_list:
        Z = run_umap(X, n_neighbors_final, md, n_epochs=n_epochs_final)
        embs[md] = Z
        r = {"min_dist": md}
        r.update(score_embedding(X, Z, idx_X))
        rows.append(r)
        print(f"min_dist {md:>4}: trust_30={r['trust_30']:.4f} knn_30={r['knn_30']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(output_path / "min_dist_summary.csv", index=False)
    metric_plots(df, "min_dist", "min_dist_metrics.png")
    scatter_grid(embs, min_dist_list, "min_dist={}", "min_dist_embeddings.png")

if __name__ == "__main__":
    output_path.mkdir(parents=True, exist_ok=True)
    X = load_X()
    if "epochs" in run_stages:
        stage_epochs(X)
    if "n_neighbors" in run_stages:
        stage_n_neighbors(X)
    if "min_dist" in run_stages:
        stage_min_dist(X)
    plt.show()
