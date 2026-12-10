import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.neighbors import NearestNeighbors

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn"  # data type: real or syn
voltage = 50      # voltage: 0V, 50V, 100V

# paths
input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V/umapkd/para_study"
output_path.mkdir(parents=True, exist_ok=True)

use_flags = True

# target dimensions
dims_list = [4, 8, 12, 16, 20]

# run_stages = {"epochs", "n_neighbors", "min_dist"}
# run_stages = {"epochs"}
# run_stages = {"n_neighbors"}
run_stages = {"min_dist"}

# parameters that are constant in this study
metric = "euclidean"
random_state = 42

# values carried from one stage to the next, PER DIMENSION (UPDATE after each stage)
final = {d: dict(n_epochs=1000, n_neighbors=30, min_dist=0.0) for d in dims_list}

# for if diff in each dim
# final[8]["n_neighbors"] = 50
# final[12]["n_neighbors"] = 100
# final[16]["n_neighbors"] = 50
min_dist_base = 0.0 

# epochs stage
epochs_list = [50, 100, 200, 500, 1000, 2000]
epochs_n_neighbors = 15

# n_neighbors stage
n_neighbors_list = [5, 10, 15, 30, 50, 100, 200]
knn_list = [10, 30, 100]
focus_k = 30   

# min_dist stage
min_dist_list = [0.0, 0.1]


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
def run_umap(X, n_components, n_neighbors, min_dist, n_epochs=None, init="spectral", seed=random_state):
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


# metrics (computed against the ORIGINAL space)
def knn_indices(A, k):
    return NearestNeighbors(n_neighbors=k).fit(A).kneighbors(return_distance=False)


def knn_overlap(idx_A, idx_B, k):
    a, b = idx_A[:, :k], idx_B[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def rank_matrix(X, chunk=2000):
    """ranks[i, j] = rank of point j among the neighbours of i in the ORIGINAL space (1 = nearest).
    Computed once per run. Memory: n*n*4 bytes (e.g. n=20k -> 1.6 GB)."""
    n = len(X)
    ranks = np.empty((n, n), dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = pairwise_distances(X[s:e], X, squared=True)
        d[np.arange(e - s), np.arange(s, e)] = np.inf          # self goes last
        order = np.argsort(d, axis=1)
        ranks[s:e][np.arange(e - s)[:, None], order] = np.arange(1, n + 1, dtype=np.int32)
    return ranks


def trustworthiness_fast(ranks_X, idx_Z, k):
    n = ranks_X.shape[0]
    r = ranks_X[np.arange(n)[:, None], idx_Z[:, :k]] - k
    t = r[r > 0].sum(dtype=np.float64)
    return 1.0 - t * 2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0))


def score_embedding(ranks_X, idx_X, Z):
    out = {}
    idx_Z = knn_indices(Z, max(knn_list))
    for k in knn_list:
        out[f"trust_{k}"] = trustworthiness_fast(ranks_X, idx_Z, k)
        out[f"knn_{k}"] = knn_overlap(idx_X, idx_Z, k)
    return out


# no scatter plots in >3d, only metric curves
def metric_plots(df, xcol, fname, logx=False):
    fig, axes = plt.subplots(2, len(knn_list), figsize=(4.5 * len(knn_list), 7), squeeze=False)
    for row, (key, label) in enumerate([("trust", "Trustworthiness"), ("knn", "kNN overlap")]):
        for col, k in enumerate(knn_list):
            ax = axes[row, col]
            for d, g in df.groupby("n_components"):
                ax.plot(g[xcol], g[f"{key}_{k}"], marker="o", label=f"{d}D")
            ax.set_title(f"{label} (k={k})")
            ax.set_xlabel(xcol)
            ax.grid(alpha=0.3)
            if logx:
                ax.set_xscale("log")
            if row == 0 and col == 0:
                ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / fname, dpi=150)


# generic sweep: loops over dims and over the values of ONE parameter

def sweep(X, ranks_X, idx_X, name, values, kwargs_fn, logx=False):
    rows = []
    for d in dims_list:
        for v in values:
            Z = run_umap(X, d, **kwargs_fn(d, v))
            r = {"n_components": d, name: v}
            r.update(score_embedding(ranks_X, idx_X, Z))
            rows.append(r)
            print(f"{d:>2}D {name}={v:<6}: trust_{focus_k}={r[f'trust_{focus_k}']:.4f} "
                  f"knn_{focus_k}={r[f'knn_{focus_k}']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(output_path / f"{name}_summary.csv", index=False)
    metric_plots(df, name, f"{name}_metrics.png", logx=logx)

    # hint only: best value per dimension by trust_focus_k (check the plots before accepting it)
    best = df.loc[df.groupby("n_components")[f"trust_{focus_k}"].idxmax(),
                  ["n_components", name, f"trust_{focus_k}", f"knn_{focus_k}"]]
    print(f"\nbest {name} per dimension (by trust_{focus_k}):\n{best.to_string(index=False)}\n")
    return df


'''
choosing n_epochs
'''
def stage_epochs(X, ranks_X, idx_X):
    print("\n EPOCHS STUDY")
    sweep(X, ranks_X, idx_X, "n_epochs", epochs_list,
          lambda d, v: dict(n_neighbors=epochs_n_neighbors, min_dist=min_dist_base, n_epochs=v),
          logx=True)


'''
choosing n_neighbors
'''
def stage_n_neighbors(X, ranks_X, idx_X):
    print("\n N_NEIGHBORS STUDY")
    nns = [n for n in n_neighbors_list if n < len(X)]
    sweep(X, ranks_X, idx_X, "n_neighbors", nns,
          lambda d, v: dict(n_neighbors=v, min_dist=min_dist_base, n_epochs=final[d]["n_epochs"]))


'''
choosing min_dist
'''
def stage_min_dist(X, ranks_X, idx_X):
    print("\n MIN_DIST STUDY")
    sweep(X, ranks_X, idx_X, "min_dist", min_dist_list,
          lambda d, v: dict(n_neighbors=final[d]["n_neighbors"], min_dist=v, n_epochs=final[d]["n_epochs"]))


if __name__ == "__main__":
    output_path.mkdir(parents=True, exist_ok=True)
    X = load_X()
    if max(knn_list) >= len(X):
        raise ValueError("max(knn_list) must be smaller than the number of samples")

    idx_X = knn_indices(X, max(knn_list))
    ranks_X = rank_matrix(X)

    if "epochs" in run_stages:
        stage_epochs(X, ranks_X, idx_X)
    if "n_neighbors" in run_stages:
        stage_n_neighbors(X, ranks_X, idx_X)
    if "min_dist" in run_stages:
        stage_min_dist(X, ranks_X, idx_X)
    plt.show()
