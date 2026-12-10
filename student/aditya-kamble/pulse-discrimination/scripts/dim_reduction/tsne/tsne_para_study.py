import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

import io
import contextlib
import re

from config.paths import DATA_DIR, RESULTS_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

# paths
input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"scaled_features_{voltage}V_{data_type}.parquet"
output_path = RESULTS_DIR / f"{data_type}" / f"{voltage}V/tsne/para_study"
output_path.mkdir(parents=True, exist_ok=True)
use_flags = True  

# run_stages = {"convergence", "perplexity"} convergence then perplexity
run_stages = {"convergence"}
# run_stages = {"perplexity"}

# parameters that are constant in this study
early_exaggeration = 12.0
learning_rate = "auto"
random_state = 42
metric = "euclidean"

# convergence study parameters
conv_perplexities = [10, 30, 50]
conv_max_iter = 3000                         

# perplexity state parameters
perplexities = [5, 10, 20, 30, 50, 75, 100]
max_iter = 2000                              # REMEMBER TO CHANGE THIS
knn_list = [10, 30, 100]

# clustering only to compute silhouette score
n_clusters = 5                              # THIS IS A BIGG ASSUMPTION
def cluster(Z):
    """Return integer labels for a 2D embedding"""
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(Z)


# load data
def load_X():
    data = pd.read_parquet(input_path)
    cols = [c for c in data.columns if c != "event_id"]
    if not use_flags:
        cols = [c for c in cols if not c.startswith("timing_missing")]
    X = data[cols].to_numpy()
    if not np.isfinite(X).all():
        raise ValueError("input has nan or inf; run scaled_features_BC_50V.py first")
    print(f"{len(X)} events and {len(cols) - 2} features")
    return X

# tsne run
def run_tsne(X, perplexity, init="pca", max_iter=max_iter, verbose=False, early_stop=True, seed=random_state):
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        early_exaggeration=early_exaggeration,
        learning_rate=learning_rate,
        init=init,
        random_state=seed,      
        n_jobs=-1,
        metric=metric,
        max_iter=max_iter,
        verbose=2 if verbose else 0,
        n_iter_without_progress=300 if early_stop else max_iter,
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Z = tsne.fit_transform(X)
    return Z, tsne, buf.getvalue()


def parse_kl_curve(log):
    """Pull (iteration, error) pairs out of sklearn's verbose=2 output."""
    pairs = re.findall(r"Iteration (\d+): error = ([0-9.eE+-]+)", log)
    return np.array([(int(i), float(e)) for i, e in pairs])

def knn_indices(A, k):
    return NearestNeighbors(n_neighbors=k).fit(A).kneighbors(return_distance=False)

def knn_overlap(idx_X, idx_Z, k):
    a, b = idx_X[:, :k], idx_Z[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))

def score_embedding(X, Z, idx_X):
    """Metrics that do not depend on the perplexity specific target distribution"""
    out = {}
    idx_Z = knn_indices(Z, max(knn_list))
    for k in knn_list:
        out[f"trust_{k}"] = trustworthiness(X, Z, n_neighbors=k)
        out[f"knn_{k}"] = knn_overlap(idx_X, idx_Z, k)
    return out

def silhouette_highD(X, labels):
    """Silhouette of the 2D cluster labels measured in the ORIGINAL feature space"""
    m = labels >= 0
    if m.sum() < 2 or len(np.unique(labels[m])) < 2:
        return np.nan
    return float(silhouette_score(X[m], labels[m]))

def get_embedding(X, **kw):
    Z, tsne, _ = run_tsne(X, **kw)
    return Z, tsne.kl_divergence_, tsne.n_iter_, tsne.learning_rate_

'''
finding max_iter
'''
def stage_convergence(X):
    print("\n CONVERGENCE STUDY")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12,5))
    rows = []
    for p in conv_perplexities:
        _, tsne, log = run_tsne(X, p, max_iter=conv_max_iter, verbose=True, early_stop=False)
        c = parse_kl_curve(log)
        ex, post = c[c[:, 0] <= 250], c[c[:, 0] >= 250]
        a1.plot(ex[:, 0], ex[:, 1], marker="o", ms=3, label=f"perp {p}")
        a2.plot(post[:, 0], post[:, 1], marker="o", ms=3, label=f"perp {p}")

        final = post[-1, 1]
        # relative change over the last 500 iterations
        ref = post[post[:, 0] <= post[-1, 0] - 500]
        rel = (ref[-1, 1] - final) / ref[-1, 1] if len(ref) else np.nan
        rows.append({
            "perplexity": p, "n_iter_": tsne.n_iter_, "final_kl": tsne.kl_divergence_,
            "kl_at_300": post[post[:, 0] >= 300][0, 1],
            "rel_drop_last_500_iters": rel, "learning_rate_": tsne.learning_rate_,
        })
        print(f"perp {p:>3}: final KL={tsne.kl_divergence_:.4f}, "
              f"drop over last 500 iters={100 * rel:.3f}%")

    a1.set_title("Early-exaggeration phase")
    a2.set_title("Main phase (after 250 iterations)")
    for a in (a1, a2):
        a.set_xlabel("iteration")
        a.set_ylabel("KL")
        a.legend()
        a.grid(alpha=0.3)
    a1.axvline(250, color="k", ls="--", lw=0.8)
    a2.axvline(250, color="k", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(output_path / "convergence.png", dpi=150)
    pd.DataFrame(rows).to_csv(output_path / "convergence_summary.csv", index=False)

'''
choosing perplexity
'''
def stage_perplexity(X):
    print("\n PERPLEXITY STUDY")
    perps = [p for p in perplexities if p < len(X)]
    idx_X = knn_indices(X, max(knn_list))
    rows, embs, labs = [], {}, {}
    for p in perps:
        Z, kl, n_iter, lr = get_embedding(X, perplexity=p, max_iter=max_iter)
        lab = cluster(Z)
        embs[p], labs[p] = Z, lab
        r = {"perplexity": p, "kl": kl, "n_iter_": n_iter, "learning_rate_": lr,
             "silhouette_highD": silhouette_highD(X, lab)}
        r.update(score_embedding(X, Z, idx_X))
        rows.append(r)
        print(f"perp {p:>3}: KL={kl:.3f} trust_30={r['trust_30']:.4f} "
              f"knn_30={r['knn_30']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(output_path / "perplexity_summary.csv", index=False)

    # plot metrics
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in zip(axes[:2], ["trust", "knn"], ["Trustworthiness", "kNN overlap with high D"]):
        for k in knn_list:
            ax.plot(df["perplexity"], df[f"{key}_{k}"], marker="o", label=f"k={k}")
        ax.set_title(title)
        ax.set_xlabel("perplexity")
        # ax.set_ylabel("score")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[2].plot(df["perplexity"], df["silhouette_highD"], marker="o")
    axes[2].set_title("Silhouette of 2D clusters in original space")
    axes[2].set_xlabel("perplexity")
    axes[2].grid(alpha=0.3)
    fig.supylabel("score")
    fig.tight_layout()
    fig.savefig(output_path / "perplexity_metrics.png", dpi=150)

    # embeddings
    ncols = min(4, len(perps))
    nrows = int(np.ceil(len(perps) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)
    for ax, p in zip(axes.ravel(), perps):
        ax.scatter(embs[p][:, 0], embs[p][:, 1], c=labs[p], s=2, alpha=0.6, cmap="tab10")
        ax.set_title(f"perplexity={p}")
        ax.set_xlabel("tsne_x")
        ax.set_ylabel("tsne_y")
    for ax in axes.ravel()[len(perps):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path / "perplexity_embeddings.png", dpi=150)

if __name__ == "__main__":
    X = load_X()
    if "convergence" in run_stages:
        stage_convergence(X)
    if "perplexity" in run_stages:
        stage_perplexity(X)
    plt.show()
