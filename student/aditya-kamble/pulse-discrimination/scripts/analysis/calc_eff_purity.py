from pathlib import Path
import shutil

import pandas as pd

from config.paths import DATA_DIR, RESULTS_DIR, ANALYSIS_DIR

voltage = 50 # voltgae: 0V, 50V, 100V

ref_csv_file = DATA_DIR / f"syn_data/syn_{voltage}V_labels.csv"
out_csv_file = ANALYSIS_DIR / f"{voltage}V/syn_{voltage}V_eff_purity.csv"

'''
Add all parquet outputs
format: "method_name": ("source_path", "cluster_col_name")
'''
fin_results = {}
FIN_DIR = ANALYSIS_DIR / f"{voltage}V" / "final_results"
FIN_DIR.mkdir(parents=True, exist_ok=True)

# add the k dim umap stuff
for dim in (4, 8, 12, 16, 20):
    for method in ("dbscan", "hdbscan"):

        method_name = f"umap{dim}d_{method}"
        filename = f"{method}{dim}d_{voltage}V_syn.parquet"

        source_path = RESULTS_DIR / f"syn/{voltage}V" / f"umapkd/{method}" / filename

        fin_results[method_name] = (source_path, f"{method}_label")

# add rest of the files
fin_results.update({
    
    "tsne2d_dbscan": (
        RESULTS_DIR / f"syn/{voltage}V" / f"tsne/dbscan/dbscan_{voltage}V_syn.parquet", 
        "dbscan_label"
        ),

    "tsne2d_hdbscan": (
        RESULTS_DIR / f"syn/{voltage}V" / f"tsne/hdbscan/hdbscan_{voltage}V_syn.parquet", 
        "hdbscan_label"
        ),

    "umap2d_dbscan": (
        RESULTS_DIR / f"syn/{voltage}V" / f"umap2d/dbscan/dbscan_{voltage}V_syn.parquet", 
        "dbscan_label"
        ),

    "umap2d_hdbscan": (
        RESULTS_DIR / f"syn/{voltage}V" / f"umap2d/hdbscan/hdbscan_{voltage}V_syn.parquet", 
        "hdbscan_label"
        ),

    "dbscan_direct": (
        RESULTS_DIR / f"syn/{voltage}V" / f"dbscan_direct/dbscan_{voltage}V_syn.parquet",
        "dbscan_label"
    ),

    "hdbscan_direct": (
        RESULTS_DIR / f"syn/{voltage}V" / f"hdbscan_direct/hdbscan_{voltage}V_syn.parquet",
        "hdbscan_label"
    ),
})

# copy all results to a single directory
for method_name, (source_path, cluster_col_name) in fin_results.items():

    source_path = Path(source_path)

    if not source_path.exists():
        raise FileNotFoundError(f"{source_path} does not exist")

    destination = FIN_DIR / f"{method_name}.parquet"

    if source_path.resolve() != destination.resolve():
        shutil.copy2(source_path, destination)

    print(f"Copied: {destination.name}")

# Read reference csv
labels_df = pd.read_csv(
    ref_csv_file,
    usecols=["event_id", "label"]
)

if labels_df["event_id"].duplicated().any():
    raise ValueError("Duplicate event_id in label CSV.")

labels_df["label"] = (
    labels_df["label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

total_good = (labels_df["label"] == "good").sum()


# analyse parquet file and compute efficiency and purity
results = []

for method_name, (source_path, cluster_col_name) in fin_results.items():

    parquet_file = FIN_DIR / f"{method_name}.parquet"

    df = pd.read_parquet(parquet_file)

    required_columns = {"event_id", cluster_col_name}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{method_name}: Missing columns "
            f"{required_columns - set(df.columns)}"
        )

    if df["event_id"].duplicated().any():
        raise ValueError(f"{method_name}: Duplicate event_id found.")

    total_datapoints = len(df)

    # Identify noise points (label = -1)
    noise_mask = (
        df[cluster_col_name].isna() |
        (df[cluster_col_name] == -1)
    )

    noise_count = noise_mask.sum()

    clustered_df = df.loc[~noise_mask].copy()

    total_clusters = clustered_df[cluster_col_name].nunique()


    # Find largest cluster
    if clustered_df.empty:

        largest_cluster_size = 0
        good_in_largest = 0
        efficiency = 0.0
        purity = 0.0

    else:

        cluster_sizes = clustered_df[cluster_col_name].value_counts()

        largest_cluster_id = cluster_sizes.idxmax()

        largest_cluster = clustered_df[
            clustered_df[cluster_col_name] == largest_cluster_id
        ]

        largest_cluster_size = len(largest_cluster)


        # Compare event_ids with original labels
        largest_with_labels = largest_cluster.merge(
            labels_df,
            on="event_id",
            how="left",
            validate="one_to_one"
        )

        if largest_with_labels["label"].isna().any():
            raise ValueError(
                f"{method_name}: Event IDs missing from label CSV."
            )

        good_in_largest = (
            largest_with_labels["label"] == "good"
        ).sum()


        # Efficiency and purity
        efficiency = (
            good_in_largest / total_good * 100
            if total_good > 0 else 0.0
        )

        purity = (
            good_in_largest / largest_cluster_size * 100
            if largest_cluster_size > 0 else 0.0
        )

    # Store results
    results.append({
        "method_name": method_name,
        "total_datapoints": total_datapoints,
        "total_clusters": total_clusters,
        "noise": noise_count,
        "biggest_cluster_size": largest_cluster_size,
        "efficiency (%)": efficiency,
        "purity (%)": purity
    })



results_df = pd.DataFrame(results)

results_df.to_csv(out_csv_file, index=False)

# print(results_df.to_string(index=False))

print(f"\nResults saved to: {out_csv_file}")