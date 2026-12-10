# Pulse Discrimination in Low Threshold Detectors

This repository contains the Python scripts used for my pulse-discrimination project. The aim is to select good pulses from the Sapphire detector data and compare t-SNE, UMAP, DBSCAN and HDBSCAN.

The example workflow below uses the **50 V synthetic dataset**. The scripts can be used for other voltages or real data by changing the settings in the relevant files and providing the matching input data.

## Project folders

```text
pulse-discrimination/
├── README.md
├── config/
│   └── paths.py
├── data/
│   ├── real_data/
│   │   └── real_50V.root
│   └── syn_data/
│       └── rep_50V.csv
└── scripts/
    ├── analysis/
    ├── clustering/
    │   ├── dbscan/
    │   └── hdbscan/
    ├── data_gen/
    ├── dim_reduction/
    │   ├── tsne/
    │   ├── umap2d/
    │   └── umapkd/
    └── preprocessing/
```

`config/paths.py` sets the location of the data folder. Check that it points to the `data` folder in this project before running anything.

## Before starting

The scripts are set up to use synthetic data at 50 V. In the relevant Python files, check that the settings are:

```python
data_type = "syn"
voltage = 50
```

The data-generation script only needs the voltage setting. Keep it at `50` for this example.

Run all commands from the **pulse-discrimination project folder**, the folder that contains `config/` and `scripts/`. For example:

```bash
cd ~/path/to/pulse-discrimination
```

Use `python -m` followed by the module name. Do not add `.py` at the end of the command. For example:

```bash
python -m scripts.data_gen.make_syn
```

You need Python, ROOT/PyROOT and the Python packages used by the scripts, including NumPy, pandas, Uproot, PyArrow, scikit-learn, umap-learn, hdbscan and Matplotlib.

## Running the analysis

Run the steps below in order. Later steps use files made by the earlier ones. The parameter-study scripts need to be run more than once because each run is used to check a different setting.

### 1. Make the synthetic data

Check that `voltage = 50` in `scripts/data_gen/make_syn.py`, then run:

```bash
python -m scripts.data_gen.make_syn
```

This uses `data/real_data/real_50V.root` and `data/syn_data/rep_50V.csv` to make the synthetic ROOT file and its label CSV in `data/syn_data/`.

### 2. Extract the features

In `scripts/preprocessing/extract_features_BC.py`, set `data_type = "syn"` and `voltage = 50`. Then run:

```bash
python -m scripts.preprocessing.extract_features_BC
```

This extracts the 23 features from Sapphire channels B and C and saves them as a Parquet file.

### 3. Scale the features

Check the `data_type` and `voltage` settings in `scripts/preprocessing/scaled_features_BC.py`, then run:

```bash
python -m scripts.preprocessing.scaled_features_BC
```

The scaled feature file is used in the dimensionality-reduction and clustering steps.

### 4. Run t-SNE

The t-SNE parameter study has two parts. In `scripts/dim_reduction/tsne/tsne_para_study.py`, select the convergence study and run:

```bash
python -m scripts.dim_reduction.tsne.tsne_para_study
```

Then select the perplexity study in the same file and run the command again:

```bash
python -m scripts.dim_reduction.tsne.tsne_para_study
```

Check the plots and summary files from both runs. Use the selected settings in `scripts/dim_reduction/tsne/tsne2d.py`, then make the final 2D embedding:

```bash
python -m scripts.dim_reduction.tsne.tsne2d
```

### 5. Run UMAP in 2D

The UMAP 2D parameter study has three parts: `n_neighbors`, `min_dist` and the number of epochs. Select one study at a time in `scripts/dim_reduction/umap2d/umap2d_para_study.py` and run:

```bash
python -m scripts.dim_reduction.umap2d.umap2d_para_study
```

Run it once for each of the three settings. Check the plots and summary files after each run, and use the selected value when setting up the next study. When all three are complete, put the final settings in `scripts/dim_reduction/umap2d/umap2d.py` and run:

```bash
python -m scripts.dim_reduction.umap2d.umap2d
```

### 6. Run higher-dimensional UMAP

Do the same for `umapkd`. In `scripts/dim_reduction/umapkd/umapkd_para_study.py`, run the parameter study for `n_neighbors`, `min_dist` and the number of epochs, one at a time:

```bash
python -m scripts.dim_reduction.umapkd.umapkd_para_study
```

Check the output after each run and use the selected settings for the next study. When the parameter studies are finished, enter the final settings in `scripts/dim_reduction/umapkd/umapkd.py` and run:

```bash
python -m scripts.dim_reduction.umapkd.umapkd
```

This makes the UMAP embeddings in the dimensions set in that script.

### 7. Run DBSCAN

DBSCAN can be run on a 2D embedding, the higher-dimensional UMAP data, or the original scaled features.

**For 2D:** First choose t-SNE or UMAP as the input in `scripts/clustering/dbscan/find_opt_dbs.py`. Run the parameter search:

```bash
python -m scripts.clustering.dbscan.find_opt_dbs
```

Check the output and put the chosen parameters in `scripts/clustering/dbscan/dbscan.py`. Then run:

```bash
python -m scripts.clustering.dbscan.dbscan
```

**For higher-dimensional UMAP:** Run the parameter search:

```bash
python -m scripts.clustering.dbscan.find_opt_dbskd
```

Put the chosen parameters in `scripts/clustering/dbscan/dbscankd.py`, then run:

```bash
python -m scripts.clustering.dbscan.dbscankd
```

**For the original scaled features:** Run the direct parameter search:

```bash
python -m scripts.clustering.dbscan.find_opt_dbs_direct
```

Put the chosen parameters in `scripts/clustering/dbscan/dbscan_direct.py`, then run:

```bash
python -m scripts.clustering.dbscan.dbscan_direct
```

### 8. Run HDBSCAN

Follow the same process for HDBSCAN.

**For 2D:** Choose t-SNE or UMAP as the input in `scripts/clustering/hdbscan/find_opt_hdbs.py`, then run:

```bash
python -m scripts.clustering.hdbscan.find_opt_hdbs
```

Put the selected settings in `scripts/clustering/hdbscan/hdbscan2d.py`, then run:

```bash
python -m scripts.clustering.hdbscan.hdbscan2d
```

**For higher-dimensional UMAP:** Run:

```bash
python -m scripts.clustering.hdbscan.find_opt_hdbskd
```

Put the selected settings in `scripts/clustering/hdbscan/hdbscankd.py`, then run:

```bash
python -m scripts.clustering.hdbscan.hdbscankd
```

**For the original scaled features:** Run the direct parameter search:

```bash
python -m scripts.clustering.hdbscan.find_opt_hdbs_direct
```

Put the selected settings in `scripts/clustering/hdbscan/hdbscan_direct.py`, then run:

```bash
python -m scripts.clustering.hdbscan.hdbscan_direct
```

### 9. Calculate efficiency and purity

After the clustering runs are complete, run:

```bash
python -m scripts.analysis.calc_eff_purity
```

This compares the cluster results with the synthetic labels and writes the efficiency and purity results to CSV files.

### 10. Plot the UMAP dimension study

Once the UMAP and clustering results are ready, run:

```bash
python -m scripts.analysis.umap_dim_study
```

This makes the plot showing efficiency and purity against UMAP dimension.

# Remember

- Run commands from the project folder, not from inside `scripts/`.
- Run the steps in order. If an input file is missing, check that the earlier step finished and created it.
- After each parameter search, look at its plots and summary files and copy the chosen settings into the corresponding final script before running it.
- For 2D clustering, use the same input choice (t-SNE or UMAP) in both the parameter-search script and the final clustering script.
- For this example, keep the data type as `syn` and the voltage as `50` in the relevant scripts.
- The supplied ROOT data are for 50 V. To run another voltage, you will need the corresponding input data and must change the voltage setting in the relevant scripts.
