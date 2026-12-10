import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from config.paths import DATA_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

input_path = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V" / f"extracted_features_{voltage}V_{data_type}.parquet"

output_dir = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / f"scaled_features_{voltage}V_{data_type}.parquet"

channels = ("B", "C")
feature_names = (
    "pre_sd", "post_sd", "max_time", "min_time", "peak", "max_tail",
    "rise_time", "fall_time", "fw10m", "fwhm", "fw90m",
)
timing_features = ("rise_time", "fall_time", "fw10m", "fwhm", "fw90m")

feature_columns = [f"{name}_{ch}" for ch in channels for name in feature_names] + ["peak_time_sd"]
flag_columns = [f"timing_missing_{ch}" for ch in channels]

df = pd.read_parquet(input_path)

missing = {"event_id", "extract_ok", *feature_columns} - set(df.columns)
if missing:
    raise ValueError(f"{input_path} is missing columns: {sorted(missing)}")

# load
n_total = len(df)
data = df[df["extract_ok"].astype(bool)].reset_index(drop=True)
print(f"kept {len(data)} of {n_total} events (extract_ok=True)")
if data.empty:
    raise ValueError("no rows with extract_ok=True")
if not data["event_id"].is_unique:
    raise ValueError("event_id is not unique in the input data")

features = data[feature_columns].replace([np.inf, -np.inf], np.nan)
all_nan = features.columns[features.isna().all()].tolist()
if all_nan:
    raise ValueError(f"entirely missing features: {all_nan}")

# flag events with missing timing features before filling them
flags = pd.DataFrame(
    {
        f"timing_missing_{ch}": features[[f"{name}_{ch}" for name in timing_features]].isna().any(axis=1).astype(float)
        for ch in channels
    }
)
print("Events with missing timing features:", flags.sum().astype(int).to_dict())
n_missing = features.isna().sum()
print("Missing values in column:")
print(n_missing[n_missing > 0].to_string())

# fill missing values with median of each column
features = features.fillna(features.median())

# robust scaling and hen arcsinh to stop extreme pulses dominating the scaling
iqr = features.quantile(0.75) - features.quantile(0.25)
if (iqr == 0).any():
    raise ValueError(f"Warning: zero iqr in {iqr.index[iqr == 0].tolist()} -> scaling is not meaningful for these")
scaled = np.arcsinh(RobustScaler().fit_transform(features))
scaled = pd.DataFrame(scaled, columns=features.columns)


result = pd.concat([data[["event_id"]], scaled, flags], axis=1)
if result[feature_columns + flag_columns].isna().any().any():
    raise ValueError("NaN values in the output data")

result.to_parquet(output_path, index=False, compression="zstd")

print(f"Wrote {len(result)} events to {output_path}")
print(f"ML input features: {len(feature_columns)} features + {len(flag_columns)} flags")
