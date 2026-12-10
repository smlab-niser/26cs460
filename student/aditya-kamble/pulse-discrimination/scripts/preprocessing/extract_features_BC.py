import math
import numpy as np
import pandas as pd

import uproot

import warnings
import re

from config.paths import DATA_DIR

data_type = "syn" # specify data type: real or syn
voltage = 50  # specify voltage: 0V, 50V, 100V

ROOT_input = DATA_DIR / f"{data_type}_data" / f"{data_type}_{voltage}V.root"
output_dir = DATA_DIR / f"{data_type}_data_proc" / f"{voltage}V"
output_dir.mkdir(parents=True, exist_ok=True)

output = output_dir / f"extracted_features_{voltage}V_{data_type}.parquet"

# parameters for calibration and feature extraction
sampling_len_ns = 1008.0  # in ns
sampling_len_us = sampling_len_ns / 1000.0  # in mus

pre_pulse_t = 500.0 # in mus
post_pulse_t = 256.0 # in mus

channels = ("B", "C")
trace_key = re.compile(r"trace([BC])_(\d+)")

feature_names = (
    "pre_sd", "post_sd", "max_time", "min_time", "peak", "max_tail",
    "rise_time", "fall_time", "fw10m", "fwhm", "fw90m",
)
feature_columns = [f"{name}_{ch}" for ch in channels for name in feature_names]


# crossing time
def crossing_time(times_us, waveform, level, peak_index, rising):
    if rising:
        candidates = np.flatnonzero(
            (waveform[:peak_index] <= level) & (waveform[1:peak_index + 1] > level)
        )
        if candidates.size == 0:
            return np.nan
        i = int(candidates[-1])
    else:
        candidates = np.flatnonzero(
            (waveform[peak_index:-1] >= level) & (waveform[peak_index + 1:] < level)
        )
        if candidates.size == 0:
            return np.nan
        i = int(peak_index + candidates[0])

    y0, y1 = waveform[i], waveform[i + 1]
    if y1 == y0:
        return float(times_us[i])
    fraction = (level - y0) / (y1 - y0)
    return float(times_us[i] + fraction * (times_us[i + 1] - times_us[i]))


# extract channel features
def extract_channel_features(raw_samples):
    raw_samples = np.asarray(raw_samples, dtype=np.float64)
    if raw_samples.ndim != 1 or raw_samples.size < 2:
        raise ValueError("raw_samples must be a 1D array with at least 2 elements")
    if not np.all(np.isfinite(raw_samples)):
        raise ValueError("raw_samples must contain only finite values")

    times_us = np.arange(raw_samples.size, dtype=np.float64) * sampling_len_us
    pre_count = min(raw_samples.size, math.ceil(pre_pulse_t / sampling_len_us))
    post_count = min(raw_samples.size, math.ceil(post_pulse_t / sampling_len_us))

    baseline = float(np.median(raw_samples[:pre_count]))
    waveform = raw_samples - baseline

    peak_index = int(np.argmax(waveform))
    min_index = int(np.argmin(waveform))
    peak = float(waveform[peak_index])

    features = {
        "pre_sd": float(np.std(waveform[:pre_count])),
        "post_sd": float(np.std(waveform[-post_count:])),
        "max_time": float(times_us[peak_index]),
        "min_time": float(times_us[min_index]),
        "peak": peak,
        "max_tail": float(np.max(waveform[-post_count:])),
    }

    if peak <= 0.0:
        features.update(
            rise_time=np.nan,
            fall_time=np.nan,
            fw10m=np.nan,
            fwhm=np.nan,
            fw90m=np.nan
        )
        return features, features["max_time"]

    crossings = {}
    for percentage in (10, 50, 90):
        level = peak * percentage / 100.0
        crossings[percentage, "rise"] = crossing_time(times_us, waveform, level, peak_index, rising=True)
        crossings[percentage, "fall"] = crossing_time(times_us, waveform, level, peak_index, rising=False)

    rise10 = crossings[(10, "rise")]
    rise50 = crossings[(50, "rise")]
    rise90 = crossings[(90, "rise")]
    fall10 = crossings[(10, "fall")]
    fall50 = crossings[(50, "fall")]
    fall90 = crossings[(90, "fall")]

    features.update(
        rise_time = rise90 - rise10 if np.isfinite(rise90-rise10) else np.nan,
        fall_time = fall10 - fall90 if np.isfinite(fall10-fall90) else np.nan,
        fw10m = fall10 - rise10 if np.isfinite(fall10-rise10) else np.nan,
        fwhm = fall50 - rise50 if np.isfinite(fall50-rise50) else np.nan,
        fw90m = fall90 - rise90 if np.isfinite(fall90-rise90) else np.nan
    )
    return features, features["max_time"]

# load ROOT file
def load_events_graph(root_file):
    events = {}
    for key, classname in root_file.classnames().items():
        if classname != "TGraph":
            continue
        match = trace_key.fullmatch(key.split(";")[0])
        if match is None:
            continue
        channel, event_id = match.groups()
        if channel in channels:
            events.setdefault(int(event_id), {})[channel] = key

    if not events:
        raise ValueError("No traceB_<event> or traceC_<event> TGraph found")

    complete_events = {e: g for e, g in events.items() if all(c in g for c in channels)}
    n_dropped = len(events) - len(complete_events)
    if n_dropped:    
        warnings.warn(f"Dropped {n_dropped} events with missing channel B or C")
    if not complete_events:
        raise ValueError("No event has both channel B and C")
    return complete_events

# check trace
def check_trace(x_values, y_values):
    if len(y_values) == 0:
        raise ValueError("empty trace")
    if len(x_values) != len(y_values):
        raise ValueError("x/y sample counts differ")
    # if len(x_values) > 1 and not np.allclose(np.diff(x_values), sampling_len_us, rtol=1e-3):
        # raise ValueError("time axis doesnt match with sampling length")


# extract features from events
def extract_file(root_path, output_path):
    rows = []
    n_failed = 0

    with uproot.open(root_path) as root_file:
        events = load_events_graph(root_file)

        for event_id in sorted(events):
            row = {"event_id": event_id}
            peak_times = {}
            errors = []

            for channel in channels:
                try:
                    x_values, y_values = root_file[events[event_id][channel]].values()
                    check_trace(x_values, y_values)
                    features, peak_time = extract_channel_features(y_values)
                except ValueError as err:
                    errors.append(f"{channel}: {err}")
                    features = dict.fromkeys(feature_names, np.nan)
                    peak_time = np.nan

                row.update({f"{name}_{channel}": features[name] for name in feature_names})
                peak_times[channel] = peak_time

            row["peak_time_sd"] = float(np.std([peak_times["B"], peak_times["C"]]))
            row["extract_ok"] = not errors
            row["errors"] = "; ".join(errors)
            n_failed += bool(errors)
            rows.append(row)

    if n_failed == len(rows):
        raise ValueError(
                "All events failed feature extraction. "
                f"First error: {rows[0]['errors']}"
                )

    columns = ["event_id", *feature_columns, "peak_time_sd", "extract_ok", "errors"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_parquet(output_path, index=False, compression="zstd")
    print(f"Wrote {len(frame)} events ({n_failed} with errors) and "
          f"{len(feature_columns) + 1} features to {output_path}")

extract_file(ROOT_input, output)
