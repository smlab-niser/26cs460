import re
from pathlib import Path

import numpy as np
import pandas as pd
import ROOT
import uproot

from config.paths import DATA_DIR

# input

voltage = 50  # 0, 50, or 100

input_file = DATA_DIR / f"real_data/real_{voltage}V.root"
reference_file = DATA_DIR / f"syn_data/rep_{voltage}V.csv"
output_file = DATA_DIR / f"syn_data/syn_{voltage}V.root"
labels_file = DATA_DIR / f"syn_data/syn_{voltage}V_labels.csv"

channels = ("B", "C")
classes = ["good", "saturated", "pileup", "noise", "ringing"]

n_total = 10000
fractions = {
    "good": 0.50,
    "saturated": 0.15,
    "pileup": 0.15,
    "noise": 0.10,
    "ringing": 0.10,
}

# Number of reference events to be combined into one synthetic event
k_min = 3
k_max = 4

# pulse parameters
sampling_len_us = 1.008
pre_pulse_t = 500.0
n_base = int(np.ceil(pre_pulse_t / sampling_len_us))
baseline_stat = "median"
polarity = 1

# Random common timing shift applied to the complete B/C event.
max_shift_us = 20.0
max_shift = int(round(max_shift_us / sampling_len_us))

# Class-specific amplitude variation from the original script.
# Saturated events are not amplitude-scaled.
amp_scale = {
    "good": (0.85, 1.15),
    "saturated": (1.0, 1.0),
    "pileup": (0.85, 1.15),
    "noise": (0.90, 1.10),
    "ringing": (0.85, 1.15),
}

seed = 42

# read ROOT and csv

trace_key = re.compile(r"trace([BC])_(\d+)")


def read_root_graphs(path):
    """Return {event_id: {'B': (x, y), 'C': (x, y)}} for complete pairs."""
    events = {}

    with uproot.open(path) as root_file:
        for key, classname in root_file.classnames().items():
            if classname != "TGraph":
                continue

            match = trace_key.fullmatch(key.split(";")[0])
            if match is None:
                continue

            channel, event_id = match.groups()
            x, y = root_file[key].values()
            events.setdefault(int(event_id), {})[channel] = (
                np.asarray(x, dtype=float),
                np.asarray(y, dtype=float),
            )

    events = {
        event_id: pair
        for event_id, pair in events.items()
        if all(ch in pair for ch in channels)
    }

    if not events:
        raise ValueError("No complete traceB_<id>/traceC_<id> pairs found.")

    return events


def read_reference_csv(path, events):
    """Read the reference labels and keep only complete paired events."""
    table = pd.read_csv(path)

    if not {"event_id", "label"}.issubset(table.columns):
        raise ValueError("Reference CSV must contain event_id and label columns.")

    table["event_id"] = table["event_id"].astype(int)
    table["label"] = table["label"].astype(str).str.strip().str.lower()

    if table["event_id"].duplicated().any():
        raise ValueError("Reference CSV contains duplicate event_id values.")

    unknown = sorted(set(table["label"]) - set(classes))
    if unknown:
        raise ValueError(f"Unknown labels in reference CSV: {unknown}")

    missing = sorted(set(table["event_id"]) - set(events))
    if missing:
        raise ValueError(
            f"These reference IDs do not have complete B/C pairs: {missing}"
        )

    return table

# prepare references

def prepare_waveform(raw):
    """Subtract the pre-pulse baseline and return waveform, baseline and noise."""
    raw = np.asarray(raw, dtype=float)

    if raw.ndim != 1 or len(raw) <= n_base + 10:
        raise ValueError("Waveform is too short or is not one-dimensional.")

    baseline_segment = raw[:n_base]
    if baseline_stat == "mean":
        baseline = float(np.mean(baseline_segment))
    else:
        baseline = float(np.median(baseline_segment))

    sigma = max(float(np.std(baseline_segment, ddof=1)), 1e-12)
    waveform = polarity * (raw - baseline)

    return waveform, baseline, sigma


def prepare_references(events, reference_table):
    """Store baseline-subtracted waveforms and basic information for each pair."""
    refs = []

    for row in reference_table.itertuples(index=False):
        event_id = int(row.event_id)
        ref = {
            "event_id": event_id,
            "label": row.label,
            "wave": {},
            "base": {},
            "sigma": {},
            "snr": {},
        }

        for ch in channels:
            x, raw = events[event_id][ch]
            wave, baseline, sigma = prepare_waveform(raw)

            ref["wave"][ch] = wave
            ref["base"][ch] = baseline
            ref["sigma"][ch] = sigma
            ref["snr"][ch] = float(np.max(wave) / sigma)

        refs.append(ref)

    # All selected reference graphs must use the same sample axis and length.
    first = events[refs[0]["event_id"]]["B"][0]
    for ref in refs:
        for ch in channels:
            x, raw = events[ref["event_id"]][ch]
            if len(x) != len(first) or not np.allclose(x, first):
                raise ValueError("Reference graphs do not share a common time axis.")
            if len(raw) != len(first):
                raise ValueError("Reference waveforms have different lengths.")

    # Estimate each channel's clipping rail from the saturated references.
    rails = {}
    for ch in channels:
        saturated_peaks = [
            (events[r["event_id"]][ch][1].max()
             if polarity > 0 else events[r["event_id"]][ch][1].min())
            for r in refs if r["label"] == "saturated"
        ]
        rails[ch] = (
            float(np.median(saturated_peaks))
            if saturated_peaks else None
        )

    return refs, first, rails


# pulse type specific combinations

def shift_without_wrap(waveform, shift):
    """Shift a baseline-subtracted waveform; exposed samples are filled with 0."""
    shifted = np.zeros_like(waveform)

    if shift > 0:
        shifted[shift:] = waveform[:-shift]
    elif shift < 0:
        shifted[:shift] = waveform[-shift:]
    else:
        shifted[:] = waveform

    return shifted


def leading_edge(waveform, sigma):
    """Find the leading edge used to align ordinary pulses."""
    peak_index = int(np.argmax(waveform))
    peak = waveform[peak_index]

    if peak < 5 * sigma:
        return peak_index

    crossing = np.flatnonzero(
        waveform[:peak_index + 1] >= max(5 * sigma, 0.1 * peak)
    )
    return int(crossing[0]) if len(crossing) else peak_index


def paired_shift_for_ringing(primary, other):
    """
    Find one phase-alignment shift using both B and C ringing tails.
    The same shift is used for both channels.
    """
    best_shift = 0
    best_score = -np.inf

    for shift in range(-max_shift, max_shift + 1):
        channel_scores = []

        for ch in channels:
            a = primary["wave"][ch]
            b = shift_without_wrap(other["wave"][ch], shift)

            peak_index = int(np.argmax(a))
            start = min(peak_index + 30, len(a) // 2)

            aa = a[start:]
            bb = b[start:]
            denominator = np.linalg.norm(aa) * np.linalg.norm(bb)

            score = (
                float(np.dot(aa, bb) / denominator)
                if denominator > 0 else -1.0
            )
            channel_scores.append(score)

        score = float(np.mean(channel_scores))
        if score > best_score:
            best_score = score
            best_shift = shift
    return best_shift


def make_weights(cls, k, rng):
    """Use the class-specific weight distributions from the original script."""
    if cls == "noise":
        # Random signed weights, L2-normalised.
        weights = rng.normal(size=k)
        return weights / np.linalg.norm(weights)

    if cls == "saturated":
        # One saturated reference remains dominant.
        dominant = rng.uniform(0.70, 0.85)
        rest = rng.dirichlet(np.ones(k - 1)) * (1.0 - dominant)
        return np.r_[dominant, rest]

    if cls == "ringing":
        # Positive convex weights for phase-aligned ringing waveforms.
        return rng.dirichlet(np.full(k, 5.0))

    # Good and pileup: positive weights.
    return rng.dirichlet(np.full(k, 3.0))


def make_candidate(cls, pool, rng, rails):
    """Combine selected references using the method associated with their class."""
    k = min(int(rng.integers(k_min, k_max + 1)), len(pool))
    selected_indices = rng.choice(len(pool), size=k, replace=False)
    selected = [pool[i] for i in selected_indices]

    primary = selected[0]
    weights = make_weights(cls, k, rng)

    # Determine source-event shifts. Each shift is shared by B and C.
    shifts = [0]

    if cls == "ringing":
        # Align the oscillating tails rather than the main pulse edges.
        for source in selected[1:]:
            shifts.append(paired_shift_for_ringing(primary, source))
    else:
        # Align the main pulse leading edges.
        def event_edge(event):
            ref_channel = max(
                channels, key=lambda ch: event["snr"][ch]
            )
            return leading_edge(
                event["wave"][ref_channel],
                event["sigma"][ref_channel],
            )

        target_edge = event_edge(primary)
        for source in selected[1:]:
            shifts.append(target_edge - event_edge(source))

    # Add one common random shift to the complete paired event.
    common_shift = int(rng.integers(-max_shift, max_shift + 1))
    shifts = [shift + common_shift for shift in shifts]

    scale_low, scale_high = amp_scale[cls]
    scale = (
        float(rng.uniform(scale_low, scale_high))
        if scale_high > scale_low else scale_low
    )

    candidate = {
        "raw": {},
        "label": cls,
        "source_ids": [ref["event_id"] for ref in selected],
        "weights": weights.tolist(),
        "shifts": shifts,
        "scale": scale,
        "kind": "synthetic",
    }

    for ch in channels:
        combined = np.zeros_like(primary["wave"][ch])

        for weight, source, shift in zip(weights, selected, shifts):
            combined += weight * shift_without_wrap(source["wave"][ch], shift)

        combined *= scale

        # Reconstruct the baseline.
        if cls == "noise":
            # Signed/L2-normalised noise weights do not sum to one.
            baseline = primary["base"][ch]
        else:
            baseline = float(
                sum(
                    weight * source["base"][ch]
                    for weight, source in zip(weights, selected)
                )
            )

        raw_waveform = baseline + polarity * combined

        # Preserve the measured digitizer rail for saturated pulses.
        if cls == "saturated" and rails[ch] is not None:
            if polarity > 0:
                raw_waveform = np.minimum(raw_waveform, rails[ch])
            else:
                raw_waveform = np.maximum(raw_waveform, rails[ch])

        candidate["raw"][ch] = raw_waveform

    return candidate


# generate synthetic dataset

def make_dataset(refs, events, rails):
    rng = np.random.default_rng(seed)
    generated = []

    reference_counts = {
        cls: sum(ref["label"] == cls for ref in refs)
        for cls in classes
    }

    print("Reference counts:", reference_counts)

    for cls in classes:
        pool = [ref for ref in refs if ref["label"] == cls]

        if not pool:
            print(f"{cls}: no references; skipping.")
            continue

        if len(pool) < 3:
            print(f"{cls}: only {len(pool)} reference(s); copying unchanged.")

            for ref in pool:
                generated.append({
                    "raw": {
                        ch: np.asarray(
                            events[ref["event_id"]][ch][1], dtype=float
                        ).copy()
                        for ch in channels
                    },
                    "label": cls,
                    "source_ids": [ref["event_id"]],
                    "weights": [1.0],
                    "shifts": [0],
                    "scale": 1.0,
                    "kind": "original",
                })

            continue

        n_requested = int(round(n_total * fractions[cls]))
        print(
            f"{cls}: {len(pool)} references; generating "
            f"{n_requested} synthetic events."
        )

        for _ in range(n_requested):
            generated.append(make_candidate(cls, pool, rng, rails))

    rng.shuffle(generated)
    return generated


# make root file

def write_root(path, time_axis, generated):
    ROOT.gROOT.SetBatch(True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    root_file = ROOT.TFile.Open(str(path), "RECREATE")
    if not root_file or root_file.IsZombie():
        raise OSError(f"Could not create ROOT file: {path}")

    x = np.ascontiguousarray(time_axis, dtype=np.float64)

    for event_id, event in enumerate(generated, start=1):
        for ch in channels:
            y = np.ascontiguousarray(event["raw"][ch], dtype=np.float64)

            graph = ROOT.TGraph(len(x), x, y)
            graph.SetName(f"trace{ch}_{event_id}")
            graph.SetTitle(
                f"trace{ch} event {event_id} [{event['label']}];time;amplitude"
            )
            graph.Write()

    root_file.Close()
    print(f"generated {len(generated)} paired events")


def main():
    if not input_file.exists():
        raise FileNotFoundError(input_file)
    if not reference_file.exists():
        raise FileNotFoundError(reference_file)

    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("Class fractions must sum to 1.")

    # print("Reading ROOT file...")
    events = read_root_graphs(input_file)

    # print("Reading reference CSV...")
    reference_table = read_reference_csv(reference_file, events)

    # print("Preparing reference waveforms...")
    refs, time_axis, rails = prepare_references(events, reference_table)

    generated = make_dataset(refs, events, rails)

    write_root(output_file, time_axis, generated)

    labels_table = pd.DataFrame([
        {
            "event_id": output_id,
            "label": event["label"],
            "kind": event["kind"],
            "source_event_ids": ";".join(map(str, event["source_ids"])),
            "weights": ";".join(f"{w:.6g}" for w in event["weights"]),
            "shifts_samples": ";".join(map(str, event["shifts"])),
            "amplitude_scale": event["scale"],
        }
        for output_id, event in enumerate(generated, start=1)
    ])

    labels_file.parent.mkdir(parents=True, exist_ok=True)
    labels_table.to_csv(labels_file, index=False)

    print(f"Saved labels and source information to {labels_file}")


if __name__ == "__main__":
    main()
