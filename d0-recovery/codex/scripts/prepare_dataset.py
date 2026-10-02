"""Convert the raw long CSV into compact per-track arrays.

The cleaning exactly follows the earlier ``overnigth`` study: retain hit
types 0/4, one pixel hit per layer, and lower-sensor outer-tracker hits (with
a first-hit fallback if a lower sensor is absent).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common

DEFAULT_INPUT = common.BASE.parent / "recovering-d0" / "full_hits_output" / "full_hits_long.csv"


def clean_hits(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame.hit_type.isin([0, 4])].copy()
    pixel = (
        frame[frame.hit_type == 0]
        .sort_values("hit_index")
        .drop_duplicates(["event", "sim_idx", "layer"], keep="first")
    )
    outer = frame[frame.hit_type == 4]
    lower = outer[outer.is_lower == 1]
    keys = ["event", "sim_idx", "layer"]
    lower_keys = pd.MultiIndex.from_frame(lower[keys])
    missing = outer[~pd.MultiIndex.from_frame(outer[keys]).isin(lower_keys)]
    fallback = missing.sort_values("hit_index").drop_duplicates(keys, keep="first")
    return pd.concat([pixel, lower, fallback], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    common.DATA_DIR.mkdir(parents=True, exist_ok=True)

    use_columns = [
        "event", "sim_idx", "pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz",
        "hit_index", "hit_type", "x", "y", "z", "r", "layer", "is_lower",
    ]
    raw = pd.read_csv(args.input, usecols=use_columns)
    clean = clean_hits(raw)

    hits_parts, truth, ids, offsets = [], [], [], [0]
    for (event, sim_idx), group in clean.groupby(["event", "sim_idx"], sort=True):
        group = group.sort_values("r")
        values = group[["x", "y", "z", "r", "hit_type", "layer"]].to_numpy(np.float64)
        hits_parts.append(values)
        truth.append(group.iloc[0][list(common.TARGETS)].to_numpy(np.float64))
        ids.append((event, sim_idx))
        offsets.append(offsets[-1] + len(values))

    hits = np.concatenate(hits_parts)
    truth_array = np.asarray(truth)
    ids_array = np.asarray(ids, dtype=np.int64)
    offsets_array = np.asarray(offsets, dtype=np.int64)
    output = common.DATA_DIR / "tracks.npz"
    np.savez_compressed(output, hits=hits, truth=truth_array, ids=ids_array, offsets=offsets_array)

    layer_means = clean.groupby(["hit_type", "layer"], as_index=False).r.mean().sort_values("r")
    radii = layer_means.r.to_numpy()
    cutoffs = [0.0] + [float((a + b) / 2.0) for a, b in zip(radii[:-1], radii[1:])]
    metadata = {
        "source": str(args.input.resolve()),
        "n_raw_rows": int(len(raw)),
        "n_clean_rows": int(len(clean)),
        "n_tracks": int(len(truth_array)),
        "cutoffs_cm": cutoffs,
        "layer_means_cm": layer_means.to_dict(orient="records"),
        "target_order": list(common.TARGETS),
        "hit_columns": ["x", "y", "z", "r", "hit_type", "layer"],
    }
    with (common.DATA_DIR / "radius_cutoffs.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)

    # Hold out complete events. Each event contains several generated muons;
    # a track-wise split would put siblings from the same collision in both
    # partitions and make a learned calibration less convincing.
    rng = np.random.default_rng(42)
    events = np.unique(ids_array[:, 0])
    validation_events = rng.choice(events, size=round(0.20 * len(events)), replace=False)
    validation_mask = np.isin(ids_array[:, 0], validation_events)
    validation_idx = np.flatnonzero(validation_mask)
    training_idx = np.flatnonzero(~validation_mask)
    np.savez(
        common.DATA_DIR / "train_val_split.npz",
        train_idx=training_idx,
        val_idx=validation_idx,
        validation_events=validation_events,
    )
    print(f"Wrote {output} ({len(truth_array):,} tracks, {len(hits):,} cleaned hits)")
    print("Cutoffs (cm):", ", ".join(f"{item:.2f}" for item in cutoffs))


if __name__ == "__main__":
    main()
