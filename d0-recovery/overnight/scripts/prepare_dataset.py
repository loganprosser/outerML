"""Build the clean, deduped hit table + radius-cutoff grid shared by every
method in this experiment. Run once; everything downstream reads its output.

- Drops hitType -1 (ntuple artifact, 0.13% of rows).
- Dedups outer-tracker stereo pairs (hitType 4 has an upper+lower sensor hit
  per layer, nearly the same point) down to one hit per layer, preferring
  is_lower==1 to match convention used in the old repo.
- Radius cutoffs are computed from the data itself (midpoints between the
  10 observed radial hit clusters), not from hardcoded detector layer
  identity, so a cutoff of "keep r >= cutoff" is a purely geometric choice.
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV = os.path.join(
    BASE, "..", "recovering-d0", "full_hits_output", "full_hits_long.csv"
)
OUT_DIR = os.path.join(BASE, "data")

TARGET_COLS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]


def dedup_stereo_pairs(df):
    df = df[df["hit_type"].isin([0, 4])].copy()

    ht0 = df[df["hit_type"] == 0]
    ht0_best = ht0.sort_values("hit_index").drop_duplicates(
        subset=["event", "sim_idx", "layer"], keep="first"
    )

    ht4 = df[df["hit_type"] == 4]
    ht4_lower = ht4[ht4["is_lower"] == 1]
    ht4_missing = ht4[
        ~ht4.set_index(["event", "sim_idx", "layer"]).index.isin(
            ht4_lower.set_index(["event", "sim_idx", "layer"]).index
        )
    ]
    ht4_fallback = ht4_missing.sort_values("hit_index").drop_duplicates(
        subset=["event", "sim_idx", "layer"], keep="first"
    )
    ht4_best = pd.concat([ht4_lower, ht4_fallback], ignore_index=True)

    return pd.concat([ht0_best, ht4_best], ignore_index=True)


def compute_radius_cutoffs(df):
    layer_means = (
        df.groupby(["hit_type", "layer"])["r"].mean().sort_values().reset_index()
    )
    means = layer_means["r"].to_numpy()
    cutoffs = [0.0] + [
        float((means[i] + means[i + 1]) / 2.0) for i in range(len(means) - 1)
    ]
    return cutoffs, layer_means


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw = pd.read_csv(INPUT_CSV)
    print(f"raw rows: {len(raw):,}, hit_type counts: {raw['hit_type'].value_counts().to_dict()}")

    clean = dedup_stereo_pairs(raw)
    print(f"clean rows after dedup: {len(clean):,}")

    cutoffs, layer_means = compute_radius_cutoffs(clean)
    print("radial layer means (cm):")
    print(layer_means.to_string(index=False))
    print("radius cutoffs (cm):", [round(c, 2) for c in cutoffs])

    per_track_counts = clean.groupby(["event", "sim_idx"]).size()
    print(f"tracks: {len(per_track_counts):,}, hits/track mean={per_track_counts.mean():.2f}")

    clean_path = os.path.join(OUT_DIR, "clean_hits_long.csv")
    clean.to_csv(clean_path, index=False)

    cutoffs_path = os.path.join(OUT_DIR, "radius_cutoffs.json")
    with open(cutoffs_path, "w") as f:
        json.dump(
            {
                "cutoffs_cm": cutoffs,
                "layer_means_cm": layer_means.to_dict(orient="records"),
                "target_cols": TARGET_COLS,
                "notes": "keep hits with r >= cutoff; cutoff=0.0 means 'use everything'",
            },
            f,
            indent=2,
        )

    print(f"\nWrote {clean_path}")
    print(f"Wrote {cutoffs_path}")


if __name__ == "__main__":
    main()
