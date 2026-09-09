"""Shared plumbing every method in this experiment must use, so results are
directly comparable: same clean hit data, same radius cutoffs, same
train/val split, same resolution metric definitions.
"""
import json
import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TARGET_COLS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
MAX_SLOTS = 16  # observed post-dedup max is 15 hits/track (module-overlap hits, not just 10 nominal layers) — headroom to avoid silent truncation
SEED = 42
SENTINEL = -999.0


def load_clean_hits():
    return pd.read_csv(os.path.join(DATA_DIR, "clean_hits_long.csv"))


def load_cutoffs():
    with open(os.path.join(DATA_DIR, "radius_cutoffs.json")) as f:
        return json.load(f)["cutoffs_cm"]


def build_track_table(clean_df):
    """One row per track: truth targets + hits sorted by radius ascending."""
    tracks = []
    for (event, sim_idx), group in clean_df.groupby(["event", "sim_idx"], sort=False):
        g = group.sort_values("r")
        tracks.append(
            {
                "event": event,
                "sim_idx": sim_idx,
                "targets": g.iloc[0][TARGET_COLS].to_numpy(dtype=np.float64),
                "r": g["r"].to_numpy(dtype=np.float64),
                "x": g["x"].to_numpy(dtype=np.float64),
                "y": g["y"].to_numpy(dtype=np.float64),
                "z": g["z"].to_numpy(dtype=np.float64),
            }
        )
    return tracks


def get_or_make_split(n_tracks, val_fraction=0.2):
    split_path = os.path.join(DATA_DIR, "train_val_split.npz")
    if os.path.exists(split_path):
        cached = np.load(split_path)
        if len(cached["train_idx"]) + len(cached["val_idx"]) == n_tracks:
            return cached["train_idx"], cached["val_idx"]
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(n_tracks)
    n_val = int(round(n_tracks * val_fraction))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    np.savez(split_path, train_idx=train_idx, val_idx=val_idx)
    return train_idx, val_idx


def hits_above_cutoff(track, cutoff):
    mask = track["r"] >= cutoff
    return track["x"][mask], track["y"][mask], track["z"][mask], track["r"][mask]


def make_feature_matrix(tracks, cutoff, max_slots=MAX_SLOTS):
    """Fixed-size (x,y,z,r,mask) x max_slots feature vector per track, hits
    below `cutoff` radius excluded, remaining hits packed innermost-first."""
    n = len(tracks)
    X = np.full((n, max_slots * 5), SENTINEL, dtype=np.float64)
    n_hits = np.zeros(n, dtype=np.int64)
    y = np.zeros((n, len(TARGET_COLS)), dtype=np.float64)
    truncated = 0
    for i, track in enumerate(tracks):
        y[i] = track["targets"]
        xs, ys, zs, rs = hits_above_cutoff(track, cutoff)
        k = min(len(xs), max_slots)
        truncated += len(xs) > max_slots
        n_hits[i] = len(xs)
        for slot in range(k):
            base = slot * 5
            X[i, base + 0] = xs[slot]
            X[i, base + 1] = ys[slot]
            X[i, base + 2] = zs[slot]
            X[i, base + 3] = rs[slot]
            X[i, base + 4] = 1.0
    if truncated:
        raise ValueError(
            f"make_feature_matrix truncated {truncated} track(s) at cutoff={cutoff} "
            f"with max_slots={max_slots} — raise MAX_SLOTS instead of silently dropping hits."
        )
    return X, y, n_hits


def resolution_metrics(y_true, y_pred, target_cols=TARGET_COLS):
    out = {}
    resid = y_pred - y_true
    for j, name in enumerate(target_cols):
        r = resid[:, j]
        finite = np.isfinite(r)
        r = r[finite]
        if len(r) == 0:
            out[name] = {"mae": np.nan, "median_abs": np.nan, "rms": np.nan, "p68_half_width": np.nan, "n": 0}
            continue
        abs_r = np.abs(r)
        out[name] = {
            "mae": float(abs_r.mean()),
            "median_abs": float(np.median(abs_r)),
            "rms": float(np.sqrt(np.mean(r**2))),
            "p68_half_width": float(np.percentile(abs_r, 68.27)),
            "n": int(len(r)),
        }
    return out
