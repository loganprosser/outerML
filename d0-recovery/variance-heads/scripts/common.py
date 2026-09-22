"""Shared paths, Kasa features, and uncertainty metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
REPOSITORY = BASE.parent
CODEX = REPOSITORY / "codex"
DATA_DIR = CODEX / "data"
RESULTS_DIR = BASE / "results"
PLOTS_DIR = BASE / "plots"
MODELS_DIR = BASE / "models"
MAX_HITS = 16
DXY_INDEX = 3
UM_PER_CM = 1.0e4


def wrap_angle(value):
    """Provide the helper expected by the reused helix-fit module."""
    return (value + np.pi) % (2.0 * np.pi) - np.pi


# Reuse the tested Kasa implementation rather than forking the fit itself.
sys.path.insert(0, str(CODEX / "scripts"))
from helix_fit import FitError, algebraic_seed  # noqa: E402


def prepare_output_dirs() -> None:
    for path in (RESULTS_DIR, PLOTS_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_tracks() -> dict[str, np.ndarray]:
    with np.load(DATA_DIR / "tracks.npz") as saved:
        return {name: saved[name] for name in saved.files}


def load_split() -> tuple[np.ndarray, np.ndarray]:
    with np.load(DATA_DIR / "train_val_split.npz") as saved:
        return saved["train_idx"], saved["val_idx"]


def load_cutoffs() -> list[float]:
    with (DATA_DIR / "radius_cutoffs.json").open() as handle:
        return json.load(handle)["cutoffs_cm"]


def make_features(data: dict[str, np.ndarray], cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """Match the established ordered-hit + Kasa feature representation."""
    n_tracks = len(data["truth"])
    features = np.zeros((n_tracks, MAX_HITS * 5 + 7), dtype=np.float32)
    kasa_dxy = np.full(n_tracks, np.nan)
    for track_index in range(n_tracks):
        start, stop = data["offsets"][track_index : track_index + 2]
        hits = data["hits"][start:stop]
        hits = hits[hits[:, 3] >= cutoff]
        if len(hits) > MAX_HITS:
            raise ValueError(f"track {track_index} has {len(hits)} hits; increase MAX_HITS")
        for slot, hit in enumerate(hits):
            feature_start = slot * 5
            features[track_index, feature_start : feature_start + 4] = hit[:4]
            features[track_index, feature_start + 4] = 1.0
        try:
            fit = algebraic_seed(hits)
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            fit = np.full(5, np.nan)
        valid = np.isfinite(fit).all()
        if valid:
            features[track_index, MAX_HITS * 5 : MAX_HITS * 5 + 5] = fit
            kasa_dxy[track_index] = fit[DXY_INDEX]
        features[track_index, -2] = float(valid)
        features[track_index, -1] = len(hits)
    return features, kasa_dxy


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[finite], y[finite])[0, 1])
