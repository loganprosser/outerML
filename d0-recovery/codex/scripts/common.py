"""Shared data structures, metrics, and conventions for the helix-fit study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"
PLOTS_DIR = BASE / "plots"
TARGETS = ("pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz")
ANGLE_INDEX = 2


def wrap_angle(value):
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def load_tracks(path: Path | None = None) -> dict[str, np.ndarray]:
    source = path or DATA_DIR / "tracks.npz"
    with np.load(source) as data:
        return {name: data[name] for name in data.files}


def load_cutoffs() -> list[float]:
    with (DATA_DIR / "radius_cutoffs.json").open() as handle:
        return json.load(handle)["cutoffs_cm"]


def track_hits(data: dict[str, np.ndarray], index: int, cutoff: float) -> np.ndarray:
    start, stop = data["offsets"][index : index + 2]
    hits = data["hits"][start:stop]
    return hits[hits[:, 3] >= cutoff]


def residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    out = y_pred - y_true
    out[:, ANGLE_INDEX] = wrap_angle(out[:, ANGLE_INDEX])
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3 or np.std(x[finite]) == 0 or np.std(y[finite]) == 0:
        return float("nan")
    return float(np.corrcoef(x[finite], y[finite])[0, 1])


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    resid = residuals(y_true, y_pred)
    row: dict[str, float] = {}
    for column, name in enumerate(TARGETS):
        values = resid[:, column]
        values = values[np.isfinite(values)]
        absolute = np.abs(values)
        row[f"{name}_n"] = int(values.size)
        row[f"{name}_median_abs"] = float(np.median(absolute)) if values.size else np.nan
        row[f"{name}_p68_abs"] = float(np.percentile(absolute, 68.27)) if values.size else np.nan
        row[f"{name}_rms"] = float(np.sqrt(np.mean(values**2))) if values.size else np.nan
        row[f"{name}_pearson_r"] = pearson(y_true[:, column], y_pred[:, column])
    return row

