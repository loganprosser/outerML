"""Write per-bin d0 prediction counts for the matched Kasa and NN plots.

Run from outerML:
  PYTHONDONTWRITEBYTECODE=1 codex/.venv/bin/python small-NN/eta-vs-param/write_fixed_pt_d0_prediction_counts.py
"""

import csv
from pathlib import Path
import sys

import numpy as np

from paired_nn_tracks import load_paired_tracks
from plot_kasa_cern_style import (CUTOFF_CM, ETA_EDGES, RELATIVE_HALF_WIDTH,
                                  CENTERS_GEV)
from plot_nn_cern_style import ETA_EDGES as NN_ETA_EDGES
from plot_nn_cern_style import RELATIVE_HALF_WIDTH as NN_RELATIVE_HALF_WIDTH

HERE = Path(__file__).resolve().parent
CODEX = HERE.parents[1] / "d0-recovery" / "codex"
OUTPUT = HERE / "fixed_pt_d0_prediction_counts.csv"
sys.path.insert(0, str(CODEX / "scripts"))
import common
from helix_fit import FitError, algebraic_seed


def kasa_data():
    data = common.load_tracks()
    truth = data["truth"]
    pt = np.abs(1 / truth[:, 0])
    eta = np.abs(truth[:, 1])
    valid = np.zeros(len(truth), dtype=bool)
    for center in CENTERS_GEV:
        indices = np.flatnonzero(np.abs(pt - center) <= center * RELATIVE_HALF_WIDTH)
        for index in indices:
            hits = common.track_hits(data, index, CUTOFF_CM)
            try:
                valid[index] = np.isfinite(algebraic_seed(hits)[3])
            except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                valid[index] = False
    return pt, eta, valid


def main():
    if not np.array_equal(ETA_EDGES, NN_ETA_EDGES) or RELATIVE_HALF_WIDTH != NN_RELATIVE_HALF_WIDTH:
        raise ValueError("Kasa and NN bin definitions differ")
    kasa_pt, kasa_eta, kasa_valid = kasa_data()
    nn = load_paired_tracks()
    nn_pt = nn.true_pt_gev.to_numpy()
    nn_eta = nn.abs_true_eta.to_numpy()
    nn_valid = np.isfinite(nn.nn_d0_cm.to_numpy())
    counts = {}
    for method, pt, eta, valid in (
        ("Kasa", kasa_pt, kasa_eta, kasa_valid),
        ("NN", nn_pt, nn_eta, nn_valid),
    ):
        for center in CENTERS_GEV:
            in_pt = np.abs(pt - center) <= center * RELATIVE_HALF_WIDTH
            for eta_low, eta_high in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
                in_bin = in_pt & (eta >= eta_low) & (eta < eta_high)
                n_predictions = int(np.count_nonzero(in_bin & valid))
                counts[method, center, round(float(eta_low), 1)] = n_predictions
    rows = []
    for eta_low, eta_high in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        row = {
            "abs_eta_low": f"{eta_low:.1f}",
            "abs_eta_high": f"{eta_high:.1f}",
        }
        for method in ("Kasa", "NN"):
            for center in CENTERS_GEV:
                row[f"n_{method.lower()}_pt{center}gev_d0_predictions"] = counts[
                    method, center, round(float(eta_low), 1)
                ]
        rows.append(row)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} eta-bin rows to {OUTPUT}")
    for method in ("Kasa", "NN"):
        for center in CENTERS_GEV:
            print(f"{method} {center} GeV: {sum(counts[method, center, round(float(lo), 1)] for lo in ETA_EDGES[:-1])} predictions")


if __name__ == "__main__":
    main()
