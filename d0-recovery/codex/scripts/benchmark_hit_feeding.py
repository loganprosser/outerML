"""Test how radial hit selection changes five-parameter Kasa recovery.

The primary comparison is deliberately simple: select hits using geometry
only, fit one Kasa circle/longitudinal line, and evaluate complete held-out
events.  The one data-selected rule searches 20 radial-rank triplets using
training events only, then freezes the winning triplet before validation.
"""

from __future__ import annotations

import csv
import itertools
import json
from functools import lru_cache

import numpy as np

import common
from helix_fit import FitError, algebraic_seed

DXY = 3
FRACTIONS = np.linspace(0.0, 1.0, 6)
FRACTION_TRIPLETS = list(itertools.combinations(range(len(FRACTIONS)), 3))
STRATEGIES = (
    "all_available",
    "innermost_3",
    "outermost_3",
    "shortest_span_3",
    "widest_separated_3",
    "max_xy_area_3",
    "first_2_plus_farthest",
)


def fit_or_nan(hits: np.ndarray) -> np.ndarray:
    try:
        return algebraic_seed(hits)
    except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(5, np.nan)


def radial_triplets(hits: np.ndarray):
    return itertools.combinations(range(len(hits)), 3)


def select_hits(hits: np.ndarray, strategy: str) -> np.ndarray:
    hits = hits[np.argsort(hits[:, 3])]
    if len(hits) < 3:
        return hits[:0]
    if strategy == "all_available":
        return hits
    if strategy == "innermost_3":
        return hits[:3]
    if strategy == "outermost_3":
        return hits[-3:]
    if strategy == "first_2_plus_farthest":
        return hits[[0, 1, -1]]
    if strategy == "shortest_span_3":
        chosen = min(radial_triplets(hits), key=lambda q: hits[q[2], 3] - hits[q[0], 3])
    elif strategy == "widest_separated_3":
        # Maximize the smaller of the two radial gaps, then total span.
        chosen = max(
            radial_triplets(hits),
            key=lambda q: (
                min(hits[q[1], 3] - hits[q[0], 3], hits[q[2], 3] - hits[q[1], 3]),
                hits[q[2], 3] - hits[q[0], 3],
            ),
        )
    elif strategy == "max_xy_area_3":
        def twice_area(q):
            first = hits[q[1], :2] - hits[q[0], :2]
            second = hits[q[2], :2] - hits[q[0], :2]
            return abs(first[0] * second[1] - first[1] * second[0])

        chosen = max(radial_triplets(hits), key=twice_area)
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    return hits[list(chosen)]


def select_fraction_triplet(hits: np.ndarray, slots: tuple[int, int, int]) -> np.ndarray:
    hits = hits[np.argsort(hits[:, 3])]
    if len(hits) < 3:
        return hits[:0]
    indices = fraction_indices(len(hits), slots)
    return hits[list(indices)]


@lru_cache(maxsize=None)
def fraction_indices(n_hits: int, slots: tuple[int, int, int]) -> tuple[int, int, int]:
    """Cache the rank mapping: only a handful of hit counts occur."""
    targets = FRACTIONS[list(slots)]
    return min(
        itertools.combinations(range(n_hits), 3),
        key=lambda q: float(np.sum((np.asarray(q) / (n_hits - 1) - targets) ** 2)),
    )


def hits_for_track(data: dict[str, np.ndarray], index: int, view: str, cutoff: float = 0.0) -> np.ndarray:
    start, stop = data["offsets"][index : index + 2]
    hits = data["hits"][start:stop]
    if view == "pixel_only":
        hits = hits[hits[:, 4] == 0]
    elif view == "outer_only":
        hits = hits[hits[:, 4] == 4]
    elif view != "all_detector":
        raise ValueError(view)
    return hits[hits[:, 3] >= cutoff]


def predict_strategy(data, view: str, strategy: str, cutoff: float = 0.0, indices=None) -> np.ndarray:
    prediction = np.full((len(data["truth"]), 5), np.nan)
    selected_indices = range(len(prediction)) if indices is None else indices
    for index in selected_indices:
        selected = select_hits(hits_for_track(data, index, view, cutoff), strategy)
        if len(selected) >= 3:
            prediction[index] = fit_or_nan(selected)
    return prediction


def predict_fraction(data, view: str, slots: tuple[int, int, int]) -> np.ndarray:
    prediction = np.full((len(data["truth"]), 5), np.nan)
    for index in range(len(prediction)):
        selected = select_fraction_triplet(hits_for_track(data, index, view), slots)
        if len(selected) >= 3:
            prediction[index] = fit_or_nan(selected)
    return prediction


def append_correlations(rows, truth, prediction, indices, *, study, view, strategy, cutoff=0.0, pt_bin="all"):
    for column, parameter in enumerate(common.TARGETS):
        finite = np.isfinite(truth[indices, column]) & np.isfinite(prediction[indices, column])
        rows.append(
            {
                "study": study,
                "detector_view": view,
                "strategy": strategy,
                "min_radius_cm": cutoff,
                "pt_bin_GeV": pt_bin,
                "parameter": parameter,
                "pearson_r": common.pearson(truth[indices, column], prediction[indices, column]),
                "n_validation": int(finite.sum()),
            }
        )


def main() -> None:
    data = common.load_tracks()
    truth = data["truth"]
    pt = 1.0 / np.abs(truth[:, 0])
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]

    rows = []
    saved = {"validation_idx": val_idx, "truth": truth[val_idx], "true_pt": pt[val_idx]}
    optimal_rules = {}

    # Three clean detector views. Search the radial-rank template on training
    # events only; this is the only truth-guided choice in the benchmark.
    for view in ("pixel_only", "outer_only", "all_detector"):
        view_predictions = {}
        for strategy in STRATEGIES:
            prediction = predict_strategy(data, view, strategy)
            view_predictions[strategy] = prediction
            append_correlations(
                rows, truth, prediction, val_idx,
                study="detector_view", view=view, strategy=strategy,
            )
            saved[f"{view}__{strategy}"] = prediction[val_idx]

        candidate_scores = []
        candidate_predictions = []
        candidate_names = []
        for slots in FRACTION_TRIPLETS:
            prediction = predict_fraction(data, view, slots)
            candidate_predictions.append(prediction)
            candidate_scores.append(common.pearson(truth[train_idx, DXY], prediction[train_idx, DXY]))
            candidate_names.append({
                "kind": "fractional_radial_template",
                "slot_indices": list(slots),
                "radial_fractions": [float(FRACTIONS[item]) for item in slots],
            })
        # Include the named geometry rules in the training-only choice. In
        # particular, exact first-two-plus-farthest is not always representable
        # by a coarse six-slot fractional grid when many hits are available.
        for strategy, prediction in view_predictions.items():
            if strategy == "all_available":
                continue
            candidate_predictions.append(prediction)
            candidate_scores.append(common.pearson(truth[train_idx, DXY], prediction[train_idx, DXY]))
            candidate_names.append({"kind": "named_geometry_rule", "strategy": strategy})
        best_index = int(np.nanargmax(candidate_scores))
        best_prediction = candidate_predictions[best_index]
        winner = candidate_names[best_index]
        label = "training_optimal"
        optimal_rules[view] = {
            **winner,
            "training_dxy_pearson_r": float(candidate_scores[best_index]),
            "validation_dxy_pearson_r": common.pearson(
                truth[val_idx, DXY], best_prediction[val_idx, DXY]
            ),
        }
        append_correlations(
            rows, truth, best_prediction, val_idx,
            study="detector_view", view=view, strategy=label,
        )
        saved[f"{view}__training_optimal"] = best_prediction[val_idx]

        if view == "outer_only":
            # Fixed-width physical pT bins: no quantile bins and no smoothing.
            edges = np.arange(0.0, 201.0, 25.0)
            energy_predictions = {**view_predictions, "training_optimal": best_prediction}
            for strategy, prediction in energy_predictions.items():
                for bin_index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
                    mask = (pt[val_idx] >= low) & (pt[val_idx] < high if bin_index < len(edges) - 2 else pt[val_idx] <= high)
                    chosen = val_idx[mask]
                    append_correlations(
                        rows, truth, prediction, chosen,
                        study="energy", view=view, strategy=strategy,
                        pt_bin=f"{low:.0f}-{high:.0f}",
                    )

    # Remove progressively more inner detector material. The optimized rule
    # above stays frozen; this sweep compares geometry-only rules directly.
    cutoffs = common.load_cutoffs()
    sweep_strategies = (
        "all_available", "innermost_3", "outermost_3", "shortest_span_3",
        "widest_separated_3", "max_xy_area_3", "first_2_plus_farthest",
    )
    for cutoff in cutoffs:
        for strategy in sweep_strategies:
            prediction = predict_strategy(data, "all_detector", strategy, cutoff, indices=val_idx)
            append_correlations(
                rows, truth, prediction, val_idx,
                study="radius_sweep", view="radius_cut", strategy=strategy, cutoff=cutoff,
            )

    output = common.RESULTS_DIR / "hit_feeding_correlations.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "hit_feeding_predictions.npz", **saved)
    with (common.RESULTS_DIR / "hit_feeding_optimal_rules.json").open("w") as handle:
        json.dump(optimal_rules, handle, indent=2)

    outer_rows = [
        row for row in rows
        if row["study"] == "detector_view" and row["detector_view"] == "outer_only"
        and row["parameter"] == "pca_dxy"
    ]
    print("Outer-only held-out d0 correlations:")
    for row in sorted(outer_rows, key=lambda item: item["pearson_r"], reverse=True):
        print(f"  {row['strategy']:30s} r={row['pearson_r']:.4f}  n={row['n_validation']}")
    print("Training-selected radial rules:")
    for view, rule in optimal_rules.items():
        selection = rule.get("strategy", rule.get("radial_fractions"))
        print(f"  {view:12s} selection={selection} validation r={rule['validation_dxy_pearson_r']:.4f}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
