# How the current implementation selects track hits

This note documents the code as it exists now. The most important limitation
is that this is **hit fitting, not hit finding**: the input CSV already assigns
each hit to a simulated track with `(event, sim_idx)`. The implementation does
not search a detector layer for the hit most compatible with a projected track,
resolve hits from different tracks, or score competing hit candidates.

## Direct answer for the Kasa fit

The Kasa fit uses **all hits that survive preprocessing and the requested
radius cutoff**. Kasa itself does not select one hit from a layer, reject an
outlier, or choose the hit closest to its fitted circle.

For the usual outer-only run (`cutoff = 19.4994 cm`), the path is:

1. The CSV has already associated hits with a track.
2. For each outer layer, preprocessing prefers its lower-sensor hit
   (`is_lower == 1`). If the layer has no lower-sensor hit, preprocessing uses
   the smallest-`hit_index` outer hit in that layer.
3. Hits inside `19.4994 cm` are removed.
4. Every remaining hit is passed together to `algebraic_seed(hits)`, the Kasa
   implementation.

So if a track has one retained hit in each of six outer layers, Kasa fits all
six points at once. It does not choose three of the six. If only three survive,
it fits those three; with fewer than three, it cannot make a circle fit.

There is one implementation caveat: preprocessing does not deduplicate the
preferred lower-sensor rows. If two rows in one track/layer are both marked
`is_lower == 1`, both currently reach Kasa and that layer contributes twice.

### What “upper/lower” looks like in the current CSV

An audit of the current `full_hits_long.csv` shows that outer (`hit_type == 4`)
rows have only these two flag combinations:

| `is_lower` | `is_upper` | Meaning |
|---:|---:|---|
| `1` | `0` | Lower sensor |
| `0` | `1` | Upper sensor |

There is no third sensor-side category and no outer row marked as both or
neither. However, “one layer” can contain more than one hit position. The file
has track/layer groups with multiple module IDs, as well as groups with multiple
lower rows from the same module. Thus upper/lower describes the sensor side; it
does not uniquely identify one hit within the whole layer.

In the current file, 15,902 of 135,027 outer track/layer groups have more than
one lower row. Because the cleaner retains every lower row, these groups give
Kasa multiple points from the same nominal layer. At the outer-only cutoff the
compact data contains only `hit_type == 4`, but individual tracks can contain
as many as 12 retained hits rather than a strict maximum of six.

### What Kasa does with those hits

For every supplied point `(x_i, y_i)`, it solves one unweighted algebraic
least-squares problem:

```text
x_i^2 + y_i^2 + a*x_i + b*y_i + c = 0
```

The coefficients give the circle center and radius, which are converted to
curvature, `phi`, and `d0`. The same complete hit list is then used for a
second unweighted least-squares fit of `z` against arc length to obtain `eta`
and `z0`. There are no per-hit uncertainties or layer weights in this Kasa
implementation. The code is
[`algebraic_seed()` in scripts/helix_fit.py](../scripts/helix_fit.py).

The later “circle ensemble” benchmark is different from the single Kasa fit:
it deliberately creates additional leave-one-out and three-consecutive-hit
Kasa fits as model features. Its primary/global Kasa fit still uses all
selected hits.

## Selection flow

```text
raw CSV rows
    |
    | keep hit_type 0 (pixel) or 4 (outer tracker)
    v
choose measurements within each (event, sim_idx, layer)
    |-- pixel: first hit_index
    `-- outer: lower-sensor hit(s), or first hit_index as fallback
    |
    | sort each track's retained hits by measured radius r
    v
tracks.npz
    |
    | take the requested track's [offset_start:offset_stop] slice
    | keep every row whose r >= cutoff
    v
hits supplied to the selected fitter/model
```

The two selection stages are separate: `prepare_dataset.py` makes the persistent
cleaned data set once, while `common.track_hits()` applies a radius requirement
whenever a benchmark or model requests one track.

## 1. Cleaning the raw rows

The cleaning logic is in
[`scripts/prepare_dataset.py`](../scripts/prepare_dataset.py), function
`clean_hits()`.

First, it discards every hit whose `hit_type` is not `0` or `4`:

- `hit_type == 0`: pixel hit.
- `hit_type == 4`: outer-tracker hit.

It then selects hits independently for each key
`(event, sim_idx, layer)`:

| Detector hit type | Current rule within a track/layer |
|---|---|
| Pixel (`0`) | Sort pixel rows by `hit_index` and retain the first row. |
| Outer tracker (`4`) | Retain the row(s) with `is_lower == 1`. |
| Outer tracker with no lower-sensor row | Sort that layer's outer rows by `hit_index` and retain the first as a fallback. |

This means “first” refers to the smallest `hit_index`, not the smallest radius,
best residual, or highest-quality measurement.

The inner pixel detector does not have one physical sensor covering an entire
layer; a layer contains many modules. For one track, the raw CSV usually has
one pixel row in a given layer, but not always. In the current data, 84,749 of
87,171 pixel track/layer groups have one row, while 2,422 have two to four raw
rows. There are also 152 pixel track/layer groups spanning more than one module
ID. Pixel rows are marked neither upper nor lower (`is_lower = is_upper = 0`),
so the upper/lower rule does not apply. The cleaner resolves every such case by
retaining only the smallest-`hit_index` row for the entire track/layer, without
using module identity or geometric fit quality.

That first-index rule is an implementation choice, not a requirement of Kasa
or detector geometry. It is also not identical to choosing the smallest `r`:
among the 2,422 pixel track/layer groups with multiple rows, the two choices
differ in 1,174 groups. That is 1.35% of all pixel track/layer groups. For those
1,174 groups, the median radius difference is about 0.50 cm, with a small tail
above 12 cm. Therefore the choice can affect individual fits even though it
touches a small fraction of the full pixel sample. Choosing minimum `r` would
be another heuristic, not automatically the physically correct resolution;
a stronger policy would distinguish multiple steps in one module from genuine
measurements in overlapping modules and use appropriate uncertainties.

### Important exact behavior

The pixel and fallback branches explicitly deduplicate on
`(event, sim_idx, layer)`. The lower-sensor branch does **not** call
`drop_duplicates`, so if the source CSV contains multiple rows marked
`is_lower == 1` for the same track and layer, the current implementation keeps
all of them. In the usual data this is intended to represent one lower-sensor
measurement per outer layer, but the code does not enforce that invariant.

After cleaning, rows are grouped by `(event, sim_idx)`, sorted in increasing
`r`, and stored in `data/tracks.npz`. Each stored hit has these columns:

```text
0: x    1: y    2: z    3: r    4: hit_type    5: layer
```

`hit_index` and `is_lower` are used during cleaning but are not saved in the
compact hit array.

## 2. Choosing which layers remain at a radius cutoff

The runtime selection is implemented in
[`scripts/common.py`](../scripts/common.py), function `track_hits()`:

```python
start, stop = data["offsets"][index : index + 2]
hits = data["hits"][start:stop]
return hits[hits[:, 3] >= cutoff]
```

Therefore the rule is exactly:

> For the requested, already-associated track, keep every cleaned hit whose
> measured cylindrical radius `r` is greater than or equal to the cutoff.

The code does not directly request layer numbers. The cutoff values are placed
halfway between the **mean radii** of adjacent `(hit_type, layer)` groups, as
computed during data preparation. With the current metadata, the relevant
values are:

| Cutoff (cm) | Intended retained region |
|---:|---|
| `0.0000` | All cleaned pixel and outer hits. |
| `4.6209`, `8.3422`, `12.6019` | Progressively remove inner pixel layers. |
| `19.4994` | Outer tracker only; it lies between pixel layer 4 and outer layer 1. |
| `30.5615`, `44.3939`, `60.3366`, `77.3509`, `97.1550` | Progressively remove outer layers from inside to outside. |

These numbers come from [`data/radius_cutoffs.json`](../data/radius_cutoffs.json).
Because selection uses each hit's actual `r`, a cutoff is a radial decision,
not a strict `layer >= N` comparison.

## 3. How each current method consumes the selected hits

All selected arrays remain in increasing-radius order because they were sorted
before storage and Boolean filtering preserves that order. Some fitters sort by
`r` again defensively.

| Implementation | Which of the selected hits it uses |
|---|---|
| Algebraic/Kasa circle | All selected hits. A fit requires at least three. |
| Iterated EKF | All selected hits, in increasing `r`, on each pass. Its initial algebraic seed also uses all selected hits. |
| Sequential outer EKF | The three innermost selected hits form the seed; only later selected hits are used as Kalman updates. Seed hits are not counted again as updates. |
| Raw-hit learned calibrator | Up to 16 selected hits are placed into fixed slots in radial order, with `(x, y, z, r, occupied)`, followed by the algebraic fit, fit-valid flag, and hit count. It raises an error if a track has more than 16 selected hits. |
| Circle ensemble | Uses the all-hit circle, every leave-one-out fit (when there are at least four hits), and every consecutive three-hit window in radial order. |
| All-distinct-triplets model | Tries every combination of three selected outer hits, but accepts a triplet only if its three `layer` values are distinct. Failed geometric fits are omitted. |

Relevant implementations are
[`scripts/helix_fit.py`](../scripts/helix_fit.py),
[`scripts/train_dxy_calibrator.py`](../scripts/train_dxy_calibrator.py),
[`scripts/benchmark_outer_circle_methods.py`](../scripts/benchmark_outer_circle_methods.py),
and
[`scripts/benchmark_all_triplets_dxy.py`](../scripts/benchmark_all_triplets_dxy.py).

## Fit failures and fewer than three hits

Geometric circle/helix fitting needs at least three hits. `run_sweep.py` skips
tracks below that threshold and leaves their fitted values as `NaN`. Other
benchmark scripts catch the corresponding `FitError` and likewise leave no
geometric prediction.

The learned calibrator behaves differently: it still creates a feature row for
a track with fewer than three hits. The raw hit slots and hit count remain
available, while the five algebraic-fit fields are set to zero and the
fit-valid flag is set to zero. Consequently the learned model can emit a
prediction even when a geometric fit is unavailable.

## What is not implemented

There is currently no layer-level candidate association such as:

- propagate a seed to a detector surface;
- open a search window in `(phi, z)`;
- rank multiple candidates by residual or chi-square;
- reject a hit based on detector quality flags;
- resolve shared hits between tracks; or
- stop after a configurable number of missing layers.

The EKF does cap an oversized innovation at five sigma, but it scales the
innovation rather than dropping that already-associated hit. So it is a robust
fit update, not a hit-selection decision.

## Short version

For each truth-associated track, the preparation step keeps one first-index
pixel hit per layer and prefers lower-sensor outer hits (with a first-index
fallback). Runtime code then keeps all of those cleaned hits with
`r >= cutoff`. The chosen fitting method decides only how to combine the
remaining radially ordered hits; it does not search the layer for new hits.
