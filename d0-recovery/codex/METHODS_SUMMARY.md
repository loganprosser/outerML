# Outer-only d0 methods: concise summary

## Evaluation used throughout

- Target: simulated `pca_dxy` (`d0`). Primary metric: Pearson correlation.
- Data: 22,512 tracks; 4,562 validation tracks from 1,436 completely held-out
  events. No event overlaps training and validation.
- Outer-only means using only Outer Tracker hits, beginning near 24 cm radius.
- Unless stated otherwise, results cover all 4,562 validation tracks and use
  no inner hits, truth inputs, or other tracks in the event.
- These are fits of already-associated simulated hits, not track finding.

## Deterministic fits and hit combinations

| Method | What is fit | Outer-only d0 Pearson r | Conclusion |
|---|---|---:|---|
| Kasa baseline | One algebraic circle using all retained outer hits, plus z versus arc length | 0.0983 | Standard geometric baseline |
| Orthogonal circle | Minimizes radial distance to one circle instead of Kasa's algebraic residual | 0.0984 | No improvement |
| Sequential EKF | Seeds on the three nearest outer hits and Kalman-updates later hits | 0.035-0.046 | Worse than all-hit Kasa without a real material/covariance model |
| Three nearest hits | Kasa using the three smallest-radius outer hits | 0.1057 | Small improvement |
| Three farthest hits | Kasa using the three largest-radius outer hits | 0.0173 | Worst three-hit choice |
| Shortest-span three | Three hits with minimum radial span | 0.0485 | Insufficient curvature leverage |
| Widest-separated three | Maximizes the smaller radial gap, then total span | 0.1046 | Wide separation alone is not optimal |
| Maximum-area three | Maximizes transverse triangle area | 0.1046 | Essentially identical to widest separation |
| Two nearest + farthest | Two smallest-radius outer hits plus the largest-radius hit | **0.1443** | Best deterministic subset, but deliberately discards other layers |

The three-hit rule was selected using training events and frozen before
validation. It is not the normal all-layer fit. Its gain comes from retaining
near-beamline intercept information while using one distant hit for curvature.

### Sensor-side preferences while retaining every layer

The normal per-layer policy prefers the lower sensor and falls back to the
upper sensor. An exhaustive training search tested all 64 fixed upper/lower
preference patterns across six layers, always using one measurement from every
available outer layer and falling back to the other sensor side. Each of the
64 patterns was scored the same way as the deterministic circle fits above:
select one `(x, y)` hit per layer under that pattern, fit a single algebraic
(Kasa) circle to those points, and take the transverse `d0` implied by the
fitted circle. This is a training-set search only (`train_idx`); the winning
mask was then re-run once on the held-out validation split.

Only the two all-layer baselines and the training-optimal mask were actually
scored on validation:

| All-layer policy | Validation r |
|---|---:|
| Lower preferred in all six layers | 0.0971 |
| Upper preferred in all six layers | 0.0976 |
| Training-optimal pattern: upper, lower, upper, upper, upper, lower | 0.0976 |

The other 61 patterns were scored on training data only, as part of the
search that picked the mask above. Ranked by training Pearson r, all 64
patterns:

| Rank | Layers 1-6 | Training r |
|---:|---|---:|
| 1 | upper lower upper upper upper lower (training-optimal) | 0.12123 |
| 2 | upper lower upper lower upper lower | 0.12123 |
| 3 | upper lower upper upper lower lower | 0.12123 |
| 4 | upper lower upper lower lower lower | 0.12122 |
| 5 | upper lower upper upper upper upper | 0.12122 |
| 6 | upper lower upper lower upper upper | 0.12122 |
| 7 | upper upper upper upper upper lower | 0.12122 |
| 8 | upper upper upper lower upper lower | 0.12122 |
| 9 | upper lower upper upper lower upper | 0.12122 |
| 10 | upper lower upper lower lower upper | 0.12121 |
| 11 | upper upper upper upper lower lower | 0.12121 |
| 12 | upper upper upper lower lower lower | 0.12121 |
| 13 | upper upper upper upper upper upper | 0.12121 |
| 14 | upper upper upper lower upper upper | 0.12121 |
| 15 | upper upper upper upper lower upper | 0.12120 |
| 16 | upper upper upper lower lower upper | 0.12120 |
| 17 | upper lower lower upper upper lower | 0.12120 |
| 18 | upper lower lower lower upper lower | 0.12120 |
| 19 | upper lower lower upper lower lower | 0.12119 |
| 20 | upper lower lower lower lower lower | 0.12119 |
| 21 | upper lower lower upper upper upper | 0.12119 |
| 22 | upper lower lower lower upper upper | 0.12119 |
| 23 | upper upper lower upper upper lower | 0.12119 |
| 24 | upper upper lower lower upper lower | 0.12118 |
| 25 | upper lower lower upper lower upper | 0.12118 |
| 26 | upper lower lower lower lower upper | 0.12118 |
| 27 | upper upper lower upper lower lower | 0.12118 |
| 28 | upper upper lower lower lower lower | 0.12118 |
| 29 | upper upper lower upper upper upper | 0.12117 |
| 30 | upper upper lower lower upper upper | 0.12117 |
| 31 | upper upper lower upper lower upper | 0.12117 |
| 32 | upper upper lower lower lower upper | 0.12116 |
| 33 | lower lower upper upper upper lower | 0.12045 |
| 34 | lower lower upper lower upper lower | 0.12045 |
| 35 | lower lower upper upper lower lower | 0.12044 |
| 36 | lower lower upper lower lower lower | 0.12044 |
| 37 | lower lower upper upper upper upper | 0.12043 |
| 38 | lower lower upper lower upper upper | 0.12043 |
| 39 | lower upper upper upper upper lower | 0.12043 |
| 40 | lower upper upper lower upper lower | 0.12043 |
| 41 | lower lower upper upper lower upper | 0.12042 |
| 42 | lower lower upper lower lower upper | 0.12042 |
| 43 | lower upper upper upper lower lower | 0.12042 |
| 44 | lower upper upper lower lower lower | 0.12042 |
| 45 | lower upper upper upper upper upper | 0.12042 |
| 46 | lower upper upper lower upper upper | 0.12042 |
| 47 | lower lower lower upper upper lower | 0.12041 |
| 48 | lower lower lower lower upper lower | 0.12041 |
| 49 | lower upper upper upper lower upper | 0.12041 |
| 50 | lower upper upper lower lower upper | 0.12041 |
| 51 | lower lower lower upper lower lower | 0.12040 |
| 52 | lower lower lower lower lower lower | 0.12040 |
| 53 | lower lower lower upper upper upper | 0.12040 |
| 54 | lower lower lower lower upper upper | 0.12040 |
| 55 | lower upper lower lower upper lower | 0.12040 |
| 56 | lower upper lower upper upper lower | 0.12040 |
| 57 | lower lower lower upper lower upper | 0.12039 |
| 58 | lower lower lower lower lower upper | 0.12039 |
| 59 | lower upper lower upper lower lower | 0.12039 |
| 60 | lower upper lower lower lower lower | 0.12039 |
| 61 | lower upper lower upper upper upper | 0.12038 |
| 62 | lower upper lower lower upper upper | 0.12038 |
| 63 | lower upper lower upper lower upper | 0.12037 |
| 64 | lower upper lower lower lower upper | 0.12037 |

Full spread across all 64 patterns: training r from 0.12037 to 0.12123 (range
0.00086, mean 0.12081, stdev 0.00040) — under 1% relative spread, and the two
validated extremes (0.0971 vs 0.0976) differ by the same order. The only
structure in the ranking is layer 1: every pattern in the top half prefers
the upper sensor on layer 1, every pattern in the bottom half prefers lower
on layer 1; the other five layers are indistinguishable from noise. There is
no meaningful all-layer sensor-preference gain. Almost every layer
contains both sensor sides and their positions are very close.

A lower-radius failsafe can fill missing slots when fewer than three preferred
hits remain. It restores fit coverage, but not d0 information: at preferred
cutoffs of 77.4 and 97.2 cm it gives 100% coverage but only `r=0.016-0.017`.

## Learned methods

All successful learned methods are d0 calibrators built on circle-derived
geometry. None performs hit association, and none receives truth at inference.

| Method | Inputs/model | Outer-only d0 Pearson r | Result |
|---|---|---:|---|
| Ridge on global circle | Five Kasa helix parameters; linear ridge | 0.0979 | Cannot correct nonlinear/scattering effects |
| Histogram boosting on global circle | Five Kasa parameters | 0.5372 | Large nonlinear calibration gain |
| Raw hits + circle | Ordered outer `(x,y,z,r)` slots plus five Kasa parameters; histogram boosting | 0.5397 | Similar to global-circle boosting |
| Circle ensemble + histogram boosting | Global and orthogonal fits, leave-one-out fits, consecutive triplets, residual/spread summaries | 0.5535 | Moderate gain |
| Circle ensemble + Extra Trees | Same 50 circle-derived features; Extra Trees | 0.5900 | Strong baseline ensemble |
| Circle ensemble + Kalman states | Adds three sequential-EKF state variants | 0.5563 Hist / 0.5866 Extra Trees | Final EKF states alone do not help these models |
| NGBoost Normal/Laplace | Circle-ensemble features; predicts a distribution and uncertainty | 0.5750 / 0.5742 | Below Extra Trees at full coverage |
| XGBoost squared error | Original circle-ensemble feature table | 0.5923 | Slightly above Extra Trees |
| XGBoost absolute error | Original circle-ensemble feature table | 0.5968 | Small additional gain |
| XGBoost pseudo-Huber | Original circle-ensemble feature table | 0.6002 | Best loss on the original features |
| Extra Trees with all distinct-layer triplets | Adds every three-hit circle drawn from distinct outer layers | 0.5941 | Below robust XGBoost |
| XGBoost with all distinct-layer triplets | Same expanded triplet table with pseudo-Huber loss | 0.6052 | Previous best inclusive method |
| XGBoost + Kalman-inspired update features | Adds three EKF states plus inward/outward progressive circle states, state changes, and next-hit innovations | **0.6187** | **Best inclusive outer-only method** |

The Kalman-inspired extension has `r²=0.383`. Its gain over the otherwise
identical all-triplet XGBoost is `delta r=0.0135`, with a paired event-bootstrap
95% interval `[0.0061, 0.0212]`. Final EKF states alone change the result by
only `+0.0009`; nearly all of the gain comes from the progressive circle-state,
state-change, and next-hit-innovation features.

NGBoost can reach `r=0.641` only by retaining the 25% of tracks with the lowest
predicted uncertainty. That is a quality-selection result, not a full-coverage
improvement.

## High-pT and event-level specializations

These results use only tracks with true pT at least 130 GeV and therefore are
not comparable to the inclusive values above.

| Method on pT >= 130 GeV | Pearson r | Caveat |
|---|---:|---|
| Kasa all outer hits | 0.724 | Deterministic baseline |
| Extra Trees circle ensemble | 0.793 | Candidate track only |
| XGBoost all distinct-layer triplets | 0.801 | Best candidate-only high-pT result tested |
| XGBoost + Kalman-inspired update features | **0.817** | Best candidate-only high-pT result tested |
| Extra Trees circle ensemble + leave-one-track-out event vertex | **0.834** | Uses other outer-only tracks in the event and assumes a common prompt vertex |

The event-vertex method is the largest high-pT number, but it is not a safe
displaced-track result until trained and validated on genuinely displaced
tracks. The candidate is excluded from its own event-vertex estimate.

## Bottom line

- **Best inclusive, full-coverage, outer-only d0 method:** pseudo-Huber XGBoost
  with all distinct-layer triplets and Kalman-inspired update features,
  `r=0.6187`.
- **Best deterministic all-layer circle:** ordinary Kasa/orthogonal circle,
  about `r=0.098`.
- **Best deterministic subset:** two nearest plus farthest, `r=0.144`, but it
  intentionally does not use every layer.
- **Best high-pT candidate-only method:** all-triplet XGBoost with
  Kalman-inspired update features, `r=0.817`.
- **Best high-pT prompt-event method:** Extra Trees plus event vertex,
  `r=0.834`, with the common-vertex caveat.
- With full detector hits, the learned d0 calibrator reaches about `r=0.838`;
  this is not outer-only and is included only as an upper comparison.

The central result is that learning the pattern among many simple subset
circles recovers much more d0 information than changing the single-circle
objective. Final approximate Kalman states add almost nothing, but exposing
the sequential circle updates and innovations gives a small, statistically
resolved gain. No tested method makes low-pT outer-only d0 close to fully
recoverable.
