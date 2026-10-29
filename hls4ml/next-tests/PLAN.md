# Next tests: inner hits, the two detector views, and the d0 / z0 limit

Goal: find out whether d0 (and z0) can be measured better than the current nets on the outer-tracker truth hits, and if so
with which inputs. Every test below has a baseline, a success criterion and a decision it feeds.

## Where we stand (truth hits, outer tracker only)

| | d0 1σ resolution, displaced test | barrel | z0 1σ resolution, prompt test | barrel |
|---|---|---|---|---|
| FastFit | 51.1 µm | 16.3 | 112.3 µm | 24.5 |
| 2-innermost-hit fits alone (classic.py) | 42.5 | 13.4 | 74.5 | 13.6 |
| 16×16, FastFit + xy offsets (`ff_xy`) | **35.3** | 13.0 | 112.8 | 24.6 |
| 16×16, FastFit + z offsets (`ff_z`) | 40.4 | 16.3 | 75.8 | 14.1 |
| 16×16, FastFit + inner-hit fits (`ff_cl`) | 35.7 | 13.1 | **73.4** | 14.9 |
| 128×128, FastFit + inner-hit fits | 35.1 | 13.1 | | |

Sources: `fpga-config/tables/results.json` (fixed point), `fpga-config/tables/tiers.tex`.

What this already tells us:

- **The two views are independent.** d0 is helped only by the xy (r-φ) offsets, z0 only by the z (r-z) offsets; the other view's
  offsets do nothing (d0 with z offsets = FastFit-only net; z0 with xy offsets = FastFit). The fit errors are uncorrelated
  between views: |corr| ≤ 0.07 for every pair, d0-z0 +0.018 (`split-vs-3d/tables/corr.tex`). A joint 3D fit moves d0 by a
  median 0.02 µm from the split fit (`split-vs-3d/summary.tex`).
- **Everything stops at about 35 µm for d0.** Nets from 16×16 to 128×128 and large BDTs reach the same width on the same
  inputs, and the offsets are lossless (every hit can be rebuilt from FastFit + offsets). So either 35 µm is the limit of
  these hits, or no model has found a better function of them yet. Phase 1 decides which.

## Physics picture

- Each layer's material (silicon, supports) gives the particle a small random angular kick (multiple Coulomb scattering,
  size ∝ 1/p, larger for longer paths through material, i.e. larger |η|). The real path is a helix with a small bend at
  every layer, so no single helix passes through all hits; the best-fit helix sits a few µm from each of them, the first hit
  included (slot 1 xy offset on real prompt tracks: 16th / 50th / 84th percentile −3.1 / −0.3 / +1.0 µm).
- Kicks accumulate outward, and d0 is an extrapolation to the beamline, so outer hits carry more scattering and a longer
  lever arm. That is why the inner hits carry the most d0 signal.
- Material inside the first outer-tracker layer (beam pipe, inner tracker) kicks the track before any hit we use. No method
  that only sees outer-tracker hits can undo that kick: it sets a floor (Phase 0.3).
- The **r-φ view** (looking along the beam: a circle) gives c (pT), φ, d0. The **r-z view** (unrolled along the arc length s:
  a straight line z = z0 + s·tan λ) gives η, z0. Scattering kicks in the two views are independent random angles, which is
  why the errors do not correlate.

## Rules for every test

- Data: the leak-free sets in `fpga-config/data/` (flat ±2 mm d0, re-propagated hits, z-mirrored copies). New per-track
  features are appended as X columns 63+ (as `classic.py` appends 59-62), new input sets added to `SETS` in `fpga-config/train.py`.
- Training: the fpga-config recipe (Gaussian NLL, AdamW, one-cycle, 300k steps, 3 learning rates × 3 seeds, best holdout
  checkpoint). Sizes 16×16 and 64×64.
- Scores: 1σ resolution all η and barrel; tail fraction (|error| > 3 FastFit 1σ resolutions); slope on real prompt tracks; d0 on the
  displaced test and on real prompt tracks, z0 on the prompt test. Fixed point for anything that becomes an FPGA candidate.
- **Success:** ≥ 3% lower 1σ resolution, or a lower tail fraction, beyond the seed-to-seed spread (≈ 0.2-0.5 µm), on the holdout
  first and then confirmed once on the test set.

## Phase 0: diagnostics (no training, CPU, ~half a day)

**0.1 Error budget.** Break the current best d0 and z0 errors (core and tails) down by true pT, |η|, number of hits, which
layers are missing, and barrel vs disk hits. Compare with the 2-innermost-hit fit in each bin.
→ Decides whether the remaining error and the tails sit in a population a targeted feature could fix.

**0.2 View independence for the nets.** Correlation of the chosen nets' d0 and z0 errors per track, overall and per |η|
region. In the endcap the r-z fit uses the arc length from the r-φ circle, so some coupling is possible there.
→ Confirms (or limits to the barrel) treating the views as separate problems.

**0.3 Floor from material before the first hit.** d0 from a circle through the 2 innermost hits using the *true* curvature
(`truth.py` has the true c) instead of FastFit's: removes curvature error, leaves position and early-scattering error.
→ A lower bound for any inner-hit method; if it is close to 35 µm there is little left to gain.

## Phase 1: the best classical estimate in each view (no training, CPU, ~1 day)

**1.1 r-φ: scattering-weighted circle fit.** Measure the scattering covariance of the xy hit residuals with respect to the
*true* helix on the training tracks (true c, φ, d0 are known), binned in pT and |η|. Refit each track by generalized least
squares with that covariance → d0, φ, c and their σ.

**1.2 r-z: scattering-weighted line fit.** The same for the z residuals against s → z0, tan λ.

→ **Gate for Phase 2.** If the weighted fits land at ~35 µm (d0) / ~74 µm (z0), the nets are at the limit of these hits and
Phase 2 can only make nets cheaper. If they do clearly better, signal is left, and their outputs become inputs (2.G).

## Phase 2: view-pure input representations (training, one GPU batch)

One net per target, fed only its own view. r-φ nets: d0 (also φ and pT if a set wins). r-z nets: z0 (also η).

| Set | r-φ inputs (d0) | r-z inputs (z0) | Idea |
|---|---|---|---|
| A | c, φ, d0 + xy offsets + mask | η, z0 + z offsets + mask | baseline, view-pure: does dropping the other view cost anything? |
| B | A with offsets × pT | A with offsets × p | put scattering on one scale (deflection ∝ 1/p); the net does not have to learn the multiply |
| C | A + kink angle per layer (direction change between consecutive hit triplets) | A + kink in s-z | hand the per-layer kick to the net directly |
| D | offsets relative to the circle through hits 1-3 (instead of FastFit's) | offsets relative to the line through hits 1-2 | outer offsets then measure how far the track wandered after the inner layers |
| E | A + degree-2 products of the inner 3 offsets and c | same in z | literal kernel features |
| F | c, φ, d0 + hits 1-3 offsets + kinks only | same in z | do the outer hits matter at all? (fewer inputs, cheaper on the FPGA) |
| G | A + Phase 1.1 d0 and σ | A + Phase 1.2 z0 and σ | only if Phase 1 beats the nets |

Size of the batch: up to 7 sets × 2 sizes × 9 runs per target (≈ 250 small nets for d0 and z0 together).
→ Picks the cheapest input set that reaches the best width; anything that beats 35.3 µm (d0) or 73.4 µm (z0) by the
success criterion goes to fixed point and Phase 4.

## Phase 3: separate vs joint learning (training, small)

**3.1** One net with two outputs (d0, z0) on both views vs two view-pure nets of the same total DSPs.
→ Expect no gain from sharing (errors uncorrelated); if confirmed, the FPGA design keeps one small net per view.

**3.2** If Phase 0.2 finds coupling in the endcap: add the r-φ circle's φ and c to the r-z net there only.

## Phase 4: robustness (before any result counts)

**4.1 Real stubs.** All of the above uses truth hits (scattering only, no measurement error). With stubs, r-φ is measured to
~25-30 µm and z only to ~0.4 mm (PS) or ~1.4 cm (2S), and tilted barrel modules mix r and z, which couples the two views.
The inner-hit advantage may shrink. Needs a stub-level sample and an error model; every winner from Phases 1-3 is retrained
and rescored there.

**4.2 Trigger metric.** For the winners, the fraction of displaced tracks above a |d0| cut vs the fraction of prompt tracks
above it (efficiency vs fake rate), and the same with |d0|/σ using the nets' own σ.

## Results so far (2026-10-28, lnx4555; full tables in results/phase01.txt, results/phase2.txt)

**Phase 0/1** (`phase01.py`):
- Views independent for the nets too: corr(d0 error, z0 error) = −0.004 (|corr| ≤ 0.06 in every |η| region).
- An xy offset moves d0 the opposite way for the two charges: a linear fit on unsigned offsets gains nothing (51.7 µm);
  multiplied by the charge sign, 39.7 µm.
- Barrel: the net equals the best linear per-bin fit (13.1 µm both). The net's gain over linear is in the endcap (79.5 vs
  98.1), at pT < 30 GeV (104 vs 128) and on 3-4-hit tracks. z0: net 72.8, linear 74.0, 2-hit line 74.5: at its limit.
- Hits sit 26 / 46 / 79 / 99 / 119 / 115 µm (1σ, slots 1-6) from the true helix: scattering accumulates outward.
- Floors with the true helix: 2 innermost hits + true curvature 31.6 µm (barrel 11.8); innermost hit + true curvature and
  direction 25.5 (8.7); the net 35.2 (13.1). A better curvature is worth up to ~10% on d0.

**Phase 2** (`features.py`, `train_views.py`, `analyze_phase2.py`; 360 nets, 18 min on the two GPUs): no input set
reaches the success criterion. d0, displaced test, 1σ resolution, 3-seed mean ± sd:

| | old_cl (pick) | A signed | A_pure | B mom. | C kinks | D inner line | E products | F inner only | ALL |
|---|---|---|---|---|---|---|---|---|---|
| 16×16 | 35.7 ± 0.3 | 35.3 ± 0.1 | 36.4 ± 0.2 | 36.4 ± 0.1 | 35.5 ± 0.1 | 36.1 ± 0.3 | 36.0 ± 0.2 | 35.3 ± 0.3 | 35.1 ± 0.4 |
| 64×64 | 35.1 ± 0.1 | 35.1 ± 0.2 | 36.8 ± 0.3 | 35.4 ± 0.1 | 34.8 ± 0.2 | 34.9 ± 0.1 | 34.9 ± 0.3 | 34.7 ± 0.1 | 35.6 ± 0.2 |

z0, prompt test: every set 74.0-76.6 µm; the pick (old_cl) is still best (74.0 at 64×64, 74.2 at 16×16).

- Representation does not move the limit: all sets within ~1 µm (≈3%), endcap / low-pT / few-hit populations included.
- Inner hits only (F) is as good as all hits: the outer hits add nothing to d0 or z0 beyond the inner 3.
- Strictly view-pure nets are worse (d0 without η: +1-1.7 µm; z0 without c, φ, d0: +1.3 µm at 16×16): the errors are
  independent, but η (geometry, material path) is needed as context for d0, and c (momentum) for z0.
- Charge-signed offsets help the 16×16 slightly (36.4 → 35.3 vs unsigned); larger nets learn the sign themselves.
- The current pick (FastFit + 4 inner-hit fits, 9 inputs) remains the best value per input.

Next: the one lever left on truth hits is curvature (floor above). Oracle test first: add the true curvature as an input to
the d0 net; if it gains, feed the pT net's corrected curvature instead.

## Order and cost

1. Phase 0 and Phase 1 (CPU, about 1.5 days): decide whether any headroom exists.
2. Phase 2 (one GPU batch) and Phase 3.1 (small): decide the inputs and the net layout.
3. Phase 4.2 on the winners (CPU, hours); Phase 4.1 when stub data exists.

## Rounds 1-5: the shape per view, loss, depth (2026-10-28/29, lnx4555; results/round{2..5}.txt, train2.py)

d0, displaced test, 1σ resolution, 3-seed mean (fixed point for 16×16):

| d0 net | Gaussian | Laplace |
|---|---|---|
| 64×64 pick (old_cl) | 35.1 | 34.7 |
| 64×64 + true curvature / + true φ (oracles) | 30.7 / 14.7 | |
| 64×64 + predicted curvature (64×64 pT net on all hits, float) | 34.9 | 34.2 |
| 16×16 pick | 35.7 | 34.8-35.3 (two rounds) |
| 16×16 + predicted curvature, 64×64 float pT net on all hits | 34.8 | 34.5 |
| 16×16 + predicted curvature, 16×16 pT net on the pick's 9 inputs | 35.0 | 35.4 |
| 16×16 + predicted curvature, the FPGA pT net (8×8 on ff_local) | 35.3 | 34.7 |

z0 (prompt test): true η gives 36.6, predicted η nothing; every realistic variant 73.6-75.0 (16×16 fixed: Gaussian 76.8,
Laplace 75.2).

- The direction at the inner hits is the lever (true φ halves d0, true η halves z0), but what the hits miss of it is the
  scattering before the first hit: predicted φ / η (24% / 14% better than FastFit) add nothing.
- Chaining the FPGA pT net into the d0 net: 34.8 → 34.7 with Laplace, within noise. Not worth the wiring.
- Depth (3 layers) and 3-seed ensembles: ≤ 0.3 µm.
- Laplace loss instead of Gaussian: 0.4-0.9 µm better on d0 in every round, and z0 fixed point 76.8 → 75.2. Free (training only).

Conclusion: on truth hits d0 ≈ 34.5-35 µm and z0 ≈ 74 µm are the limit of the outer-tracker hits; separating the views
further gains nothing. Keep the pick, train it with the Laplace loss. Next lever: direction information the hits lack
(stub bend, Phase 4.1).
