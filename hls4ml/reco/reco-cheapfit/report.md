# reco-cheapfit: a cheaper FPGA track fit from reco hits

Setting: the 12,126 muon test tracks, chosen clusters, class errors "cls+fpga", bias LUT (median error per charge x |eta| bin x |c| octile of 48,000 training fits), as reco-hitmodel.
1 sigma = (P84.13 - P15.87)/2 of the error (d0, phi, pT, eta on test_disp; z0 on test_prompt; d0, z0 in um, phi in mrad, pT = pT_est/pT_true - 1 in %, eta in 1e-4).
All numbers: `results.json` (made by `final.py` from `res_ab.json`, `res_c.json`, `res_d.json`; logs `run_ab.log`, `run_d.log`, `final.log`).

## 0. Baseline and its honest cost

Baseline = lin.py's recipe in `engine.py` (batched, analytic Jacobian): both sensors, seed from lin.seed, 2 Gauss-Newton steps, drop the hit with the largest chi2 if above 11, 1 more step.
Check: `test_engine.py` against `lin.fit_odr` on 200 tracks, max relative parameter difference 3e-5 (2 steps + removal) and 5e-6 (3 steps); `test_params.py`: conversion to FastFit parameters exact (1e-15).

| | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|
| reco-hitmodel README, converged R2 chosen cls+fpga + LUT | 94.85 | 1435 | 0.430 | 2.298 | 19.19 |
| this baseline (3 fixed steps, row "base" in `final.log`) | 96.31 | 1429.6 | 0.4350 | 2.316 | 19.16 |
| ratio | 1.015 | 0.996 | 1.012 | 1.008 | 0.998 |

Reproduced to 0.2 to 1.5 %: d0 is 1.5 % above the README, i.e. just outside the 1 % asked for. The README fit is the converged robust fit, mine is the fixed-step FPGA shape, so a small gap is expected; I did not try to close it. All ratios below are against this baseline.

Cost (`cost.py`, header lists every line item). Counted: every multiply of the Gauss-Newton path, sized for 12 hits (mean in the data is 10.4), symmetry and the structural zeros of the Jacobian used; division, reciprocal and sqrt = 4 mults; sin, cos, sinc and the derivative function by lookup table = 0; the per-hit 3x3 information matrix read from a table = 0; additions and the argmax = 0; seed (Kasa circle + z line) and bias LUT = 0 (the same for every variant). DSP = ceil(mults x 22/108).
Per hit per linearisation: 88 mults (position 5, Jacobian 7, arc-length elimination 25, normal matrix 35, gradient 16), arc-length update 11, chi2 pass 17; per solve 80 (LDL 5x5).
**Baseline: 3,876 mults = 790 DSP** (3 builds + 2 arc-length updates + chi2 pass + 3 solves). The old rough figure (150 mults/hit/step + 60, 3 steps) is 5,580 mults = **1,137 DSP** (lin.json). The rough figure over-counted by 1.4x. Not modelled: fixed-point widths (one 27x18 multiply per DSP48), pipelining, memory for tables.

## 1. Variants (all with the same LUT procedure; ratios to baseline in parentheses; full table in `final.log`)

Selected rows (sorted by DSP). "worst" = largest of the five ratios.

| variant | DSP | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|---|
| **baseline** 2 steps + removal (rebuild) + 1 step | 790 | 96.31 | 1430 | 0.4350 | 2.316 | 19.16 |
| a2 3 steps + removal + 1 step | 1048 | 96.23 (0.999) | 1428 (0.999) | 0.4343 (0.998) | 2.308 (0.996) | 19.17 (1.001) |
| a5 3 steps, no removal | 748 | 100.2 (1.040) | 1450 (1.015) | 0.4509 (1.037) | 2.387 (1.031) | 19.40 (1.012) |
| a3 2 steps, no removal | 490 | 100.4 (1.043) | 1451 (1.015) | 0.4517 (1.038) | 2.389 (1.031) | 19.40 (1.012) |
| a1 1 step + removal + 1 step | 532 | 101.2 (1.051) | 1516 (1.060) | 0.455 (1.046) | 2.427 (1.048) | 20.52 (1.071) |
| a4 1 step, no removal | 232 | 111.2 (1.154) | 1594 (1.115) | 0.496 (1.140) | 2.619 (1.131) | 21.65 (1.130) |
| b1 2 steps frozen matrix + removal (rebuild) | 626 | 96.84 (1.005) | 1455 (1.018) | 0.4404 (1.012) | 2.320 (1.002) | 19.51 (1.018) |
| b3 2 steps + removal as downdate | 614 | 96.36 (1.001) | 1430 (1.000) | 0.4345 (0.999) | 2.316 (1.000) | 19.16 (1.000) |
| **b2 2 steps frozen matrix + downdate** | **450** | 96.97 (1.007) | 1454 (1.017) | 0.4417 (1.015) | 2.317 (1.000) | 19.52 (1.019) |
| **b5 3 steps frozen matrix + downdate** | **545** | 95.15 (0.988) | 1439 (1.007) | 0.4318 (0.993) | 2.312 (0.998) | 19.27 (1.006) |
| b4 1 build, 1 step + downdate | 356 | 102.4 (1.063) | 1503 (1.052) | 0.460 (1.057) | 2.447 (1.057) | 20.62 (1.076) |
| c1 modules, both sensors combined, 2 steps + removal | 503 | 102.7 (1.066) | 1487 (1.040) | 0.4615 (1.061) | 2.429 (1.049) | 20.02 (1.045) |
| c2 stub modules (lower cluster + exact bend), 2 steps + removal | 503 | 103.6 (1.076) | 1472 (1.029) | 0.4582 (1.053) | 2.506 (1.082) | 19.98 (1.043) |
| c2 stub, 3 steps frozen + downdate | 388 | 104.2 (1.082) | 1482 (1.037) | 0.460 (1.057) | 2.503 (1.080) | 20.03 (1.046) |
| c2 stub, 2 steps, no removal | 345 | 104.3 (1.083) | 1475 (1.032) | 0.4642 (1.067) | 2.523 (1.089) | 19.97 (1.042) |
| d stub, gain tables (K), 2 pass, no removal | 169 | 204.7 (2.13) | 2989 (2.09) | 0.858 (1.97) | 4.57 (1.98) | 34.0 (1.77) |
| d stub, K + scattering, removal (K^-j tables) | 245 | 169.5 (1.76) | 2200 (1.54) | 0.767 (1.76) | 4.20 (1.81) | 28.1 (1.47) |

### a. Fewer steps
The third (post-removal) step and the second step both matter: 1 step + removal + 1 step costs 5 to 7 % in every parameter (a1), 1 step without removal 11 to 15 % (a4). More steps give nothing (a2: 0.996 to 1.001 of baseline for +33 % DSP). Removal is worth 4 % in d0 and 3 % in pT here (a3 vs baseline); the 20 % quoted for the stated errors shrinks with class errors.

### b. Frozen matrix and downdate (this is the saving that works)
Frozen matrix = Jacobian and the eliminated per-hit weights from the first linearisation, reused; later steps only recompute the residuals and the gradient (21 mults/hit instead of 88+11). Removal as downdate = the hit's stored normal-matrix block and gradient are subtracted (no rebuild; implementation: `engine.fit(..., tail="downdate")`).
Downdate alone (b3) is free accuracy-wise (ratios 0.999 to 1.001, bootstrap) and saves 176 DSP. Frozen matrix costs 0 to 2 % (b1/b2); a third frozen step (b5) recovers it for 95 DSP. In `cost.py` the downdate pass re-uses the position and chi2 pass; the 5x5 solve is still done 3 times.

### c. Module as one measurement (6 measurements instead of 12)
`modules.py`: the upper hit is moved onto the lower sensor's plane along the seed direction, h_u' = h_u - l t/(n.t), then W_m = W_l + W_u and h_m = W_m^-1 (W_l h_l + W_u h_u'). c1 uses both full hits (needs the upper cluster itself); **c2 is the L1-stub form**: the lower cluster in 3D plus the bend, i.e. x_u = x_l + bend along the pitch axis, only where the stub's degraded bend identifies the half strip exactly (`bendflag.npz`, 72 % of stubs); otherwise the module is the lower cluster alone; the upper strip-axis coordinate is not available (rank-1 information along the pitch axis). The bend as a direction measurement on its own is not used (0.02 rad against the seed's 1e-3 rad); this is a choice, not a test.
Cost counted: 6 modules x 68 mults for the combination (transport 15 incl. one division, two 3x3 matrix-vector products 18, 3x3 solve about 35; W_l, W_u, n from tables), added to a 6-measurement fit. Result: **7 to 8 % worse in d0 and pT, 3 to 5 % in z0, phi, eta** (c2, bootstrap d0 1.076 [1.065, 1.087], pT 1.082 [1.073, 1.092]), at 503 DSP with rebuild, 388 DSP with 3 frozen steps + downdate. This is no cheaper than b2/b5 at the same accuracy, so in this study the stub form is a loss of 3 to 8 % for the information it drops, not a cost saving by itself (the saving from 6 measurements is eaten by the loss and by the combination cost). c1 (ideal, both hits) is only 1 to 2 % better than c2, so most of the loss is the combination (removal of a whole module instead of one hit, the transport along the seed) rather than the stub restriction. I did not separate the two further. Removal in c removes a whole module (needs >= 5 modules).
Note on realism: the deployed stub also carries Lorentz-uncorrected positions and the bend is quantised; I used the reco cluster positions as in all other variants.

### d. Gain-matrix fit (tracklet-style linearised fit): did not work
`kgain.py`: delta_p = K r with K the mean over training tracks of the per-track gain (J^T P J)^-1 J^T P in a table binned by (hit/module-type pattern, signed |eta| bin, pT bin from the seed curvature, charge) with fallback to coarser keys; residuals at the module-plane crossing in the module's local (u, v) axes; p <- p + K r(p) for 1 or 2 passes; removal by an exact leave-one-out downdate with tabulated J_j, K_j (no scattering) or tabulated K^(-j) tables (scattering). Scattering: V = hit covariance + Highland covariance of the seed pT, in the per-track K before averaging.
Sanity: the exact per-track K (no binning) in the same local form gives the same d0 as one Gauss-Newton step (139.7 um raw, `dbg.py` history), so the formulation is right. The binned K is 1.5 to 2.1 times worse than baseline at best (no removal, stub: d0 205), and 1.8 to 2.7 times worse with removal. Scan of |eta| bin (0.1, 0.4, 1.0), pT bins (1, 4, 8) and module-type key (`results.json`, entries 38 to 4,334): the result is flat at 2.6 to 3.7 times worse (d0 raw ratio); module types in the key are worth 15 %, finer eta/pT bins nothing. Scattering in V improves K by about 20 % (d0 253 -> 170 um with removal) but not near the baseline. Putting the bend-exact flags in the key (4,334 entries) is worse (267 um). A variant with exact per-track gradient and a tabulated Hessian (`hybrid.py`) was worse still (d0 380 to 600 um) and is not in the table.
Why (diagnosed only partly): the per-track gain varies by 10 to 150 % inside every bin I tried, because the modules hit differ in position (rods, tilts, rings), and the seed is off by about 300 um in d0 so K must be right at the 1 % level. More bins did not help, so the missing variable is the per-hit geometry, not eta or pT. A table indexed by module id per hit (what a tracklet fitter effectively does with its layer-fixed geometry) was not tried. Cost of the d forms is low (169 to 245 DSP) but the accuracy is not usable. I treat d as failed for these hits, not as a limit of the method.

### e. Not tried
Fixed-point widths (a 27x18 DSP48 multiply per DSP is the usual fit: not modelled), a seed-quality improvement, retraining class errors for the frozen matrix.

## 2. Frontier (all five parameters within the stated fraction of the baseline; DSP by `cost.py`)

| tolerance (worst of five ratios) | cheapest variant | DSP | ratios d0 / z0 / phi / pT / eta |
|---|---|---|---|
| within 1 % | **b5** 3 steps frozen matrix + downdate | 545 | 0.988 / 1.007 / 0.993 / 0.998 / 1.006 |
| within 3 % | **b2** 2 steps frozen matrix + downdate | 450 | 1.007 / 1.017 / 1.015 / 1.000 / 1.019 |
| baseline | | 790 | 1 |

Paired bootstrap (1,000 resamples of the 12,126 tracks, ratio of 1 sigma, median [16 %, 84 %], `results.json`, `final.log`):
b5: d0 0.991 [0.985, 0.997], z0 1.006 [1.002, 1.011], phi 0.993 [0.986, 1.000], pT 0.996 [0.992, 1.001], eta 1.005 [1.002, 1.008].
b2: d0 1.009 [1.001, 1.016], z0 1.018 [1.013, 1.024], phi 1.015 [1.006, 1.025], pT 1.000 [0.994, 1.006], eta 1.019 [1.015, 1.023].
b3: all 1.000 [0.998, 1.001]. c2 stub (2 steps + removal): d0 1.076 [1.065, 1.087], pT 1.082 [1.073, 1.092].
The bootstrap resamples tracks with the LUT and fits fixed; it does not include the 48k-track LUT statistics or the variation of the training sample.
Savings against the baseline: b5 -31 % DSP (790 -> 545) within 1 %, b2 -43 % (790 -> 450) within 2 %. Against the old rough 1,137 DSP these are 48 % and 60 % less, but about 1.4x of that is the better counting.

## 3. What was not checked
- Synthesis: DSP counts are multiplier counts from my own bookkeeping (`cost.py`), not an hls4ml/HLS report; the analytic Jacobian and the elimination algebra are not in fixed point; lookup-table interpolation error for sin/cos/sinc is not modelled.
- Gain-matrix tables: only failed configurations; no per-module key; K in-sample LUT (the LUT's training fits use the same tables).
- Bend: the stub's bend as a separate direction constraint, its quantisation, and Lorentz correction were not modelled; c2 drops the upper hit where the bend is not exact.
- ttbar PU200, the beam line, and the pT/eta groups (only "all tracks" 1 sigma values); no check that the frozen-matrix variants hold at high pT where the helix is nearly straight and at low pT where the seed is poor (only the global numbers).
- The baseline is 1.5 % above the README in d0; ratios, not absolute values, are the result.
- The cluster load was above 100 (other users) during parts of the runs; my jobs used at most 24 processes.

## Files
`cache.py` (chosen-cluster cache from reco-hitmodel, on the cluster: `cache_*.npz`, not copied), `engine.py` (fit), `cost.py` (multiply count), `runner.py` (LUT and scoring), `variants_ab.py`/`run_ab.py`, `modules.py`/`variants_c.py`/`run_c.py`, `kgain.py`/`hybrid.py`/`variants_d.py`/`run_d.py`, `final.py`, tests `test_engine.py`, `test_params.py`, diagnostics `dbg.py`, `dbg2.py`; results `results.json`, `res_*.json`; logs `run_ab.log`, `run_d.log`, `final.log`, `cache.log`. Cluster copy: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-cheapfit (`rc.sh` sets the environment).
