# Study D: where the biases NN3 learned come from, and what a fix inside the fit recovers

Date 2026-12-02. Folder `hls4ml/manual-gigafitter/bias` (cluster mirror `$O/hls4ml/manual-gigafitter/bias`). Numbers: `bias.json` (everything), `hyp.json` (hypotheses a to e), `eloss.json`, `field_table.json`, `pt_hi_eta.json`; plots `plots/profiles.pdf`, `plots/codd.pdf`, `plots/hyp.pdf` (made on the cluster).

## Verdicts

| hypothesis | verdict | deciding numbers |
|---|---|---|
| (a) the real field weakens toward the solenoid ends | **confirmed**, it is the source of the pT over-estimate and of the curvature-odd d0 / phi bias at abs(eta) >= 0.6 (also present at 0.6-1.6: plain d0 -51 / +39 um, phi +0.24 / -0.20 mrad, see the region table) | gigafit on SIM hits of the same test_disp tracks: median pT error at abs(eta) 2.0-2.4 3.68 % of pT (reco hits 3.41); 1.6-2.0 2.86 (2.95); below abs(eta) 0.6 within +-0.2. Curvature of consecutive sim-hit triples (pT >= 15 GeV): B_eff 3.813 T at abs(z) 10 cm, 3.763 at 115 cm, 3.609 at 222 cm. Curvature-odd slope at abs(eta) > 1.6 (sim hits, plain fit): phi -9.47 mrad per GeV^-1, d0 1427 um per GeV^-1; at abs(eta) < 0.6 0.16 and -11 (n = 523 tracks, noise about 0.5 mrad). Field fix: pT median error -0.35 to -0.11 % of pT in every abs(eta) bin, forward phi slope 1.85 (reco) |
| (b) energy loss | **real but small, not the source**: wrong sign for the pT bias, mostly below about 8 GeV, no 1 sigma effect | simhit_eloss summed over the track (sensors only): median 1.73 MeV. Sim-hit plain fit, abs(eta) < 0.6: median pT error = 0.014 + (-1.45 +- 0.24) % GeV / pT, i.e. the fit UNDER-estimates pT (-0.64 % at 1.9-3 GeV, -0.13 at 8-14 GeV, -0.04 at 25-50 GeV), implied loss 14.5 MeV. The observed bias is positive and grows with abs(eta). An energy-loss term in the fit (calibrated e0 = 4.19e-05 GeV/cm, 4.6 MeV over 110 cm) cuts the barrel c^2-odd phi term from 2.17 to 1.16 mrad per GeV^-2 and d0 from -390 to -217 um per GeV^-2; 1 sigma changes by < 0.1 % |
| (c) truth definition / data preparation | **refuted for d0, phi, pT**; **one definition offset found for z0** (no 1 sigma effect) | Mirrored vs unmirrored copy of the same 43,658 training tracks, sim hits, abs(eta) > 1.6: median pT error 3.281 vs 3.281 %, phi slope -10.67 vs -10.66 mrad per GeV^-1. test_prompt vs test_disp, sim hits: d0 1 sigma 53.28 vs 53.26 um, forward phi slope -9.50 vs -9.47. sim_pca_dxy vs d0 from the production vertex and momentum direction: median abs(difference) 0.07 um (median abs(d0) 5.8 um); beam spot at the origin. z0: sim_pca_dz - production-vertex z = -196 um (constant, robust spread 14 um), the fit's z0 equals the vertex z (median 0.6 um); median z0 error 0.196 mm (sim hits), 0.128 mm (reco hits) |
| (d) hit level (sensor plane, along-strip offset) | **refuted** for pT, d0, phi, eta; z0 median shift reco vs sim not explained | reco-hit and sim-hit fits have the same pT bias (above). Subtracting the per-class median of (reco - sim) across and along the strips (measured on these same tracks, an upper bound) changes 1 sigma by: d0 146.1 -> 146.3 um, z0 1.643 -> 1.639 mm, phi 0.663 -> 0.666 mrad, pT 3.71 -> 3.72 %, eta 21.77 -> 21.80 e-4 (n = 12097); 1 sigma change phi +0.52 %, z0 -0.23 %, d0 +0.16 %, pT +0.25 %, eta +0.13 %; median z0 0.128 -> 0.124 mm (sim hits 0.196) |
| (e) eta / z0: outlier hits are wrong clusters, one chi2 removal takes most of NN3's gain | **confirmed**, but not all of it | test_prompt, 12,126 tracks: a hit beyond 3 sigma of its sim hit (across or along the strip) in 9.8 % of tracks (8.1 % beyond 5 sigma, 6.8 % beyond 10 sigma; P99.9 of the across-strip pull 281). eta 1 sigma 70.2 e-4 on the 1156 tracks with an outlier vs 20.2 without (sim hits on the same outlier tracks 2.2); z0 6.05 vs 1.51 mm. The chi2 rule flags 7.5 % of tracks, the removed hit is an outlier in 52 % of them, and it removes an outlier in 40 % of the outlier tracks. Share of NN3's gain from one removal, all 12,126 tracks: eta 60 % [41, 81], z0 63 % [49, 88] (95 % bootstrap intervals) |

Also tested: the simhit momenta do not exist in the ntuple (`sim_px/py/pz` only at the production vertex; `simhit_*` has x, y, z, eloss, tof), so the local field B = (dphi/ds) pT / (0.3 q) between consecutive simhits could not be formed. The curvature of consecutive sim-hit triples against the true curvature replaces it.

## What was built

- Fixed fit (`field.py`, `fixed_fit.py`): same FastFit seed and same 2 weighted Gauss-Newton steps (`gf.seed`, `gf.gn`); each step fits the hits minus the first-order field displacement of the helix it starts from. No parameter is added, no net.
  - Field model: transverse curvature along the track kappa(s) = kappa0 (1 + beta(abs(z))), z = z0 + tanl s, beta = a1 u^2 + a2 u^4 + a3 u^6, u = min(abs(z), 270 cm) / 100 cm, a = (-0.01224, 0.00139, -0.00028). B_eff = 3.811 T (1 + beta): 3.811 T at z = 0, 3.769 at 100 cm, 3.642 at 200 cm, 3.590 at 220 cm (beyond about 225 cm no calibration hits: extrapolation).
  - Closed form per hit: displacement kappa0 G n, G = [Gam(z) - Gam(z0) - tanl s F(z0)] / tanl^2, F = int beta dz, Gam = int F dz (two 1D tables); agrees with quadrature to 0.009 um median, 15.3 um P99.
  - Calibration: least squares of the sim-hit residuals to the TRUE helix on the first 43,658 train_disp rows (one copy of each training track), pT >= 15 GeV, 36699 tracks, 189958 hits within the robust cut. 3 coefficients; no test track, no reco hit, no net. On the train tracks the fix gives the same gain as on test (reco pT 1 sigma 3.791 -> 3.369 % of pT, test_disp 3.722 -> 3.299).
- Variants: `fix` (both steps), `fix_last` (step 2 only), `fixE` (+ energy-loss term, e0 calibrated the same way on 1.9 <= pT < 12 GeV hits after the field displacement), `fixrm` (fix + lin.py's one-hit removal: largest per-hit chi2 above 11, at least 5 hits, one more step; the field displacement recomputed after the removal).
- DSP (multiplication estimates x 22 / 108, not synthesised): plain fit 392; field fix +18 (both steps, 42 multiplications per step) or +9 (step 2 only); one-hit removal +195 (lin.py: 587 vs 392); NN3 16x16 287 (1408 multiplications). Fixed fit + removal about 605 DSP, plain fit + NN3 679.
- Sim-hit data (`sim_dump.py`): the dump of `dump.py` with SIM hit positions in the same slots, mirrors, displacements and error matrices (same 12,126 / 4,850 / 1,397,056 rows). `extract_truth.py`: per-track simhit eloss, production vertex, vertex momentum (row order checked against `reco_hits.npz` truth: max difference 0).
- `fit_all.py`: plain fit and plain + removal on reco and sim hits for test_prompt, test_disp, hold_disp, train_disp (first 43,658 rows).

## Comparison on the test tracks

Same tracks in every row of a table: the 6,063 tracks of held-out half B (all 12,126 in the `all` column). z0 on test_prompt, the others on test_disp (`evaluate.SET`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth). Share = (1 sigma plain - 1 sigma row) / (1 sigma plain - 1 sigma NN3) on half B, with the 95 % interval of 1,000 paired bootstrap resamples. W/T/L: cells of 4 abs(eta) regions x 5 true-pT groups on half B, paired bootstrap 95 % interval of 1 sigma(row) - 1 sigma(plain), 400 resamples (20 cells, so most are ties at 6,063 tracks).
Deviation from the brief: it asks for the same held-out half as each learn_*.json. Only learn_d0.json (rng 11) and learn_phi.json use the half used here (half B = `permutation(rng 11)[6063:]`; plain d0 139.5 um and NN3 123.5 um reproduced); learn_pt (2-fold cross-fit), learn_eta (permutation of the ok tracks) and learn_z0 (split seed 7) use other splits, so the pT, eta and z0 rows are NOT on those files' tracks. Half B is used for all five parameters and the all-track numbers (12,126 tracks, a valid sample because nothing is fitted on test tracks) are shown next to it; the per-parameter learn_* halves were not rebuilt. No LUT, table or parameter is fitted on a test track.

### pT (% of pT), test_disp, n = 6063 (half B), 12126 (all)

| row | 1 sigma half B | 1 sigma all | median half B | share of NN3's gain, half B | share of NN3's gain, all tracks | W/T/L (half B) |
|---|---|---|---|---|---|---|
| plain fit | 3.707 | 3.722 | 0.8531 |  |  |  |
| plain + 1 hit removed (chi2 rule) | 3.467 | 3.516 | 0.8536 | 47 % [35, 63] | 48 % [37, 61] | 11/9/0 |
| plain + abs(eta) LUT (20 bins) | 3.281 | 3.358 | -0.0348 | 84 % [71, 97] | 84 % [73, 94] | 3/17/0 |
| plain + (abs(eta), c) LUT (10 x 8) | 3.306 | 3.382 | -0.0385 | 79 % [67, 97] | 79 % [68, 94] | 2/18/0 |
| fixed fit (field) | 3.241 | 3.299 | -0.2204 | 92 % [81, 109] | 98 % [88, 111] | 5/15/0 |
| fixed fit, correction in step 2 only | 3.241 | 3.301 | -0.2005 | 92 % [80, 109] | 97 % [87, 110] | 4/16/0 |
| fixed fit + energy-loss term | 3.239 | 3.299 | -0.2088 | 93 % [80, 109] | 98 % [87, 111] | 5/15/0 |
| fixed fit + 1 hit removed | 3.017 | 3.082 | -0.2060 | 137 % [119, 159] | 148 % [133, 167] | 11/9/0 |
| plain + NN3 (5 seeds mean) | 3.201 | 3.290 | -0.0611 | 100 % | 100 % | 4/16/0 |

NN3 single seeds, half B: 3.192, 3.228, 3.213, 3.280, 3.239 (the NN3 row is the mean correction of the 5 seeds).

### phi (mrad), test_disp, n = 6063 (half B), 12126 (all)

| row | 1 sigma half B | 1 sigma all | median half B | share of NN3's gain, half B | share of NN3's gain, all tracks | W/T/L (half B) |
|---|---|---|---|---|---|---|
| plain fit | 0.6290 | 0.6710 | 0.00191 |  |  |  |
| plain + 1 hit removed (chi2 rule) | 0.5743 | 0.6011 | -0.00594 | 77 % [57, 106] | 76 % [63, 94] | 10/10/0 |
| plain + abs(eta) LUT (20 bins) | 0.6330 | 0.6743 | 0.00204 | -6 % [-14, 5] | -4 % [-8, 5] | 0/20/0 |
| plain + (abs(eta), c) LUT (10 x 8) | 0.6007 | 0.6263 | 0.00163 | 40 % [16, 68] | 49 % [31, 64] | 3/17/0 |
| fixed fit (field) | 0.6015 | 0.6225 | 0.00054 | 39 % [13, 68] | 53 % [35, 67] | 4/16/0 |
| fixed fit, correction in step 2 only | 0.5988 | 0.6227 | 0.00047 | 42 % [15, 68] | 53 % [36, 67] | 4/16/0 |
| fixed fit + energy-loss term | 0.6005 | 0.6220 | 0.00064 | 40 % [12, 66] | 54 % [36, 66] | 4/16/0 |
| fixed fit + 1 hit removed | 0.5398 | 0.5633 | -0.00755 | 125 % [95, 155] | 118 % [106, 140] | 13/7/0 |
| plain + NN3 (5 seeds mean) | 0.5579 | 0.5795 | -0.00442 | 100 % | 100 % | 5/15/0 |

NN3 single seeds, half B: 0.5665, 0.5727, 0.5732, 0.5661, 0.5779 (the NN3 row is the mean correction of the 5 seeds).

### d0 (um), test_disp, n = 6063 (half B), 12126 (all)

| row | 1 sigma half B | 1 sigma all | median half B | share of NN3's gain, half B | share of NN3's gain, all tracks | W/T/L (half B) |
|---|---|---|---|---|---|---|
| plain fit | 139.5 | 147.1 | -1.13 |  |  |  |
| plain + 1 hit removed (chi2 rule) | 127.6 | 133.8 | 0.28 | 75 % [56, 113] | 72 % [59, 90] | 12/8/0 |
| plain + abs(eta) LUT (20 bins) | 140.0 | 148.0 | -1.33 | -3 % [-11, 8] | -5 % [-8, 3] | 0/20/0 |
| plain + (abs(eta), c) LUT (10 x 8) | 138.1 | 139.9 | -1.21 | 9 % [-18, 33] | 39 % [26, 51] | 3/17/0 |
| fixed fit (field) | 137.5 | 140.5 | -0.50 | 13 % [-16, 38] | 35 % [21, 49] | 3/17/0 |
| fixed fit, correction in step 2 only | 137.8 | 140.7 | -0.35 | 11 % [-17, 38] | 35 % [20, 47] | 3/17/0 |
| fixed fit + energy-loss term | 137.4 | 140.6 | -0.50 | 14 % [-16, 39] | 35 % [21, 49] | 3/17/0 |
| fixed fit + 1 hit removed | 125.3 | 128.4 | 1.68 | 90 % [70, 121] | 101 % [87, 120] | 13/7/0 |
| plain + NN3 (5 seeds mean) | 123.7 | 128.6 | -0.59 | 100 % | 100 % | 10/10/0 |

NN3 single seeds, half B: 125.2, 127.0, 124.7, 125.8, 125.7 (the NN3 row is the mean correction of the 5 seeds).

### z0 (mm), test_prompt, n = 6063 (half B), 12126 (all)

| row | 1 sigma half B | 1 sigma all | median half B | share of NN3's gain, half B | share of NN3's gain, all tracks | W/T/L (half B) |
|---|---|---|---|---|---|---|
| plain fit | 1.598 | 1.650 | 0.1442 |  |  |  |
| plain + 1 hit removed (chi2 rule) | 1.553 | 1.595 | 0.1449 | 63 % [43, 119] | 63 % [49, 88] | 7/13/0 |
| plain + abs(eta) LUT (20 bins) | 1.599 | 1.641 | -0.0139 | -1 % [-30, 19] | 10 % [-7, 18] | 0/20/0 |
| plain + (abs(eta), c) LUT (10 x 8) | 1.624 | 1.658 | -0.0159 | -35 % [-63, 2] | -10 % [-23, 8] | 0/20/0 |
| fixed fit (field) | 1.603 | 1.647 | 0.1442 | -6 % [-42, 20] | 4 % [-15, 20] | 0/20/0 |
| fixed fit, correction in step 2 only | 1.603 | 1.645 | 0.1449 | -7 % [-40, 20] | 6 % [-14, 21] | 0/20/0 |
| fixed fit + energy-loss term | 1.603 | 1.646 | 0.1442 | -7 % [-44, 19] | 5 % [-14, 21] | 0/20/0 |
| fixed fit + 1 hit removed | 1.559 | 1.589 | 0.1449 | 55 % [31, 110] | 70 % [49, 98] | 5/15/0 |
| plain + NN3 (5 seeds mean) | 1.526 | 1.563 | -0.0422 | 100 % | 100 % | 5/15/0 |

NN3 single seeds, half B: 1.564, 1.559, 1.542, 1.543, 1.553 (the NN3 row is the mean correction of the 5 seeds).

### eta (1e-4), test_disp, n = 6063 (half B), 12126 (all)

| row | 1 sigma half B | 1 sigma all | median half B | share of NN3's gain, half B | share of NN3's gain, all tracks | W/T/L (half B) |
|---|---|---|---|---|---|---|
| plain fit | 21.86 | 21.85 | 0.192 |  |  |  |
| plain + 1 hit removed (chi2 rule) | 21.14 | 21.29 | 0.216 | 81 % [41, 117] | 60 % [41, 81] | 5/15/0 |
| plain + abs(eta) LUT (20 bins) | 21.71 | 21.78 | -0.070 | 16 % [-23, 21] | 8 % [-7, 15] | 0/20/0 |
| plain + (abs(eta), c) LUT (10 x 8) | 21.84 | 21.80 | -0.046 | 2 % [-35, 20] | 6 % [-13, 18] | 0/20/0 |
| fixed fit (field) | 21.83 | 21.83 | 0.108 | 3 % [-25, 22] | 3 % [-14, 18] | 0/20/0 |
| fixed fit, correction in step 2 only | 21.80 | 21.83 | 0.113 | 7 % [-24, 23] | 3 % [-13, 18] | 0/20/0 |
| fixed fit + energy-loss term | 21.82 | 21.83 | 0.108 | 4 % [-26, 22] | 2 % [-14, 17] | 0/20/0 |
| fixed fit + 1 hit removed | 21.23 | 21.25 | 0.140 | 72 % [39, 112] | 64 % [41, 87] | 5/15/0 |
| plain + NN3 (5 seeds mean) | 20.98 | 20.91 | 0.182 | 100 % | 100 % | 7/13/0 |

NN3 single seeds, half B: 21.17, 21.21, 21.03, 21.29, 21.04 (the NN3 row is the mean correction of the 5 seeds).

### Share of NN3's gain recovered, summary: all 12,126 test tracks (headline) and half B (6,063)

Nothing is fitted on a test track (LUT, field table and e0 on train tracks, NN3 on train tracks), so all 12,126 are a valid sample; half B is one random half and its shares differ from the all-track shares and from half A by more than the interval in several cells, so the verdicts use the all-track rows.

All 12,126 test tracks (95 % bootstrap interval, 1,000 resamples):

| parameter | NN3 gain (1 sigma, unit) | abs(eta) LUT | field fix | 1 hit removed | field fix + 1 hit removed |
|---|---|---|---|---|---|
| pT | 0.433 % of pT | 84 % [73, 94] | 98 % [88, 111] | 48 % [37, 61] | 148 % [133, 167] |
| phi | 0.0914 mrad | -4 % [-8, 5] | 53 % [35, 67] | 76 % [63, 94] | 118 % [106, 140] |
| d0 | 18.4 um | -5 % [-8, 3] | 35 % [21, 49] | 72 % [59, 90] | 101 % [87, 120] |
| z0 | 0.087 mm | 10 % [-7, 18] | 4 % [-15, 20] | 63 % [49, 88] | 70 % [49, 98] |
| eta | 0.94 1e-4 | 8 % [-7, 15] | 3 % [-14, 18] | 60 % [41, 81] | 64 % [41, 87] |

Half B (6,063 tracks):

| parameter | NN3 gain (1 sigma, unit) | abs(eta) LUT | field fix | 1 hit removed | field fix + 1 hit removed |
|---|---|---|---|---|---|
| pT | 0.505 % of pT | 84 % [71, 97] | 92 % [81, 109] | 47 % [35, 63] | 137 % [119, 159] |
| phi | 0.0711 mrad | -6 % [-14, 5] | 39 % [13, 68] | 77 % [57, 106] | 125 % [95, 155] |
| d0 | 15.9 um | -3 % [-11, 8] | 13 % [-16, 38] | 75 % [56, 113] | 90 % [70, 121] |
| z0 | 0.072 mm | -1 % [-30, 19] | -6 % [-42, 20] | 63 % [43, 119] | 55 % [31, 110] |
| eta | 0.88 1e-4 | 16 % [-23, 21] | 3 % [-25, 22] | 81 % [41, 117] | 72 % [39, 112] |

- Shares above 100 % mean the row has a smaller 1 sigma than NN3. pT: field fix + removal 148 % [133, 167] (all tracks), 137 % [119, 159] (half B): beats NN3 on both. phi: half B 125 % [95, 155] contains 100 %, a tie on half B (0.5398 vs NN3 0.5579 mrad); on all 12,126 tracks 118 % [106, 140] excludes 100 % (100 % of resamples below NN3), so phi beats NN3 only with the doubled sample. d0: 101 % [87, 120], a tie. z0 and eta: NN3 better (70 % [49, 98] and 64 % [41, 87]).
- d0 (all tracks): the field fix alone gives 35 % [21, 49] (half B 13 % [-16, 38]); one removal alone 72 % [59, 90]; both 101 % [87, 120].
- eta / z0 (all tracks): one chi2 removal takes 60 % [41, 81] (half B 81 %) of NN3's eta gain and 63 % [49, 88] of z0; the field fix and the abs(eta) LUT take about 0.

## Median-bias profiles (half B)

Median pT error (% of pT) per true abs(eta) bin:

| row | 0-0.3 | 0.3-0.6 | 0.6-0.9 | 0.9-1.2 | 1.2-1.6 | 1.6-2.0 | 2.0-2.4 |
|---|---|---|---|---|---|---|---|
| n tracks | 760 | 803 | 726 | 726 | 1013 | 930 | 949 |
| plain fit | -0.19 | -0.03 | 0.08 | 0.64 | 1.44 | 2.91 | 3.70 |
| plain + abs(eta) LUT (20 bins) | -0.04 | 0.05 | -0.11 | -0.00 | -0.03 | -0.04 | 0.20 |
| fixed fit (field) | -0.21 | -0.14 | -0.27 | -0.12 | -0.18 | -0.35 | -0.11 |
| fixed fit + 1 hit removed | -0.17 | -0.14 | -0.25 | -0.17 | -0.13 | -0.34 | -0.11 |
| plain + NN3 (5 seeds mean) | -0.17 | -0.03 | -0.08 | -0.02 | 0.00 | -0.03 | -0.03 |

1 sigma of the pT error (% of pT) per true abs(eta) bin:

| row | 0-0.3 | 0.3-0.6 | 0.6-0.9 | 0.9-1.2 | 1.2-1.6 | 1.6-2.0 | 2.0-2.4 |
|---|---|---|---|---|---|---|---|
| plain fit | 2.07 | 2.01 | 1.93 | 2.92 | 3.02 | 3.17 | 9.56 |
| plain + abs(eta) LUT (20 bins) | 2.07 | 2.01 | 1.92 | 2.90 | 2.98 | 3.14 | 9.67 |
| fixed fit (field) | 2.07 | 2.01 | 1.90 | 2.86 | 2.87 | 3.06 | 9.22 |
| fixed fit + 1 hit removed | 1.97 | 1.78 | 1.79 | 2.68 | 2.76 | 3.00 | 9.22 |
| plain + NN3 (5 seeds mean) | 2.08 | 2.02 | 1.86 | 2.89 | 2.91 | 3.20 | 8.08 |

Median d0 error (um) per true curvature c (1/GeV), true abs(eta) > 1.6:

| row | c -0.37 (n 41) | c -0.21 (n 63) | c -0.08 (n 201) | c -0.03 (n 735) | c +0.03 (n 705) | c +0.08 (n 199) | c +0.21 (n 59) | c +0.42 (n 32) |
|---|---|---|---|---|---|---|---|---|
| plain fit | -610 | -225 | -149 | -43 | 38 | 123 | 353 | 340 |
| plain + (abs(eta), c) LUT (10 x 8) | -501 | -186 | -56 | 20 | -21 | 2 | 202 | 206 |
| fixed fit (field) | 24 | 170 | -2 | 17 | -20 | -25 | -59 | -254 |
| fixed fit + energy-loss term | 16 | 164 | -2 | 17 | -20 | -24 | -53 | -243 |
| plain + NN3 (5 seeds mean) | -72 | 49 | -37 | -2 | -3 | -9 | -6 | 49 |

Median phi error (mrad) per true curvature c (1/GeV), true abs(eta) > 1.6:

| row | c -0.37 (n 41) | c -0.21 (n 63) | c -0.08 (n 201) | c -0.03 (n 735) | c +0.03 (n 705) | c +0.08 (n 199) | c +0.21 (n 59) | c +0.42 (n 32) |
|---|---|---|---|---|---|---|---|---|
| plain fit | 4.01 | 1.53 | 0.90 | 0.27 | -0.27 | -0.86 | -2.20 | -3.53 |
| plain + (abs(eta), c) LUT (10 x 8) | 3.40 | 1.36 | 0.26 | -0.06 | 0.06 | -0.02 | -1.33 | -2.72 |
| fixed fit (field) | -0.16 | -1.36 | -0.11 | -0.06 | 0.09 | 0.12 | 0.38 | 1.00 |
| fixed fit + energy-loss term | -0.08 | -1.34 | -0.11 | -0.06 | 0.09 | 0.11 | 0.37 | 0.91 |
| plain + NN3 (5 seeds mean) | 0.55 | -0.90 | 0.25 | -0.03 | 0.01 | 0.03 | -0.04 | 0.26 |

Median d0 error (um) for true c below -0.043 / above +0.043 GeV^-1 by true abs(eta) region (all valid test_disp tracks; sim = gigafit on sim hits, same tracks):

| row | abseta_lt_0.6 (n 175 / 181) | 0.6_le_abseta_lt_1.6 (n 440 / 477) | abseta_ge_1.6 (n 955 / 923) | all (n 1570 / 1581) |
|---|---|---|---|---|
| plain fit | 35 / 8 | -51 / 39 | -143 / 152 | -79 / 82 |
| fixed fit (field) | 40 / -0 | 10 / -17 | 24 / -8 | 21 / -8 |
| fixed fit + 1 hit removed | 45 / -2 | 10 / -16 | 24 / -7 | 23 / -8 |
| plain + NN3 (5 seeds mean) | 20 / 14 | -5 / 1 | -22 / 19 | -7 / 10 |
| plain fit on sim hits | 33 / -8 | -43 / 45 | -123 / 120 | n/a |
| fixed fit on sim hits | 40 / -10 | 13 / -8 | 14 / -7 | n/a |

Median phi error (mrad) for true c below -0.043 / above +0.043 GeV^-1 by true abs(eta) region (all valid test_disp tracks; sim = gigafit on sim hits, same tracks):

| row | abseta_lt_0.6 (n 175 / 181) | 0.6_le_abseta_lt_1.6 (n 440 / 477) | abseta_ge_1.6 (n 955 / 923) | all (n 1570 / 1581) |
|---|---|---|---|---|
| plain fit | -0.20 / 0.00 | 0.24 / -0.20 | 0.90 / -0.93 | 0.43 / -0.46 |
| fixed fit (field) | -0.23 / 0.01 | -0.14 / 0.08 | -0.12 / 0.07 | -0.14 / 0.06 |
| fixed fit + 1 hit removed | -0.27 / 0.04 | -0.14 / 0.05 | -0.13 / 0.06 | -0.16 / 0.06 |
| plain + NN3 (5 seeds mean) | -0.14 / 0.04 | -0.05 / 0.01 | 0.20 / -0.19 | 0.02 / -0.05 |
| plain fit on sim hits | -0.19 / 0.05 | 0.23 / -0.23 | 0.86 / -0.80 | n/a |
| fixed fit on sim hits | -0.22 / 0.06 | -0.12 / 0.07 | -0.08 / 0.07 | n/a |

- The curvature-odd d0 / phi bias is present at 0.6 <= abs(eta) < 1.6 (917 tracks; plain d0 -51 / +39 um, phi +0.24 / -0.20 mrad; sim hits the same sign and size), is removed by the field fix there, and NN3 corrects it; only below abs(eta) 0.6 is it absent. The field explains the curvature-odd bias in every region outside abs(eta) < 0.6.
- The residual after the field fix at abs(c) above 0.2 GeV^-1 (pT below 5 GeV) is consistent with energy loss (see (b): the energy-loss term removes about 45 % of the barrel c^2-odd terms); the forward region was not tested separately.
- Median pT error at 2.0 <= abs(eta) < 2.4 by TRUE pT (all 12,126 test_disp tracks): plain 0-10 GeV: 3.40, 10-30 GeV: 3.64, 30-65 GeV: 2.93 % of pT; fixed fit -0.15, -0.22, -1.02. By FITTED pT the plain-fit median grows (3.2, 2.2, 6.2 % for fitted pT 0-10, 10-30, 30-65 GeV): conditioning on the noisy estimate, not a field effect; the fixed fit leaves -0.5, -1.4, 2.1 % there, NN3 removes it (plain + NN3 0.1, -0.3, -0.4 %). This is part of the 7 % of NN3's pT gain the field fix does not recover.

## NN3 on the fixed fit

Date 2026-12-02. Script `evaluate_fixed_nets.py` (cluster, CPU), output `fixed_nets.json`, tables `fixed_nets_tables.md` (same tables as below). Runs: the 60 runs of `jobs_fixed.txt` in `bias/runs` (modes `fix`, `fixrm`; cfg 0 = no net, seed 1; cfg 3 = NN3 16x16, seeds 1-5; five targets), rerun after the `field.py` interp device fix (tables moved to the input's device; CPU results unchanged). Plain and plain + NN3 rows: `runs/0_*` and `runs/3_*_16x16_lr0.003_s1-5` of manual-gigafitter (the same NN3 runs as the earlier tables). NN3 = the net's correction added to the base error; its inputs are the residuals of the field-corrected hits (`frame_res_fixed`), the net is retrained on the fixed fit (same options and 8000 steps as `queue_claim.sh`).

Definitions: 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); z0 on test_prompt, the others on test_disp. All five parameters use all 12,126 test tracks (no non-finite error in any row, nothing excluded). One net = 1 sigma and W/T/L per seed, mean of the 5 seeds (min-max over seeds); mean prediction = per-track mean of the 5 corrections. W/T/L = better / tie / worse from the paired bootstrap 95 % interval (2000 resamples, one resample per cell shared by all rows) of 1 sigma(row) - 1 sigma(reference) in 100 cells (5 parameters x 4 abs(eta) regions x 5 true-pT groups); 15 of the 100 cells have fewer than 20 tracks (transition with true pT >= 135 GeV: 3 tracks; endcap with true pT 100-135 and >= 135 GeV: 0 tracks; for each of the 5 parameters) and cannot be tested: they are not counted, so every W/T/L below is out of 85 testable cells (the first version counted them as 15 ties; for example 37/63/0 is now 37/48/0). 'vs plain + NN3' for one-net rows pairs seed with seed; for the net-free fixes it is counted against each seed and the mean. 'fixed fit under the net' = fix + NN3 vs fix, fixrm + NN3 vs fixrm. pT convention: the pT net rows in the tables and in the next bullets add the correction c to the error in % of TRUE pT (e + c, as trained; needs the true pT, so not a realizable estimate). The realizable form pT' = pT_fit / (1 - c/100) is given in the section 'pT with a realizable correction' and changes two pT verdicts (marked 'realizable' below).

### Verdict: what is left for NN3 after the physics fix

- NN3 still gains on all five parameters after the field fix and after fix + one removal: the 95 % interval of the gain (all 12,126 tracks, mean prediction) excludes 0 in every one of the 10 cases (table 'What NN3 still gains').
- The gain shrinks. NN3 gain on fix as a fraction of its gain on the plain fit: pT 24 % (0.106 of 0.433 % of pT), phi 57 %, d0 74 %, z0 89 %, eta 86 %. On fixrm: pT 20 %, phi 37 %, d0 47 %, z0 58 %, eta 49 %.
- pT: the field fix takes most of what NN3 learned (0.433 -> 0.106 % of pT, interval [0.050, 0.150]); additive (true pT used): fix alone (3.299 % of pT) is 0.010 % of pT [-0.042, 0.052] from plain + NN3 (3.290), a tie; fix + NN3 is better than plain + NN3 (-0.096 % of pT [-0.136, -0.053]). Realizable: plain + NN3 is 3.240 % of pT, NN3 gain on plain 0.482 [0.422, 0.562], on fix 0.110 [0.053, 0.152] (23 %, not 24 %); fix alone is worse than plain + NN3 (+0.060 % of pT [0.011, 0.106]); fix + NN3 (3.190) vs plain + NN3 is -0.050 % of pT [-0.084, -0.001], at the edge of a tie (the verifier's resample gave an upper end +0.0002); fixrm + NN3 vs plain + NN3 -0.235 [-0.285, -0.186]. Realizable fixed fit with a net rows: W/T/L mean prediction vs plain + NN3 fix + NN3 0/85/0 (additive 3/82/0), fixrm + NN3 36/49/0 (37/48/0).
- d0 and phi: the field fix recovers part of the curvature-odd bias, the removal the outlier part; both together leave NN3 d0 8.6 um [6.3, 10.9] and phi 0.034 mrad [0.022, 0.045] (plain: 18.4 um, 0.091 mrad). fixrm (no net) ties plain + NN3 in d0 (-0.26 um [-3.4, 2.3]) and beats it in phi (-0.016 mrad [-0.033, -0.004]) and pT (-0.207 % of pT [-0.262, -0.159]).
- z0 and eta: the field fix gives nothing (z0 1.647 vs 1.650 mm; eta 21.83 vs 21.85 e-4), so NN3 keeps 89 % and 86 % of its gain; NN3's remaining gain on fixrm is 58 % (z0) and 49 % (eta) of its gain on the plain fit (0.050 mm [0.029, 0.068]; 0.455 e-4 [0.297, 0.696]). This is a different quantity from the earlier table's share of NN3's gain taken by one removal (60 % eta, 63 % z0 = (plain - removal) / (plain - plain + NN3)). fixrm is worse than plain + NN3 in z0 (+0.026 mm [0.003, 0.046]) and eta (+0.34 e-4 [0.09, 0.57]).
- Best row: fixrm + NN3 is better than plain + NN3 in d0 (-8.9 um), z0 (-0.025 mm), phi (-0.050 mrad), pT (-0.292 % of pT additive, -0.235 [-0.285, -0.186] realizable); eta is a tie (-0.12 e-4 [-0.37, 0.02]). W/T/L of 85 testable cells, mean prediction: fixrm + NN3 vs plain 71/14/0, vs plain + NN3 37/48/0, vs fixrm 30/55/0; plain + NN3 vs plain 47/38/0.
- Cost (study D's counting, one parameter): fixrm 605 DSP, plain + NN3 679, fixrm + NN3 892; five parameters 605, 1827, 2040. Plain + NN3 vs fixrm: fixrm has fewer DSP and equal or better pT (also realizable: -0.158 % of pT [-0.211, -0.105]), phi, d0 (tie), worse z0 and eta.
- Net-seed spread is small: the mean over seeds of the one-net 1 sigma is 0.5 to 2.4 % above the 5-seed mean prediction (15 base x parameter cases; above 1 % in 4: phi plain + NN3 0.5935 vs 0.5795 mrad (+2.4 %), phi fix + NN3 0.5807 vs 0.5708 (+1.75 %), z0 plain + NN3 1.579 vs 1.563 mm (+1.04 %), d0 fix + NN3 128.3 vs 127.0 um (+1.03 %)); the mean prediction is not always below the best single seed (5 of 15 base x parameter cases are above it, e.g. fixrm + NN3 pT 2.997 vs best seed 2.971 % of pT).

### d0 (um), test_disp, n = 12126 tracks

| row | 1 sigma, all tracks | true pT 0-30 GeV (n 4141) | true pT 30-65 GeV (n 3735) | true pT 65-100 GeV (n 1971) | true pT 100-135 GeV (n 1213) | true pT >=135 GeV (n 1066) |
|---|---|---|---|---|---|---|
| plain fit | 147.1 | 308.3 | 131.9 | 79.44 | 64.28 | 52.2 |
| plain + NN3, one net (mean of 5; min-max) | 129.7 (128.5-130.4) | 249.5 | 124.7 | 77.03 | 63.1 | 50.7 |
| plain + NN3, 5-seed mean prediction | 128.6 | 245.6 | 124.4 | 76.37 | 62.77 | 49.86 |
| fix | 140.5 | 278.1 | 130.9 | 78.99 | 63.36 | 52.4 |
| fix + NN3, one net (mean of 5; min-max) | 128.3 (127.6-129) | 246.9 | 123 | 77.39 | 62.18 | 50.31 |
| fix + NN3, 5-seed mean prediction | 127 | 242.7 | 121.8 | 76.18 | 63.15 | 50.14 |
| fixrm | 128.4 | 268.9 | 121.8 | 73 | 57.85 | 49.52 |
| fixrm + NN3, one net (mean of 5; min-max) | 120.5 (119.8-121.3) | 243.7 | 117.4 | 72.47 | 57.51 | 47.02 |
| fixrm + NN3, 5-seed mean prediction | 119.7 | 242.4 | 116.8 | 71.64 | 57.27 | 46.74 |

### z0 (mm), test_prompt, n = 12126 tracks

| row | 1 sigma, all tracks | true pT 0-30 GeV (n 4141) | true pT 30-65 GeV (n 3735) | true pT 65-100 GeV (n 1971) | true pT 100-135 GeV (n 1213) | true pT >=135 GeV (n 1066) |
|---|---|---|---|---|---|---|
| plain fit | 1.65 | 2.616 | 1.851 | 1.189 | 1.038 | 0.9157 |
| plain + NN3, one net (mean of 5; min-max) | 1.579 (1.567-1.592) | 2.515 | 1.765 | 1.16 | 1.012 | 0.9003 |
| plain + NN3, 5-seed mean prediction | 1.563 | 2.465 | 1.76 | 1.148 | 1.001 | 0.8923 |
| fix | 1.647 | 2.606 | 1.852 | 1.195 | 1.04 | 0.9157 |
| fix + NN3, one net (mean of 5; min-max) | 1.583 (1.576-1.592) | 2.505 | 1.783 | 1.16 | 1.016 | 0.9027 |
| fix + NN3, 5-seed mean prediction | 1.57 | 2.465 | 1.774 | 1.152 | 1.001 | 0.899 |
| fixrm | 1.589 | 2.548 | 1.777 | 1.148 | 1.023 | 0.9068 |
| fixrm + NN3, one net (mean of 5; min-max) | 1.549 (1.54-1.565) | 2.457 | 1.738 | 1.132 | 0.9813 | 0.895 |
| fixrm + NN3, 5-seed mean prediction | 1.539 | 2.429 | 1.734 | 1.132 | 0.9867 | 0.8909 |

### phi (mrad), test_disp, n = 12126 tracks

| row | 1 sigma, all tracks | true pT 0-30 GeV (n 4141) | true pT 30-65 GeV (n 3735) | true pT 65-100 GeV (n 1971) | true pT 100-135 GeV (n 1213) | true pT >=135 GeV (n 1066) |
|---|---|---|---|---|---|---|
| plain fit | 0.671 | 1.675 | 0.5669 | 0.2965 | 0.2235 | 0.1701 |
| plain + NN3, one net (mean of 5; min-max) | 0.5935 (0.5869-0.5977) | 1.376 | 0.5361 | 0.2899 | 0.2204 | 0.1664 |
| plain + NN3, 5-seed mean prediction | 0.5795 | 1.372 | 0.5266 | 0.2848 | 0.2178 | 0.1657 |
| fix | 0.6225 | 1.505 | 0.5507 | 0.2917 | 0.2251 | 0.1699 |
| fix + NN3, one net (mean of 5; min-max) | 0.5807 (0.5751-0.5837) | 1.345 | 0.5202 | 0.2858 | 0.2188 | 0.1643 |
| fix + NN3, 5-seed mean prediction | 0.5708 | 1.341 | 0.5132 | 0.2869 | 0.2154 | 0.1642 |
| fixrm | 0.5633 | 1.447 | 0.5099 | 0.2691 | 0.2039 | 0.1619 |
| fixrm + NN3, one net (mean of 5; min-max) | 0.5342 (0.5284-0.5383) | 1.309 | 0.492 | 0.2673 | 0.2045 | 0.1574 |
| fixrm + NN3, 5-seed mean prediction | 0.5298 | 1.288 | 0.4911 | 0.2662 | 0.2031 | 0.1563 |

### pt (% of pT), test_disp, n = 12126 tracks

| row | 1 sigma, all tracks | true pT 0-30 GeV (n 4141) | true pT 30-65 GeV (n 3735) | true pT 65-100 GeV (n 1971) | true pT 100-135 GeV (n 1213) | true pT >=135 GeV (n 1066) |
|---|---|---|---|---|---|---|
| plain fit | 3.722 | 3.7 | 4.083 | 3.248 | 3.375 | 3.378 |
| plain + NN3, one net (mean of 5; min-max) | 3.309 (3.283-3.328) | 3.045 | 3.852 | 3.078 | 3.311 | 3.377 |
| plain + NN3, 5-seed mean prediction | 3.29 | 3.017 | 3.735 | 3.054 | 3.339 | 3.387 |
| fix | 3.299 | 2.958 | 3.744 | 3.045 | 3.328 | 3.35 |
| fix + NN3, one net (mean of 5; min-max) | 3.218 (3.196-3.249) | 2.87 | 3.718 | 3.042 | 3.247 | 3.336 |
| fix + NN3, 5-seed mean prediction | 3.194 | 2.86 | 3.698 | 3.033 | 3.254 | 3.355 |
| fixrm | 3.082 | 2.86 | 3.474 | 2.76 | 3.028 | 3.205 |
| fixrm + NN3, one net (mean of 5; min-max) | 3.015 (2.971-3.047) | 2.801 | 3.386 | 2.805 | 2.968 | 3.176 |
| fixrm + NN3, 5-seed mean prediction | 2.997 | 2.77 | 3.37 | 2.808 | 2.955 | 3.109 |

### eta (1e-4), test_disp, n = 12126 tracks

| row | 1 sigma, all tracks | true pT 0-30 GeV (n 4141) | true pT 30-65 GeV (n 3735) | true pT 65-100 GeV (n 1971) | true pT 100-135 GeV (n 1213) | true pT >=135 GeV (n 1066) |
|---|---|---|---|---|---|---|
| plain fit | 21.85 | 24.73 | 19.94 | 19.54 | 21.71 | 21.7 |
| plain + NN3, one net (mean of 5; min-max) | 21.1 (20.92-21.22) | 24.13 | 19.36 | 18.48 | 21.01 | 21.68 |
| plain + NN3, 5-seed mean prediction | 20.91 | 23.89 | 19.19 | 18.64 | 20.79 | 21.72 |
| fix | 21.83 | 24.52 | 20.12 | 19.63 | 21.73 | 21.67 |
| fix + NN3, one net (mean of 5; min-max) | 21.16 (21.03-21.27) | 24 | 19.57 | 18.55 | 21.05 | 21.81 |
| fix + NN3, 5-seed mean prediction | 21.02 | 23.88 | 19.33 | 18.4 | 20.97 | 21.65 |
| fixrm | 21.25 | 24.26 | 19.64 | 18.83 | 21.33 | 21.59 |
| fixrm + NN3, one net (mean of 5; min-max) | 20.89 (20.78-21.16) | 24.02 | 19.32 | 18.27 | 20.66 | 21.35 |
| fixrm + NN3, 5-seed mean prediction | 20.8 | 23.77 | 19.28 | 18.26 | 20.6 | 21.46 |

### What NN3 still gains (1 sigma of the base minus 1 sigma of base + NN3, all test tracks; 5-seed mean prediction with 95 % bootstrap interval, 2000 resamples; one net = mean of 5, min-max)

| parameter (unit) | on the plain fit | on the fixed fit (fix) | on fix + 1 hit removed (fixrm) |
|---|---|---|---|
| d0 (um) | 18.4 [14.9, 21.8]; one net 17.4 (16.6-18.6) | 13.6 [10.8, 16]; one net 12.3 (11.6-13) | 8.63 [6.28, 10.9]; one net 7.88 (7.04-8.56) |
| z0 (mm) | 0.0866 [0.0662, 0.107]; one net 0.0703 (0.0576-0.0828) | 0.0771 [0.0584, 0.0998]; one net 0.0632 (0.0548-0.0705) | 0.05 [0.0292, 0.0677]; one net 0.0398 (0.0242-0.0489) |
| phi (mrad) | 0.0914 [0.0675, 0.113]; one net 0.0775 (0.0733-0.0841) | 0.0518 [0.0391, 0.0674]; one net 0.0418 (0.0388-0.0475) | 0.0335 [0.0221, 0.0448]; one net 0.0291 (0.025-0.0349) |
| pt (% of pT) | 0.433 [0.371, 0.509]; one net 0.413 (0.394-0.44) | 0.106 [0.0502, 0.15]; one net 0.081 (0.0508-0.103) | 0.085 [0.0346, 0.127]; one net 0.0671 (0.0348-0.111) |
| eta (1e-4) | 0.937 [0.665, 1.09]; one net 0.746 (0.635-0.927) | 0.808 [0.578, 1.01]; one net 0.669 (0.555-0.794) | 0.455 [0.297, 0.696]; one net 0.358 (0.095-0.477) |

### Direct differences of 1 sigma, all test tracks (95 % bootstrap interval)

| parameter (unit) | fixrm + NN3 - plain + NN3 | fix + NN3 - plain + NN3 | fixrm + NN3 - fixrm | fix + NN3 - fix | fixrm - plain + NN3 | fix - plain + NN3 |
|---|---|---|---|---|---|---|
| d0 (um) | -8.89 [-11.4, -6.63] | -1.68 [-3.63, 0.348] | -8.63 [-10.9, -6.28] | -13.6 [-16, -10.8] | -0.259 [-3.38, 2.29] | 11.9 [8.98, 14.5] |
| z0 (mm) | -0.0245 [-0.0442, -0.00422] | 0.00637 [-0.0109, 0.0231] | -0.05 [-0.0677, -0.0292] | -0.0771 [-0.0998, -0.0584] | 0.0256 [0.00271, 0.0464] | 0.0835 [0.0625, 0.107] |
| phi (mrad) | -0.0497 [-0.0641, -0.0395] | -0.00878 [-0.0202, 0.0005] | -0.0335 [-0.0448, -0.0221] | -0.0518 [-0.0674, -0.0391] | -0.0163 [-0.0328, -0.00421] | 0.043 [0.0287, 0.059] |
| pt (% of pT) | -0.292 [-0.34, -0.244] | -0.0957 [-0.136, -0.0534] | -0.085 [-0.127, -0.0346] | -0.106 [-0.15, -0.0502] | -0.207 [-0.262, -0.159] | 0.00994 [-0.042, 0.0522] |
| eta (1e-4) | -0.117 [-0.369, 0.0236] | 0.105 [-0.144, 0.234] | -0.455 [-0.696, -0.297] | -0.808 [-1.01, -0.578] | 0.338 [0.0861, 0.565] | 0.913 [0.634, 1.08] |

### W/T/L of 85 testable cells of 100 (5 parameters x 4 abs(eta) regions x 5 true-pT groups; 15 cells have 0 or 3 tracks, not counted), paired bootstrap 95 %, 2000 resamples

One net: counts per seed, averaged over the 5 seeds (W and L min-max over seeds). Mean: 5-seed mean prediction. W = row better.

| row | vs plain fit | vs plain + NN3 | vs the fixed fit under the net |
|---|---|---|---|
| plain + NN3, one net | 34.8/50.2/0.0 (W 32-37, L 0-0) | - | - |
| plain + NN3, 5-seed mean | 47/38/0 | - | - |
| fix | 14/71/0 | one net: 0.8/61.6/22.6 (W 0-2, L 19-26); mean: 0/50/35 | - |
| fix + NN3, one net | 38.0/47.0/0.0 (W 35-40, L 0-0) | 6.8/77.6/0.6 (W 4-10, L 0-2) | 28.6/56.4/0.0 (W 24-30, L 0-0) |
| fix + NN3, 5-seed mean | 46/39/0 | 3/82/0 | 38/47/0 |
| fixrm | 61/24/0 | one net: 27.6/53.2/4.2 (W 26-30, L 3-7); mean: 26/52/7 | - |
| fixrm + NN3, one net | 66.6/18.4/0.0 (W 61-69, L 0-0) | 39.2/45.8/0.0 (W 36-43, L 0-0) | 20.8/63.8/0.4 (W 14-25, L 0-1) |
| fixrm + NN3, 5-seed mean | 71/14/0 | 37/48/0 | 30/55/0 |

### W/T/L per parameter (17 testable cells each of 20; transition >=135 GeV n = 3, endcap 100-135 and >=135 GeV n = 0), 5-seed mean prediction (net rows) or the net-free fit

| row | reference | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|---|
| plain + NN3 | plain fit | 13/4/0 | 10/7/0 | 10/7/0 | 4/13/0 | 10/7/0 |
| fix | plain fit | 3/14/0 | 1/16/0 | 5/12/0 | 5/12/0 | 0/17/0 |
| fix | plain + NN3 | 0/7/10 | 0/7/10 | 0/11/6 | 0/17/0 | 0/8/9 |
| fix + NN3 | plain fit | 11/6/0 | 9/8/0 | 10/7/0 | 7/10/0 | 9/8/0 |
| fix + NN3 | plain + NN3 | 0/17/0 | 0/17/0 | 0/17/0 | 3/14/0 | 0/17/0 |
| fix + NN3 | fixed fit under the net | 11/6/0 | 8/9/0 | 8/9/0 | 2/15/0 | 9/8/0 |
| fixrm | plain fit | 15/2/0 | 8/9/0 | 16/1/0 | 15/2/0 | 7/10/0 |
| fixrm | plain + NN3 | 6/9/2 | 0/16/1 | 6/9/2 | 14/3/0 | 0/15/2 |
| fixrm + NN3 | plain fit | 15/2/0 | 11/6/0 | 16/1/0 | 16/1/0 | 13/4/0 |
| fixrm + NN3 | plain + NN3 | 10/7/0 | 0/17/0 | 12/5/0 | 15/2/0 | 0/17/0 |
| fixrm + NN3 | fixed fit under the net | 8/9/0 | 5/12/0 | 7/10/0 | 2/15/0 | 8/9/0 |

### DSP (multiplications x 22 / 108, not synthesised)

Counting of study D: plain fit 392; field fix +18 (both steps); one-hit removal +195; NN3 16x16 287 per parameter (1408 multiplications). Five parameters: one fit shared, five nets.

| row | one parameter | all five parameters |
|---|---|---|
| plain fit | 392 | 392 |
| plain + NN3 | 679 | 1827 |
| fixed fit | 410 | 410 |
| fixed fit + NN3 | 697 | 1845 |
| fixed fit + 1 hit removed | 605 | 605 |
| fixed fit + 1 hit removed + NN3 | 892 | 2040 |

### Check: cfg-0 runs against fixed_fit.py, per track (test tracks, both finite)

| target | mode | n finite both | finite in one only (run / fixed_fit.py) | max abs(difference) (unit) | / 1 sigma |
|---|---|---|---|---|---|
| d0 | fix | 12126 | 0 / 0 | 0.000594 um | 4.2e-06 |
| d0 | fixrm | 12126 | 0 / 0 | 0.000927 um | 7.2e-06 |
| z0 | fix | 12126 | 0 / 0 | 2.98e-07 mm | 1.8e-07 |
| z0 | fixrm | 12126 | 0 / 0 | 2.27e-05 mm | 1.4e-05 |
| phi | fix | 12126 | 0 / 0 | 2.41e-06 mrad | 3.9e-06 |
| phi | fixrm | 12126 | 0 / 0 | 1.66e-05 mrad | 2.9e-05 |
| pt | fix | 12126 | 0 / 0 | 0.000172 % of pT | 5.2e-05 |
| pt | fixrm | 12126 | 0 / 0 | 3.76e-05 % of pT | 1.2e-05 |
| eta | fix | 12126 | 0 / 0 | 2.74e-05 1e-4 | 1.3e-06 |
| eta | fixrm | 12126 | 0 / 0 | 0.000513 1e-4 | 2.4e-05 |

### Skipped (non-finite loss or gradient) training steps per run, of 8000

| mode | target | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|---|
| fix + NN3 | d0 | 0 | 0 | 0 | 0 | 0 |
| fix + NN3 | z0 | 0 | 0 | 0 | 0 | 0 |
| fix + NN3 | phi | 0 | 0 | 0 | 0 | 0 |
| fix + NN3 | pt | 0 | 0 | 0 | 0 | 0 |
| fix + NN3 | eta | 0 | 0 | 0 | 0 | 0 |
| fixrm + NN3 | d0 | 0 | 0 | 0 | 0 | 0 |
| fixrm + NN3 | z0 | 0 | 0 | 0 | 0 | 0 |
| fixrm + NN3 | phi | 0 | 0 | 0 | 0 | 0 |
| fixrm + NN3 | pt | 0 | 0 | 0 | 0 | 0 |
| fixrm + NN3 | eta | 0 | 0 | 0 | 0 | 0 |

Reference: plain + NN3 runs (`runs/3_*_16x16_lr0.003_s*`), skipped: d0 0,0,0,0,0; z0 0,0,0,0,0; phi 0,0,0,0,0; pt 0,0,0,0,0; eta 0,0,0,0,0. cfg-0 runs train nothing (no steps).

### pT with a realizable correction (all 12,126 test_disp tracks)

The pT net rows above add the correction c to the error in % of TRUE pT (e + c, as trained; applying it needs the true pT). Realizable form: pT' = pT_fit / (1 - c/100), error 100 x ((1 + e/100) / (1 - c/100) - 1), as in `../pt_realizable.py`. Produced by `REAL=1 bash run.sh evaluate_fixed_nets.py` -> `fixed_nets_real.json`, `fixed_nets_tables_real.md` (same tracks, bootstrap seeds and cells; the d0, z0, phi, eta rows are identical because their corrections do not use the truth). Rows without a net are unchanged.

#### pT (% of pT), test_disp, n = 12126 tracks

| row | 1 sigma, all tracks | true pT 0-30 GeV (n 4141) | true pT 30-65 GeV (n 3735) | true pT 65-100 GeV (n 1971) | true pT 100-135 GeV (n 1213) | true pT >=135 GeV (n 1066) |
|---|---|---|---|---|---|---|
| plain fit | 3.722 | 3.7 | 4.083 | 3.248 | 3.375 | 3.378 |
| plain + NN3, one net (mean of 5; min-max) | 3.257 (3.23-3.27) | 2.981 | 3.746 | 3.043 | 3.295 | 3.368 |
| plain + NN3, 5-seed mean prediction | 3.24 | 2.95 | 3.627 | 3.023 | 3.32 | 3.38 |
| fix | 3.299 | 2.958 | 3.744 | 3.045 | 3.328 | 3.35 |
| fix + NN3, one net (mean of 5; min-max) | 3.219 (3.191-3.259) | 2.888 | 3.686 | 3.038 | 3.241 | 3.33 |
| fix + NN3, 5-seed mean prediction | 3.19 | 2.903 | 3.686 | 3.033 | 3.257 | 3.359 |
| fixrm | 3.082 | 2.86 | 3.474 | 2.76 | 3.028 | 3.205 |
| fixrm + NN3, one net (mean of 5; min-max) | 3.019 (2.979-3.054) | 2.813 | 3.369 | 2.808 | 2.966 | 3.171 |
| fixrm + NN3, 5-seed mean prediction | 3.005 | 2.793 | 3.354 | 2.803 | 2.945 | 3.11 |

NN3 gain (1 sigma of base minus base + NN3), realizable:

| parameter (unit) | on the plain fit | on the fixed fit (fix) | on fix + 1 hit removed (fixrm) |
|---|---|---|---|
| pt (% of pT) | 0.482 [0.422, 0.562]; one net 0.465 (0.452-0.492) | 0.11 [0.0529, 0.152]; one net 0.0801 (0.0407-0.109) | 0.0774 [0.0314, 0.124]; one net 0.0627 (0.0281-0.103) |

Direct differences, realizable (columns as above):

| parameter (unit) | fixrm + NN3 - plain + NN3 | fix + NN3 - plain + NN3 | fixrm + NN3 - fixrm | fix + NN3 - fix | fixrm - plain + NN3 | fix - plain + NN3 |
|---|---|---|---|---|---|---|
| pt (% of pT) | -0.235 [-0.285, -0.186] | -0.0503 [-0.0839, -0.00108] | -0.0774 [-0.124, -0.0314] | -0.11 [-0.152, -0.0529] | -0.158 [-0.211, -0.105] | 0.0596 [0.011, 0.106] |

#### W/T/L of 85 testable cells of 100 (5 parameters x 4 abs(eta) regions x 5 true-pT groups; 15 cells have 0 or 3 tracks, not counted), paired bootstrap 95 %, 2000 resamples

One net: counts per seed, averaged over the 5 seeds (W and L min-max over seeds). Mean: 5-seed mean prediction. W = row better.

| row | vs plain fit | vs plain + NN3 | vs the fixed fit under the net |
|---|---|---|---|
| plain + NN3, one net | 36.8/48.2/0.0 (W 34-39, L 0-0) | - | - |
| plain + NN3, 5-seed mean | 49/36/0 | - | - |
| fix | 14/71/0 | one net: 0.4/61.8/22.8 (W 0-1, L 19-27); mean: 0/48/37 | - |
| fix + NN3, one net | 38.2/46.8/0.0 (W 36-40, L 0-0) | 5.0/79.4/0.6 (W 2-7, L 0-2) | 28.8/56.2/0.0 (W 24-30, L 0-0) |
| fix + NN3, 5-seed mean | 47/38/0 | 0/85/0 | 38/47/0 |
| fixrm | 61/24/0 | one net: 25.8/55.0/4.2 (W 23-28, L 3-7); mean: 25/52/8 | - |
| fixrm + NN3, one net | 66.8/18.2/0.0 (W 61-69, L 0-0) | 37.0/48.0/0.0 (W 35-41, L 0-0) | 20.8/63.8/0.4 (W 13-26, L 0-1) |
| fixrm + NN3, 5-seed mean | 71/14/0 | 36/49/0 | 31/54/0 |

#### W/T/L per parameter (17 testable cells each of 20; transition >=135 GeV n = 3, endcap 100-135 and >=135 GeV n = 0), 5-seed mean prediction (net rows) or the net-free fit

| row | reference | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|---|
| plain + NN3 | plain fit | 13/4/0 | 10/7/0 | 10/7/0 | 6/11/0 | 10/7/0 |
| fix | plain fit | 3/14/0 | 1/16/0 | 5/12/0 | 5/12/0 | 0/17/0 |
| fix | plain + NN3 | 0/7/10 | 0/7/10 | 0/11/6 | 0/15/2 | 0/8/9 |
| fix + NN3 | plain fit | 11/6/0 | 9/8/0 | 10/7/0 | 8/9/0 | 9/8/0 |
| fix + NN3 | plain + NN3 | 0/17/0 | 0/17/0 | 0/17/0 | 0/17/0 | 0/17/0 |
| fix + NN3 | fixed fit under the net | 11/6/0 | 8/9/0 | 8/9/0 | 2/15/0 | 9/8/0 |
| fixrm | plain fit | 15/2/0 | 8/9/0 | 16/1/0 | 15/2/0 | 7/10/0 |
| fixrm | plain + NN3 | 6/9/2 | 0/16/1 | 6/9/2 | 13/3/1 | 0/15/2 |
| fixrm + NN3 | plain fit | 15/2/0 | 11/6/0 | 16/1/0 | 16/1/0 | 13/4/0 |
| fixrm + NN3 | plain + NN3 | 10/7/0 | 0/17/0 | 12/5/0 | 14/3/0 | 0/17/0 |
| fixrm + NN3 | fixed fit under the net | 8/9/0 | 5/12/0 | 7/10/0 | 3/14/0 | 8/9/0 |

Caveats: (1) DSP rows follow study D's counting (plain 392, fix +18, removal +195, NN3 287 per parameter); the field-displacement re-evaluation at the final helix inside `plain_fixed` and `frame_res_fixed` (NN inputs) is not counted separately and the NN input features themselves were not re-synthesised; no firmware synthesis. (2) One learning rate and one 16x16 architecture, 8000 steps, as in the earlier NN3 runs; no hyperparameter search on the fixed fit. (3) The fixes and the removal use the same 100 cells as the earlier rows; with 100 cells and 95 % intervals about 5 of 100 verdicts can flip by chance. (4) test_bad (tracks whose fit the training loss excludes): 29 (plain, fix), 31-32 (fixrm), hold_bad 13, train_bad 0; they stay in every 1 sigma. (5) One-net rows are 5 seeds only.

## Revision 2026-12-02 after verification (what was done per problem)

| problem | severity | outcome |
|---|---|---|
| 1. `sim_dump.py` used the rot of the first SIM hit with phi_t of the first RECO hit | high | real, confirmed (rot sim - reco: median abs 0.094 mrad, max 94 mrad test, 269 mrad train). Fixed: `sim_dump.py` copies rot from the reco rows; `patch_rot.py` patched rot in the four existing sim files (only rot differs; the fixed `sim_dump.py` rerun on both test sets gives arrays identical to the patched files). Rerun: field.py (coefficients and e0), fit_all.py, fixed_fit.py (test, hold, train), hyp.py, eloss.py, pt_hi_eta.py, compare.py, this report, gf_fixed.py --check. Coefficients (-0.01326, 0.00221, -0.00040) -> (-0.01224, 0.00139, -0.00028); sim-hit phi 1 sigma plain 0.383 -> 0.314 mrad (test_disp); the verifier's downstream numbers reproduced (headline 1 sigma moved by 0.2 % or less, e.g. fixed fit pT 3.238 -> 3.241 % of pT on half B). e0 was recalibrated too (5.49e-05 -> 4.19e-05 GeV/cm). |
| 2. headline shares on half B only | medium | real. Half B and all 12,126 test tracks are both reported (per-parameter tables, summary tables); the verdict text uses the all-track shares. Examples: field fix d0 13 % (half B) vs 35 % (all); removal eta 81 % vs 60 %. |
| 3. phi beats NN3 not significant | medium | real for half B (phi 125 % [95, 155] contains 100 %): stated as a tie there. On all 12,126 tracks phi is 118 % [106, 140] and does beat NN3; both are reported, pT beats NN3 on both. |
| 4. curvature-odd bias 'only above abs(eta) 1.6' | medium | real. The 0.6-1.6 region is now reported (tables above): bias present, removed by the field fix, corrected by NN3; absent only below abs(eta) 0.6. |
| 5. hit-offset 1 sigma change '< 0.2 %' | medium | real (the '< 0.2 %' was in my summary, not in the report). The (d) row now lists the changes: phi +0.52 %, z0 -0.23 %, others <= 0.25 %; the verdict (refuted as a source) stands. |
| 6. same half for all parameters, not each learn_*.json half | medium | real deviation from the brief, now stated at the top of the comparison section; all-track numbers added. The per-parameter learn_* halves were not rebuilt. |

### Revision 2026-12-02, verifier round on 'NN3 on the fixed fit'

| problem | severity | outcome |
|---|---|---|
| pT net rows use the true pT (e + c in % of true pT) | high | real. Convention stated in the section; realizable pT rows added (`REAL=1`, `fixed_nets_real.json`). Changes: plain + NN3 3.290 -> 3.240 % of pT; fix vs plain + NN3 tie -> worse (+0.060 [0.011, 0.106]); fix + NN3 vs plain + NN3 better (-0.096) -> -0.050 [-0.084, -0.001], edge of a tie; NN3 share on fix 24 % -> 23 %. |
| 'within 1 %' seed-spread claim false | high | real. Range is 0.5 to 2.4 % (phi plain + NN3 largest); corrected. |
| 15 empty or tiny cells counted as ties | medium | real (transition >= 135 GeV n = 3; endcap 100-135 and >= 135 GeV n = 0, per parameter). Now not counted; all W/T/L out of 85; the cells are listed in `fixed_nets.json` meta. |
| '42 % / 51 %' reused the earlier 'takes ... of NN3's gain' wording for another quantity | medium | real. Reworded as NN3's remaining gain on fixrm relative to its gain on the plain fit (58 %, 49 %), and the two definitions are contrasted. |

## Checks

| check | outcome |
|---|---|
| my plain-fit errors vs `runs/0_*_s1.npz` test_e, all five parameters | max abs(difference) / 1 sigma: d0 2.9e-07, z0 9.0e-08, phi 4.7e-07, pt 5.7e-05, eta 8.4e-08 (pass) |
| learn_d0.json half: plain 139.5 um, NN3 123.5 um | reproduced on half B: 139.5 and 123.7 (5 seeds vs 3) (pass) |
| learn_pt.json: a 20-bin abs(eta) table gets 80 % of NN3's pT gain | mine (table fitted on train): 84 % (pass) |
| sim-hit data rows = reco-hit data rows | hit masks identical (assert), truth arrays copied; slot k of `reco_hits.npz` equals the row's hit k (assert per hit) (pass) |
| ntuple track order = `reco_hits.npz` truth | max abs(difference) of pca_c, dxy, dz = 0 (pass) |
| closed-form field displacement vs quadrature | median 0.009 um, P99 15.3 um; 1 sigma of the two variants differ by < 0.2 % (`fix` vs `quad`, reco test_disp d0 140.54 vs 140.39, pT 3.2994 vs 3.2995) (pass) |
| fix on sim hits of the test tracks | sim-hit gigafit: pT 1.946 -> 1.072 %, d0 53.3 -> 41.0 um; the field fix works on hits without reco noise too (pass) |
| field fix not overfitted | 3 coefficients; train tracks (used for the calibration) pT 3.791 -> 3.369, test 3.722 -> 3.299 (pass) |
| `gf_fixed.py --check` reproduces `fixed_fit.py` | fix: d0 140.5392, z0 1.6465, phi 0.6225, pT 3.2994, eta 21.827; fixrm: 128.3771, 1.5881, 0.5633, 3.0821, 21.2523 (identical to 4 digits, rerun after the rot fix) (pass) |
| `gf_fixed.py` trains | 30 steps of NN3 on the fixed fit with removal, CPU, 4,000-row data (`mk_small.py`): finished, wrote json/npz/pt (pass; not a result) |
| fix + removal first version | a bug (field correction not applied inside the steps, `use` list) gave pT 3.81 %; found by comparing with the removal-only fit, fixed, rerun (the numbers here are from the fixed code) |

## Not done, and why

- Networks on the fixed fit: done, see section 'NN3 on the fixed fit' (60 runs of `jobs_fixed.txt`, finished and evaluated by `evaluate_fixed_nets.py`).
- No GPU on my side; no fixed-point or firmware synthesis; the DSP numbers are multiplication estimates.
- The field is an effective table in abs(z) calibrated on sim hits, first order in beta, r dependence ignored (median curvature at fixed abs(z) differs by 0.1 to 0.2 % between r < 60 and r > 75 cm: 3.780 vs 3.788 T at abs(z) 80-100 cm). It was not compared with the CMS field map. The extrapolation beyond abs(z) about 225 cm (hits exist to 270 cm) is not constrained by data.
- Energy loss: one constant e0 (per 3D path length), no abs(eta) dependence of the material; it recovers about 20 % of the pT 1/pT slope (14.7 to 11.9 MeV implied) and about 45 % of the c^2-odd phi and d0 terms in the barrel. The sensor-only simhit eloss is a lower bound of the real loss. The source of the remaining low-pT odd bias (abs(c) above 0.2 GeV^-1, 2 % of tracks) is not identified.
- z0: the constant 196 um between sim_pca_dz and the production vertex z is not explained (it is not the beam-spot z, 9e-6 cm). Redefining the truth removes the median offset (median reco z0 error 0.128 -> -0.068 mm) and does not change any 1 sigma. The reco-minus-sim z0 median (-0.066 mm) is not explained by the along-strip hit offsets.
- The LUT rows for z0 are fitted on displaced training tracks, whose z0 truth is not updated by the displacement (z0 is evaluated on test_prompt): the (abs(eta), c) LUT is 35 % worse than no LUT there; an artefact of the training set, not a property of the method.
- (d) uses medians of (reco - sim) measured on the test_prompt tracks themselves: an upper bound for a hit calibration, not a calibration. Across-strip stated errors too large by a factor (summary.tex) were not touched: a common factor does not change a weighted fit.
- The pull of a hit uses the stated error; the 3 sigma outlier definition is mine (5 sigma and 10 sigma fractions are in `hyp.json`). Of the 12,126 tracks the 29 whose plain fit is unusable stay in every 1 sigma; no row has a non-finite error.
- NN3 here = mean correction of 5 seeds (learn_* used seeds 1 to 3), so NN3 rows are slightly better than the single nets (NN3 single seeds are listed under each table).
- Not checked: pileup, tracks with fewer than 3 hits, the displaced-track range beyond +-2 mm, the Kalman fit, deck Step 5 nets.

## Files

`field.py` (field model, calibration), `fixed_fit.py` (fixed fits), `fit_all.py`, `sim_dump.py`, `extract_truth.py`, `hyp.py`, `eloss.py`, `pt_hi_eta.py`, `compare.py`, `make_report.py`; `gf_fixed.py`, `queue_claim_fix.sh`, `jobs_fixed.txt`, `mk_small.py`, `evaluate_fixed_nets.py` (-> `fixed_nets.json`, `fixed_nets_tables.md`; `REAL=1` -> `fixed_nets_real.json`, `fixed_nets_tables_real.md`); `run.sh`, `sync.sh`, `pull.sh`, `cl.sh` (retrying ssh). Per-track arrays (`data/`) stay on the cluster.
