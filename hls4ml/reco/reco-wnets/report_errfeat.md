# Error-aware net inputs versus the classic W-anchored inputs

Question: why do the correction nets use the classic inner-hit fits rather than versions that use the hits' error matrices? Follow-up to report_features.md (same protocol, same rows, old sets reused from runs_recowf and eval_features.json, not retrained).

## 1. Which error matrix W uses
W (data_recow, reco-study/fits.py `fit_wg`): maximum-likelihood helix, 5 parameters + one arc length per hit, each hit's 3D residual whitened with V_i = C_i + (5 um)^2 * identity, where C_i is the 3x3 ph2 covariance (xx, xy, yy, zz, yz, zx) of the reco hit. Mirroring (z flip) and the canonical-frame rotation (innermost hit to phi = 0) are applied to V_i as to the hits. The FPGA proxy (reco-study/lin.py, 392 DSP) uses the same V_i. Every error-aware feature below uses exactly this V_i. data_recowf stores only the long axis of V_i, so wfeat_err.py rebuilds V_i from reco_hits.npz (fits.jobs()) and checks that the rebuilt canonical hits equal X[:, 5:35] (max difference 1e-14 cm).

## 2. Definitions (wfeat_err.py; new dataset fpga-config/data_recowe = data_recowf + 31 columns)
Notation: W = (c, eta, phi, d0, z0) as stored; circle centre C, radius R, sign s_c = sign(c), u = C/|C|; d0 = s_c (R - |C|), so a change of |C| gives delta d0 = -s_c delta|C|. Hit i (slot order, innermost first) at h_i with arc length s_i from W's circle (as wfeat.py), tan(lambda) = sinh(eta). n_i = (h_i - C)/|h_i - C| (unit radial direction in x-y), sigma_n,i^2 = n_i^T V_i n_i (n_i padded with 0 in z). All fits are linearised Gauss-Newton steps from W; no refit.
- **Weighted inner fits (cols 109-112, um relative to W).** The classic 2-hit fit (W's R fixed), the 3-hit circle and the 2-hit z line are exactly determined (2 hits, 2 centre coordinates; 3 hits, 3 circle parameters; 2 hits, 2 line parameters), so weighting cannot change them. The weighted versions therefore add the constraint that W's other parameters stay fixed:
  - d0_w2, d0_w3 (cols 109, 110): innermost 2 or 3 hits, W's R and centre direction u fixed, centre distance |C| free. Minimise sum_i (rho_i(|C|) - R)^2 / sigma_n,i^2, rho_i = |h_i - |C| u|. delta d0 = -s_c (|C|_fit - |C|_W). One Gauss-Newton step (1 and 4 steps differ by < 0.01 um rms).
  - z0_w2, z0_w3 (cols 111, 112): innermost 2 or 3 hits, W's dip fixed. q_i = z_i - tan(lambda) s_i, weight 1/(e_i^T V_i e_i), e_i = dq_i/d(hit) = (-tan(lambda) t_x, -tan(lambda) t_y, 1), t = W's transverse unit tangent at s_i (the error of s_i from the hit's own x-y error is included). z0_wk = sum w q / sum w - z0_W over the first k hits.
  - Deviation from the brief: the 3-hit d0 with R fixed and both centre coordinates free was tried first and discarded; the inner hits are nearly collinear, 1 versus 3 steps differed by 8.6 mm rms (logs/wfeat_err_check_v1_freecentre_d0w3.log). The classic 3-hit circle with free R has no error-aware counterpart for the reason above.
- **Pulls (cols 113-124, dimensionless, slot-major x 2, 0 for an empty slot).** Transverse pull = (|h - C| - R) / sigma_n. Second pull: barrel hits (|z| < 120 cm) (z - z0 - tan(lambda) s) / sqrt(V_zz). Deviation from the brief: for disk hits z is the precise coordinate and the circle-projected s is not, so a z pull is meaningless (widths of 200 to 7000 in a first version); the second pull of disk hits is (r_hit - r_W(z_hit)) / sqrt(rhat^T V rhat), the radial residual at the hit's z (reco-study/lin.py 'proj' model).
- **W error matrix (cols 125-139).** Cov = (J^T J)^-1 of the whitened 3D residuals A_i (h_i - helix(q, s_i)) at W (5 perigee parameters + n arc lengths, the 5x5 block of the inverse = inverse of the arc-length Schur complement; arc lengths set to each hit's own whitened minimum), mapped to (c, eta, phi, d0, z0) with the numerical Jacobian of the perigee-to-parameter conversion. Stored: log10 of sigma(c)/|c|, sigma(eta) [1e-4], sigma(phi) [urad], sigma(d0) [um], sigma(z0) [um] (5) and the 10 correlations. No scattering term, as in W.

New sets (n_in): D_w = B + weighted inner fits (16); E2_w = B + residuals + weighted inner fits (40); C_p = B + pulls (24); B_cov = B + W error matrix (27); ALL = E2 + weighted inner fits + pulls + W error matrix (71).

## 3. Validation (wfeat_err_check.py, logs/wfeat_err_check.log; 3000 test_disp tracks unless stated; not tested elsewhere)
- Canonical frame and W perigee round trip: hits equal X to 1e-14 cm; params(from_perigee(to_perigee(W))) = W to 1e-5 (d0, z0 in um).
- Pulls times sigma reproduce the stored plain residuals (cols 81-104) exactly (barrel z, all xy).
- One example by hand (test_disp row 22, 6 hits, W d0 = -1888.8 um, z0 = -31495 um): d0_w2 = +18.19 um and d0_w3 = -3.43 um from the code; scipy least_squares on the same weighted problem gives +18.19 and -3.43 um. z0 from hits 0 and 1: q = -3.196395 cm (sigma_q 724.8 um) and -3.093859 cm (731.2 um), W z0 = -3.149510 cm; explicit sums give z0_w2 = +39.32 um and z0_w3 = +52.94 um, equal to the code. Classic values for the same track: d0_in2R -250.7, d0_in3 -673.9, z0_in2 -2439.9, z0_in1 -468.8 um.
- W error matrix on that track, (J^T J)^-1 versus the scatter of 400 simulated refits (same V): sigma(d0) 102.9 vs 100.5 um, sigma(z0) 1106 vs 1048 um, sigma(phi) 301 vs 300 urad, sigma(eta) 14.4 vs 13.7 (1e-4), sigma(c)/|c| 0.0130 vs 0.0134; correlations d0-z0 0.558 vs 0.516, c-d0 -0.787 vs -0.789, c-phi 0.938 vs 0.942 (400 refits: about 4 % statistical error).
- Calibration on all 12126 test_disp tracks, 1 sigma of (W error)/(predicted sigma): d0 1.00 at pT 30 to 100 GeV, 0.85 above 100 GeV, 1.31 at 10 to 30 GeV, 2.10 at 5 to 10 GeV, 4.33 below 5 GeV (no scattering in W); z0 1.10 to 1.12 above 10 GeV, 1.58 below 5 GeV.
- Pull 1 sigma (P84.13 - P15.87)/2: transverse 0.25 to 1.2; second pull 0.5 to 1.2 except barrel z of slots 0 and 1, 3.0 and 2.7 (the PS z errors are too small for W's z residuals, or scattering). So the pulls are not unit Gaussians.
- As estimators on their own (W + feature - truth, 1 sigma, W alone 147 um d0 / 1645 um z0): d0_in2R 203, d0_w2 149, d0_in3 383, d0_w3 148 um; z0_in2 3538, z0_w2 1695, z0_in1 1810, z0_w3 1658 um. The weighted features are close to W; the classic ones are noisier and carry independent information.

## 4. Cost (DSP per track = ceil(mults x 22 / 108), multiplies counted as section 3 of report_features.md; V_i entries treated as lookups, 0 DSP, as the error sizes there; each square root or division = 1 multiply)
- B (W chi2/ndf): 6 mults = 2 DSP. Plain residuals 24 mults = 5 DSP. Classic inner fits: 6 DSP (the earlier coordinator's estimate, not counted again here).
- Weighted inner fits, 94 mults = 20 DSP: per hit 9 for n and sigma_n (n = (h - C)/R: 2, quadratic form 6, reciprocal 1), 3 for the radial residual, 5 for the d0 sums (g = n.u: 2, three products) = 17 x 3 = 51, plus 2 divisions; z0: per hit e (2), e^T V e (8), reciprocal (1), q (1), w q (1) = 13 x 3 = 39, plus 2 divisions. One iteration (converged, see above).
- Pulls: per hit transverse 13 (n 2, quadratic form 6, reciprocal 1, residual 3, product 1); second pull 2 for barrel, 17 for disk. Upper bound with all six slots as disk hits, 180 mults = 37 DSP (barrel only: 90 mults = 19 DSP). The table uses 37.
- W error matrix, 75 mults = 16 DSP: 5x5 inverse from the Cholesky factor the W step already has 45; scaling to (c, eta, phi, d0, z0) 5; 5 square roots; correlations 10 x (product + division) = 20.
- Feature DSP (sums, no sharing credit between items): D_w 2 + 20 = 22; E2_w 2 + 5 + 20 = 27; C_p 2 + 37 = 39; B_cov 2 + 16 = 18; ALL 2 + 5 + 6 + 20 + 37 + 16 = 86. The classic 6 DSP and the weighted 20 DSP are not counted by the same method.

## 5. Results (training: runs_recowe, 750 nets per size, 3 lr x 10 seeds, quantization with quant_we.py; analysis analyze_we.py)
Same conventions as report_features.md section 4: holdout = hold_disp for every target, 1 sigma = (P84.13 - P15.87)/2 of the error of the 10-seed mean fixed-point prediction, +- = std over seeds of the per-seed test 1 sigma. Old rows are copied from eval_features.json. Units: d0 um, z0 mm, phi mrad, pT % (pT_est/pT_true - 1), eta 1e-4. The comparison table lists the chosen size of report_features.md for each target (d0 4x4, z0 8x8, phi, pT, eta 16x16) and 16x16. Noise = sqrt((std_new^2 + std_old^2) / 10), ratio = |difference| / noise; "yes" means ratio > 2, "marginal" 1 to 2. About 35 comparisons are made, so one or two ratios near 2 are expected by chance.

## 6. Answer
The nets use the classic inner fits because their error-aware replacements do not do better. At 16x16, replacing the classic inner fits by the error-weighted ones (D to D_w, E2 to E2_w) changes the test 1 sigma by +0.9 and +2.9 um for d0 (D_w and E2_w worse, 0.7 % and 2.2 %), +0.0075 and +0.0019 mm for z0, -0.003 and +0.011 mrad for phi (E2_w worse by 1.9 %), -0.006 and +0.004 % for pT and -0.13 and -0.03 (1e-4) for eta, i.e. no gain beyond 0.6 % in any parameter at 16x16 and a loss for E2_w on d0 and phi; at the chosen sizes the gains are at most 1.0 % (D_w for d0 at 4x4, -1.3 um, marginal; D_w for z0 at 8x8, -0.6 %), and E2_w is equal to E2 within noise. The reason the weighted fits add nothing is visible in section 2: the classic 2-hit and 3-hit constructions are exactly determined, so the errors can only enter by adding constraints from W, and the resulting features stay close to W (148 to 149 um for d0, 1658 to 1695 um for z0 as estimators alone, against 147 um and 1645 um for W) and therefore carry little that the net did not already have. Errors do help in other forms, by small amounts: pulls instead of plain residuals (C to C_p, 16x16) change d0 by -0.9 um, phi by -0.0077 mrad (1.3 %), eta by -0.24 (1e-4) (1.1 %) and z0 by +0.0098 mm (worse by 0.6 %); W's error matrix on top of B (B to B_cov) gains 2.9 um on d0 (2.2 %) and 0.0084 mrad on phi (1.4 %) but loses 0.068 % on pT and 0.08 (1e-4) on eta; all inputs together (E2 to ALL) gain 1 to 2 % in every parameter at 16x16 (d0 -2.1 um, z0 -0.0102 mm, phi -0.0112 mrad, pT -0.055 %, eta -0.33 (1e-4)) for 174 more DSP (377 against 203). Under the report_features.md rule, adding the new sets changes the choice for every parameter (d0 ALL 16x16, test 127.5 um instead of 133.2 um for B 4x4, 377 instead of 17 DSP; z0 and eta C_p 16x16 at 176 DSP; phi and pT ALL 16x16), but on test the gains over the old choices are 4.3 % (d0), 1.1 % (z0), 1.9 % (phi), 1.1 % (eta) and a loss of 0.8 % for pT (3.204 against 3.177 %; the holdout favoured ALL, 3.088 against 3.126 %), at +360 DSP (d0), +94 (z0), +174 (phi) and +277 (pT), and 7 fewer for eta (176 against 183 DSP). On these numbers the classic features are a cheaper way to get most of the same improvement, not a worse one.

## 7. Checked and not checked
- Checked: section 3 (frame, residual consistency, one hand-validated example, covariance by Monte Carlo on one track, calibration and pull widths on 3000 or 12126 test_disp tracks, 1 versus 4 Gauss-Newton steps); training of all 750 nets per size ended, quantization calibrated all of them (750 .npz per size); no failed feature rows in any of the four files.
- Not checked: the covariance Monte Carlo is for one track only; the calibration of the covariance fails below 30 GeV because W has no scattering term (the feature is still a deterministic input, but it is not a calibrated error there); the DSP numbers are multiply counts, not synthesised; the C_p cost is an upper bound; the old sets were not retrained on data_recowe (same rows, same protocol, but different random initialisations because the net index differs); W is the converged fit, not the 2-step FPGA fit; no other error model (for example with scattering) and no per-slot error lookup tables were tried; the learning rates and sizes are the old grid.
- Machine: L4 and L40 used after they were free (both idle at launch), 6 CPU threads in training, 8 in the feature build.

## 8. Files
reco-wnets: wfeat_err.py, wfeat_err_check.py, train_we.py, quant_we.py, run_we.sh, analyze_we.py; outputs eval_errfeat.json ("base", "all" = the 5 new sets x 5 targets x 3 sizes, "choice" over old + new sets; same structure as eval_features.json), tables_errfeat.md, logs/wfeat_err_check.log, logs/analyze_we.log. Cluster: fpga-config/data_recowe, fpga-config/runs_recowe. Commands as in report_features.md section 7 with `FC_DATA=data_recowe FC_RUNS=runs_recowe`, wfeat_err.py with `FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-wnets`. Timings: feature build about 7 min (8 processes), training 27 to 35 min per size.

## Tables

### d0 (um); W alone: holdout 148.2, test 146.7 (63.3 barrel)

| set | n_in | feat DSP | 4x4: hold / test / DSP | 8x8: hold / test / DSP | 16x16: hold / test / DSP |
|---|---|---|---|---|---|
| A | 5 | 0 | 148.1 / 143.4 (±3.3, n=10) / 9 | 142.3 / 138.7 (±1.7, n=10) / 25 | 142.2 / 136.0 (±0.5, n=10) / 75 |
| B | 12 | 2 | 134.5 / 133.2 (±1.2, n=10) / 17 | 135.8 / 134.7 (±1.6, n=10) / 38 | 134.7 / 131.9 (±1.2, n=10) / 100 |
| C | 36 | 7 | 141.4 / 136.8 (±4.4, n=10) / 42 | 136.6 / 133.7 (±1.1, n=10) / 82 | 135.4 / 131.9 (±0.8, n=10) / 183 |
| D | 16 | 8 | 138.1 / 134.6 (±1.7, n=10) / 26 | 139.3 / 133.8 (±0.7, n=10) / 51 | 135.8 / 132.4 (±1.8, n=10) / 119 |
| E2 | 40 | 13 | 137.2 / 134.3 (±1.8, n=10) / 51 | 137.7 / 132.5 (±1.8, n=10) / 95 | 133.7 / 129.6 (±1.6, n=10) / 203 |
| F | 45 | 13 | 140.5 / 136.3 (±3.4, n=10) / 55 | 136.7 / 133.0 (±1.5, n=10) / 103 | 134.8 / 131.4 (±0.8, n=10) / 219 |
| O | 40 | 13 | 135.4 / 133.5 (±2.7, n=10) / 51 | 137.0 / 133.6 (±3.1, n=10) / 95 | 134.1 / 133.0 (±1.8, n=10) / 203 |
| D_w (new) | 16 | 22 | 134.0 / 133.3 (±2.0, n=10) / 40 | 137.9 / 135.0 (±1.2, n=10) / 65 | 137.2 / 133.3 (±0.7, n=10) / 133 |
| E2_w (new) | 40 | 27 | 137.0 / 133.6 (±2.2, n=10) / 65 | 137.2 / 134.3 (±1.0, n=10) / 109 | 133.6 / 132.5 (±0.8, n=10) / 217 |
| C_p (new) | 24 | 39 | 138.0 / 133.5 (±1.8, n=10) / 64 | 135.7 / 133.6 (±0.8, n=10) / 95 | 133.9 / 131.0 (±1.2, n=10) / 176 |
| B_cov (new) | 27 | 18 | 135.6 / 133.5 (±1.8, n=10) / 45 | 133.8 / 130.6 (±1.0, n=10) / 79 | 132.6 / 129.0 (±0.9, n=10) / 165 |
| ALL (new) | 71 | 86 | 139.5 / 136.3 (±6.5, n=10) / 149 | 133.1 / 130.7 (±1.1, n=10) / 218 | 130.9 / 127.5 (±2.5, n=10) / 377 |

### z0 (mm); W alone: holdout 1.7417, test 1.6468 (0.9620 barrel)

| set | n_in | feat DSP | 4x4: hold / test / DSP | 8x8: hold / test / DSP | 16x16: hold / test / DSP |
|---|---|---|---|---|---|
| A | 5 | 0 | 1.7495 / 1.6529 (±0.0060, n=10) / 9 | 1.7387 / 1.6515 (±0.0050, n=10) / 25 | 1.7300 / 1.6494 (±0.0076, n=10) / 75 |
| B | 12 | 2 | 1.7354 / 1.6445 (±0.0064, n=10) / 17 | 1.7355 / 1.6421 (±0.0042, n=10) / 38 | 1.7388 / 1.6510 (±0.0035, n=10) / 100 |
| C | 36 | 7 | 1.6930 / 1.6213 (±0.0124, n=10) / 42 | 1.6458 / 1.5795 (±0.0110, n=10) / 82 | 1.6362 / 1.5521 (±0.0071, n=10) / 183 |
| D | 16 | 8 | 1.7188 / 1.6401 (±0.0104, n=10) / 26 | 1.7118 / 1.6215 (±0.0062, n=10) / 51 | 1.6934 / 1.5993 (±0.0081, n=10) / 119 |
| E2 | 40 | 13 | 1.6961 / 1.5974 (±0.0158, n=10) / 51 | 1.6490 / 1.5786 (±0.0069, n=10) / 95 | 1.6401 / 1.5534 (±0.0094, n=10) / 203 |
| F | 45 | 13 | 1.7002 / 1.6166 (±0.0176, n=10) / 55 | 1.6636 / 1.5882 (±0.0083, n=10) / 103 | 1.6440 / 1.5623 (±0.0092, n=10) / 219 |
| O | 40 | 13 | 1.7416 / 1.6443 (±0.0030, n=10) / 51 | 1.7375 / 1.6403 (±0.0036, n=10) / 95 | 1.7345 / 1.6378 (±0.0054, n=10) / 203 |
| D_w (new) | 16 | 22 | 1.7403 / 1.6359 (±0.0112, n=10) / 40 | 1.7081 / 1.6117 (±0.0123, n=10) / 65 | 1.6930 / 1.6067 (±0.0057, n=10) / 133 |
| E2_w (new) | 40 | 27 | 1.7051 / 1.6132 (±0.0113, n=10) / 65 | 1.6563 / 1.5765 (±0.0072, n=10) / 109 | 1.6469 / 1.5553 (±0.0084, n=10) / 217 |
| C_p (new) | 24 | 39 | 1.7310 / 1.6517 (±0.0097, n=10) / 64 | 1.6773 / 1.5898 (±0.0144, n=10) / 95 | 1.6343 / 1.5619 (±0.0116, n=10) / 176 |
| B_cov (new) | 27 | 18 | 1.7414 / 1.6424 (±0.0018, n=10) / 45 | 1.7399 / 1.6436 (±0.0070, n=10) / 79 | 1.7371 / 1.6485 (±0.0039, n=10) / 165 |
| ALL (new) | 71 | 86 | 1.6924 / 1.6088 (±0.0146, n=10) / 149 | 1.6292 / 1.5649 (±0.0096, n=10) / 218 | 1.6207 / 1.5431 (±0.0135, n=10) / 377 |

### phi (mrad); W alone: holdout 0.6898, test 0.6691 (0.2346 barrel)

| set | n_in | feat DSP | 4x4: hold / test / DSP | 8x8: hold / test / DSP | 16x16: hold / test / DSP |
|---|---|---|---|---|---|
| A | 5 | 0 | 0.6532 / 0.6463 (±0.0083, n=10) / 9 | 0.6364 / 0.6121 (±0.0114, n=10) / 25 | 0.6313 / 0.6086 (±0.0075, n=10) / 75 |
| B | 12 | 2 | 0.6319 / 0.6175 (±0.0112, n=10) / 17 | 0.6315 / 0.5974 (±0.0082, n=10) / 38 | 0.6132 / 0.5901 (±0.0105, n=10) / 100 |
| C | 36 | 7 | 0.6400 / 0.6216 (±0.0086, n=10) / 42 | 0.6222 / 0.5958 (±0.0062, n=10) / 82 | 0.6080 / 0.5931 (±0.0065, n=10) / 183 |
| D | 16 | 8 | 0.6557 / 0.6274 (±0.0187, n=10) / 26 | 0.6502 / 0.6091 (±0.0067, n=10) / 51 | 0.6296 / 0.5970 (±0.0036, n=10) / 119 |
| E2 | 40 | 13 | 0.6377 / 0.6259 (±0.0085, n=10) / 51 | 0.6260 / 0.5994 (±0.0064, n=10) / 95 | 0.5996 / 0.5771 (±0.0070, n=10) / 203 |
| F | 45 | 13 | 0.6438 / 0.6220 (±0.0110, n=10) / 55 | 0.6120 / 0.5919 (±0.0101, n=10) / 103 | 0.6008 / 0.5859 (±0.0051, n=10) / 219 |
| O | 40 | 13 | 0.6340 / 0.6269 (±0.0118, n=10) / 51 | 0.6281 / 0.6045 (±0.0104, n=10) / 95 | 0.6125 / 0.5959 (±0.0082, n=10) / 203 |
| D_w (new) | 16 | 22 | 0.6539 / 0.6434 (±0.0083, n=10) / 40 | 0.6373 / 0.6003 (±0.0056, n=10) / 65 | 0.6245 / 0.5939 (±0.0052, n=10) / 133 |
| E2_w (new) | 40 | 27 | 0.6406 / 0.6345 (±0.0161, n=10) / 65 | 0.6189 / 0.5923 (±0.0078, n=10) / 109 | 0.6062 / 0.5881 (±0.0063, n=10) / 217 |
| C_p (new) | 24 | 39 | 0.6532 / 0.6412 (±0.0090, n=10) / 64 | 0.6248 / 0.5957 (±0.0076, n=10) / 95 | 0.6011 / 0.5854 (±0.0043, n=10) / 176 |
| B_cov (new) | 27 | 18 | 0.6438 / 0.6328 (±0.0165, n=10) / 45 | 0.6005 / 0.5860 (±0.0094, n=10) / 79 | 0.5923 / 0.5817 (±0.0056, n=10) / 165 |
| ALL (new) | 71 | 86 | 0.6826 / 0.6567 (±0.0114, n=10) / 149 | 0.6087 / 0.5879 (±0.0052, n=10) / 218 | 0.5828 / 0.5659 (±0.0068, n=10) / 377 |

### pt (%); W alone: holdout 3.651, test 3.730 (2.085 barrel)

| set | n_in | feat DSP | 4x4: hold / test / DSP | 8x8: hold / test / DSP | 16x16: hold / test / DSP |
|---|---|---|---|---|---|
| A | 5 | 0 | 3.500 / 3.610 (±0.173, n=10) / 9 | 3.226 / 3.309 (±0.113, n=10) / 25 | 3.195 / 3.267 (±0.082, n=10) / 75 |
| B | 12 | 2 | 3.427 / 3.466 (±0.033, n=10) / 17 | 3.299 / 3.345 (±0.083, n=10) / 38 | 3.126 / 3.177 (±0.039, n=10) / 100 |
| C | 36 | 7 | 3.462 / 3.469 (±0.057, n=10) / 42 | 3.324 / 3.392 (±0.034, n=10) / 82 | 3.204 / 3.242 (±0.052, n=10) / 183 |
| D | 16 | 8 | 3.463 / 3.494 (±0.053, n=10) / 26 | 3.297 / 3.342 (±0.056, n=10) / 51 | 3.157 / 3.206 (±0.025, n=10) / 119 |
| E2 | 40 | 13 | 3.386 / 3.434 (±0.055, n=10) / 51 | 3.317 / 3.370 (±0.028, n=10) / 95 | 3.185 / 3.258 (±0.061, n=10) / 203 |
| F | 45 | 13 | 3.448 / 3.440 (±0.053, n=10) / 55 | 3.311 / 3.367 (±0.014, n=10) / 103 | 3.183 / 3.219 (±0.035, n=10) / 219 |
| O | 40 | 13 | 3.451 / 3.460 (±0.099, n=10) / 51 | 3.272 / 3.342 (±0.034, n=10) / 95 | 3.195 / 3.245 (±0.042, n=10) / 203 |
| D_w (new) | 16 | 22 | 3.429 / 3.490 (±0.050, n=10) / 40 | 3.379 / 3.386 (±0.050, n=10) / 65 | 3.163 / 3.200 (±0.063, n=10) / 133 |
| E2_w (new) | 40 | 27 | 3.416 / 3.457 (±0.061, n=10) / 65 | 3.331 / 3.365 (±0.020, n=10) / 109 | 3.189 / 3.263 (±0.057, n=10) / 217 |
| C_p (new) | 24 | 39 | 3.488 / 3.512 (±0.024, n=10) / 64 | 3.406 / 3.392 (±0.063, n=10) / 95 | 3.175 / 3.220 (±0.028, n=10) / 176 |
| B_cov (new) | 27 | 18 | 3.216 / 3.283 (±0.017, n=10) / 45 | 3.127 / 3.274 (±0.017, n=10) / 79 | 3.121 / 3.245 (±0.030, n=10) / 165 |
| ALL (new) | 71 | 86 | 3.264 / 3.341 (±0.064, n=10) / 149 | 3.213 / 3.288 (±0.021, n=10) / 218 | 3.088 / 3.204 (±0.021, n=10) / 377 |

### eta (1e-4); W alone: holdout 22.66, test 21.84 (21.99 barrel)

| set | n_in | feat DSP | 4x4: hold / test / DSP | 8x8: hold / test / DSP | 16x16: hold / test / DSP |
|---|---|---|---|---|---|
| A | 5 | 0 | 22.54 / 21.82 (±0.04, n=10) / 9 | 22.66 / 21.81 (±0.03, n=10) / 25 | 22.63 / 21.78 (±0.12, n=10) / 75 |
| B | 12 | 2 | 22.68 / 21.85 (±0.04, n=10) / 17 | 22.61 / 21.80 (±0.03, n=10) / 38 | 22.60 / 21.79 (±0.04, n=10) / 100 |
| C | 36 | 7 | 22.30 / 21.67 (±0.13, n=10) / 42 | 21.98 / 21.33 (±0.11, n=10) / 82 | 21.73 / 21.12 (±0.13, n=10) / 183 |
| D | 16 | 8 | 22.66 / 21.88 (±0.10, n=10) / 26 | 22.61 / 21.68 (±0.13, n=10) / 51 | 22.41 / 21.57 (±0.08, n=10) / 119 |
| E2 | 40 | 13 | 22.23 / 21.56 (±0.08, n=10) / 51 | 22.14 / 21.39 (±0.09, n=10) / 95 | 21.70 / 21.03 (±0.11, n=10) / 203 |
| F | 45 | 13 | 22.22 / 21.54 (±0.09, n=10) / 55 | 22.19 / 21.43 (±0.04, n=10) / 103 | 21.68 / 20.88 (±0.11, n=10) / 219 |
| O | 40 | 13 | 22.65 / 21.83 (±0.01, n=10) / 51 | 22.64 / 21.86 (±0.03, n=10) / 95 | 22.66 / 21.87 (±0.05, n=10) / 203 |
| D_w (new) | 16 | 22 | 22.54 / 21.83 (±0.06, n=10) / 40 | 22.36 / 21.63 (±0.04, n=10) / 65 | 22.17 / 21.44 (±0.05, n=10) / 133 |
| E2_w (new) | 40 | 27 | 22.16 / 21.63 (±0.08, n=10) / 65 | 22.23 / 21.36 (±0.09, n=10) / 109 | 21.82 / 21.00 (±0.10, n=10) / 217 |
| C_p (new) | 24 | 39 | 22.39 / 21.72 (±0.08, n=10) / 64 | 22.13 / 21.30 (±0.14, n=10) / 95 | 21.54 / 20.88 (±0.11, n=10) / 176 |
| B_cov (new) | 27 | 18 | 22.66 / 21.84 (±0.01, n=10) / 45 | 22.66 / 21.81 (±0.02, n=10) / 79 | 22.60 / 21.87 (±0.04, n=10) / 165 |
| ALL (new) | 71 | 86 | 22.22 / 21.42 (±0.12, n=10) / 149 | 21.92 / 21.15 (±0.08, n=10) / 218 | 21.37 / 20.70 (±0.14, n=10) / 377 |

### comparison: error-aware set minus classic counterpart, test 1 sigma (negative = error-aware is better)

noise = sqrt((std_new^2 + std_old^2) / 10), the seed noise of the difference of two 10-seed means; ratio = |difference| / noise.

| target | size | classic set | test | error-aware set | test | difference | noise | ratio | beyond noise (ratio > 2) | DSP classic / error-aware |
|---|---|---|---|---|---|---|---|---|---|---|
| d0 | 16x16 | D | 132.4 | D_w | 133.3 | +0.9 | 0.6 | 1.4 | marginal | 119 / 133 |
| d0 | 16x16 | E2 | 129.6 | E2_w | 132.5 | +2.9 | 0.6 | 5.3 | yes | 203 / 217 |
| d0 | 16x16 | C | 131.9 | C_p | 131.0 | -0.9 | 0.5 | 2.0 | yes | 183 / 176 |
| d0 | 16x16 | B | 131.9 | B_cov | 129.0 | -2.9 | 0.5 | 6.2 | yes | 100 / 165 |
| d0 | 16x16 | E2 | 129.6 | ALL | 127.5 | -2.1 | 0.9 | 2.2 | yes | 203 / 377 |
| d0 | 4x4 (chosen) | D | 134.6 | D_w | 133.3 | -1.3 | 0.8 | 1.5 | marginal | 26 / 40 |
| d0 | 4x4 (chosen) | E2 | 134.3 | E2_w | 133.6 | -0.7 | 0.9 | 0.8 | no | 51 / 65 |
| d0 | 4x4 (chosen) | C | 136.8 | C_p | 133.5 | -3.3 | 1.5 | 2.2 | yes | 42 / 64 |
| d0 | 4x4 (chosen) | B | 133.2 | B_cov | 133.5 | +0.3 | 0.7 | 0.5 | no | 17 / 45 |
| d0 | 4x4 (chosen) | E2 | 134.3 | ALL | 136.3 | +2.0 | 2.1 | 0.9 | no | 51 / 149 |
| z0 | 16x16 | D | 1.5993 | D_w | 1.6067 | +0.0075 | 0.0031 | 2.4 | yes | 119 / 133 |
| z0 | 16x16 | E2 | 1.5534 | E2_w | 1.5553 | +0.0019 | 0.0040 | 0.5 | no | 203 / 217 |
| z0 | 16x16 | C | 1.5521 | C_p | 1.5619 | +0.0098 | 0.0043 | 2.3 | yes | 183 / 176 |
| z0 | 16x16 | B | 1.6510 | B_cov | 1.6485 | -0.0025 | 0.0017 | 1.5 | marginal | 100 / 165 |
| z0 | 16x16 | E2 | 1.5534 | ALL | 1.5431 | -0.0102 | 0.0052 | 2.0 | marginal | 203 / 377 |
| z0 | 8x8 (chosen) | D | 1.6215 | D_w | 1.6117 | -0.0098 | 0.0044 | 2.2 | yes | 51 / 65 |
| z0 | 8x8 (chosen) | E2 | 1.5786 | E2_w | 1.5765 | -0.0021 | 0.0031 | 0.7 | no | 95 / 109 |
| z0 | 8x8 (chosen) | C | 1.5795 | C_p | 1.5898 | +0.0103 | 0.0057 | 1.8 | marginal | 82 / 95 |
| z0 | 8x8 (chosen) | B | 1.6421 | B_cov | 1.6436 | +0.0015 | 0.0026 | 0.6 | no | 38 / 79 |
| z0 | 8x8 (chosen) | E2 | 1.5786 | ALL | 1.5649 | -0.0137 | 0.0037 | 3.7 | yes | 95 / 218 |
| phi | 16x16 (chosen) | D | 0.5970 | D_w | 0.5939 | -0.0032 | 0.0020 | 1.6 | marginal | 119 / 133 |
| phi | 16x16 (chosen) | E2 | 0.5771 | E2_w | 0.5881 | +0.0110 | 0.0030 | 3.7 | yes | 203 / 217 |
| phi | 16x16 (chosen) | C | 0.5931 | C_p | 0.5854 | -0.0077 | 0.0025 | 3.1 | yes | 183 / 176 |
| phi | 16x16 (chosen) | B | 0.5901 | B_cov | 0.5817 | -0.0084 | 0.0038 | 2.2 | yes | 100 / 165 |
| phi | 16x16 (chosen) | E2 | 0.5771 | ALL | 0.5659 | -0.0112 | 0.0031 | 3.7 | yes | 203 / 377 |
| pt | 16x16 (chosen) | D | 3.206 | D_w | 3.200 | -0.006 | 0.021 | 0.3 | no | 119 / 133 |
| pt | 16x16 (chosen) | E2 | 3.258 | E2_w | 3.263 | +0.004 | 0.026 | 0.2 | no | 203 / 217 |
| pt | 16x16 (chosen) | C | 3.242 | C_p | 3.220 | -0.022 | 0.019 | 1.2 | marginal | 183 / 176 |
| pt | 16x16 (chosen) | B | 3.177 | B_cov | 3.245 | +0.068 | 0.015 | 4.4 | yes | 100 / 165 |
| pt | 16x16 (chosen) | E2 | 3.258 | ALL | 3.204 | -0.055 | 0.020 | 2.7 | yes | 203 / 377 |
| eta | 16x16 (chosen) | D | 21.57 | D_w | 21.44 | -0.13 | 0.03 | 4.3 | yes | 119 / 133 |
| eta | 16x16 (chosen) | E2 | 21.03 | E2_w | 21.00 | -0.03 | 0.05 | 0.6 | no | 203 / 217 |
| eta | 16x16 (chosen) | C | 21.12 | C_p | 20.88 | -0.24 | 0.05 | 4.5 | yes | 183 / 176 |
| eta | 16x16 (chosen) | B | 21.79 | B_cov | 21.87 | +0.08 | 0.02 | 4.7 | yes | 100 / 165 |
| eta | 16x16 (chosen) | E2 | 21.03 | ALL | 20.70 | -0.33 | 0.06 | 5.9 | yes | 203 / 377 |

### decision over old + new eligible sets (same rule: cheapest within 1 % of the best holdout 1 sigma)

| target | best (hold) | chosen | hold | test | DSP | old choice (report_features.md) test / DSP |
|---|---|---|---|---|---|---|
| d0 | ALL 16x16 130.9 | ALL 16x16 | 130.9 | 127.5 (±2.5) | 377 | B 4x4 133.2 / 17 |
| z0 | ALL 16x16 1.6207 | C_p 16x16 | 1.6343 | 1.5619 (±0.0116) | 176 | C 8x8 1.5795 / 82 |
| phi | ALL 16x16 0.5828 | ALL 16x16 | 0.5828 | 0.5659 (±0.0068) | 377 | E2 16x16 0.5771 / 203 |
| pt | ALL 16x16 3.088 | ALL 16x16 | 3.088 | 3.204 (±0.021) | 377 | B 16x16 3.177 / 100 |
| eta | ALL 16x16 21.37 | C_p 16x16 | 21.54 | 20.88 (±0.11) | 176 | C 16x16 21.12 / 183 |
