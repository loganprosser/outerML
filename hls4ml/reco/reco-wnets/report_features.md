# W-anchored input features and FPGA cost

Follow-up to report.md. Question: which NN inputs on top of W are worth their FPGA cost, with no G dependence (G is not planned on the FPGA, so its chi2 and G - W inputs, used by the earlier picks ff_local_cl_eq and ff_all, are not eligible).

## 1. Features (wfeat.py, new dataset fpga-config/data_recowf = data_recow + 28 columns)
- Residuals from W (cols 81-104, per slot: r, distance to W's circle [um], z residual to W's line z0 + sinh(eta) s [um], mask): the 'local' block of hits-signal/data.py features(), with W's circle (data.circle: centre, R, charge sign) and W's z line in place of the lstsq fits to the hits; s from pipeline_full._signed_arc_lengths and _estimate_s_pca, as data.py and classic.py.
- Inner fits from W (cols 105-108, um relative to W): classic.py classic() with W's circle and z line: d0_in2R (W's radius, 2 innermost hits), d0_in3 (3-hit circle), z0_in2 (2 innermost hits, W's arc length), z0_in1 (innermost hit, W's tan lambda).
- Computed from X alone (hits 5-34 and W 0-4, canonical frame), no refit. The geometry is not copied: circle() and the arc-length helpers are imported; the classic.py formulas are repeated with W's circle and line because classic() fits its own circle internally.
- (iii) Approximate pulls: NOT done (optional; the per-module sigma would be approximate for disk hits where the long axis mixes x-y and z). Nothing in the tables uses pulls.
- Validation (logs/wfeat_check.log, 3000 test_disp tracks): with the FastFit parameters (data_recofit X[:, :5]) the reimplementation reproduces cols 35-62: rms difference per column type 0.027 um (xy residual), 0.052 um (z residual), 0.0006 / 0.0005 um (d0_in2R, d0_in3), 0.0015 um (z0_in2), 0.038 um (z0_in1); r exact. Max difference 0.33 um, against column rms of thousands of um (float32 storage of the old columns).

## 2. Input sets (train_wf.py; columns of data_recowf)
| set | contents | n_in |
|---|---|---|
| A | W (0-4) | 5 |
| B | A + error sizes (73-78) + W chi2/ndf (79) | 12 |
| C | B + residuals from W (81-104) | 36 |
| D | B + inner fits from W (105-108) | 16 |
| E2 | B + residuals + inner fits from W | 40 |
| F | E2 + FastFit - W (63-67) | 45 |
| O | B + old FastFit-anchored residuals and inner fits (35-62) | 40 |
| ff_local_cl_eq, ff_all | G-dependent references of the earlier task, labelled, not eligible | 41, 51 |

Sizes 4x4, 8x8, 16x16; 5 targets; learning rates 3e-3, 1e-3, 3e-4; train.py unchanged (via train_g.py, then train_wf.py). Seeds: the eligible sets have 10 seeds (42, 1337, 2024 on the L4; 1001-1007 on the L40 via train_wf_seeds.py, same code, only train.py's SEEDS global replaced). The two G references have 3 seeds. Fixed point: quantize.py through quant_wf.py (109 columns).

## 3. FPGA cost per track (DSP, 22 tracks per 108 clocks: ceil(mults x 22 / 108))
Net DSP = train.py dsp(n_in, hidden). Feature DSP (added per set):
- W itself (392 DSP: lower sensor, 2 steps, reco-study/lin.json) is common to all sets and is NOT included anywhere below.
- W chi2/ndf (in B and everything built on B): 6 hits squared = 6 mults = 2 DSP. This is an upper bound: if the W fit already outputs its chi2 it is 0.
- Error sizes (cols 73-78): a lookup by module type, 0 DSP.
- Residuals from W: 4 mults per hit (xy: eps = r^2 + a x + b y + c with W's circle constants, 2 mults, then x 1/(2R), 1 mult; z: tan(lambda) x s, 1 mult), 24 per track = 5 DSP, as fpga-config/features_cost.py (which tested the shortcut d = eps/(2R) against exact offsets for FastFit; not re-tested for W, the nets here were trained on the exact residuals). Assumes W's arc lengths s_i exist in the W z fit.
- Inner fits from W: 6 DSP (the coordinator's estimate, from classic.py: a few multiplies, 2-3 square roots, one division per track; the square roots and the division are counted inside the 6).
- FastFit - W (F): 5 subtractions, 0 DSP (FastFit runs as the seed anyway).
- O (FastFit-anchored): 5 (residuals) + 6 (inner fits) + 2.
- G: not costed, not eligible.
Feature DSP: A 0, B 2, C 7, D 8, E2 13, F 13, O 13.

## 4. Results
Holdout = hold_disp for every target (there is no prompt holdout, so z0 is also scored on displaced tracks, which is why its holdout 1 sigma differs from the test_prompt one). 1 sigma = (P84.13 - P15.87)/2 of the error of the 3-seed or 10-seed mean fixed-point prediction. Units: d0 um, z0 mm, phi mrad, pT % (pT_est/pT_true - 1), eta 1e-4. In the tables: eligible sets use 10 seeds ("n=10", the +- is the std over seeds of the per-seed test 1 sigma, so the standard error of the mean is about 1/3 of it); the G references use 3 seeds. Cells: holdout / test (+- seed std) / total DSP (net + features; 'net+G' for the references). The lr per cell is the best mean holdout NLL over its seeds. Test numbers are for reporting only; nothing was selected on them.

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
| ff_local_cl_eq (G, not eligible) | 41 | n/a | 137.6 / 134.0 (±1.4, n=3) / 39+G | 138.5 / 134.7 (±0.7, n=3) / 84+G | 135.9 / 132.8 (±0.8, n=3) / 193+G |
| ff_all (G, not eligible) | 51 | n/a | 134.3 / 133.8 (±0.2, n=3) / 47+G | 136.0 / 133.7 (±0.4, n=3) / 100+G | 135.1 / 131.9 (±0.6, n=3) / 225+G |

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
| ff_local_cl_eq (G, not eligible) | 41 | n/a | 1.7359 / 1.6421 (±0.0038, n=3) / 39+G | 1.7350 / 1.6455 (±0.0021, n=3) / 84+G | 1.7337 / 1.6409 (±0.0079, n=3) / 193+G |
| ff_all (G, not eligible) | 51 | n/a | 1.7255 / 1.6436 (±0.0146, n=3) / 47+G | 1.6978 / 1.6020 (±0.0148, n=3) / 100+G | 1.6887 / 1.5830 (±0.0021, n=3) / 225+G |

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
| ff_local_cl_eq (G, not eligible) | 41 | n/a | 0.6394 / 0.6262 (±0.0270, n=3) / 39+G | 0.6206 / 0.6094 (±0.0031, n=3) / 84+G | 0.6148 / 0.6004 (±0.0044, n=3) / 193+G |
| ff_all (G, not eligible) | 51 | n/a | 0.6254 / 0.6129 (±0.0042, n=3) / 47+G | 0.6255 / 0.6002 (±0.0030, n=3) / 100+G | 0.6169 / 0.5993 (±0.0071, n=3) / 225+G |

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
| ff_local_cl_eq (G, not eligible) | 41 | n/a | 3.387 / 3.447 (±0.042, n=3) / 39+G | 3.315 / 3.379 (±0.027, n=3) / 84+G | 3.179 / 3.261 (±0.086, n=3) / 193+G |
| ff_all (G, not eligible) | 51 | n/a | 3.409 / 3.442 (±0.032, n=3) / 47+G | 3.304 / 3.363 (±0.008, n=3) / 100+G | 3.205 / 3.282 (±0.045, n=3) / 225+G |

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
| ff_local_cl_eq (G, not eligible) | 41 | n/a | 22.66 / 21.86 (±0.01, n=3) / 39+G | 22.66 / 21.83 (±0.02, n=3) / 84+G | 22.55 / 21.86 (±0.03, n=3) / 193+G |
| ff_all (G, not eligible) | 51 | n/a | 22.52 / 21.81 (±0.06, n=3) / 47+G | 22.27 / 21.58 (±0.05, n=3) / 100+G | 21.93 / 21.22 (±0.13, n=3) / 225+G |

### decision

| target | best eligible (hold) | chosen | hold 1s | test 1s all (barrel) | hold 1s seed std | test seeds (std) | test 1s with first 3 seeds (barrel) | total DSP (net + feat) | W alone test | G-dependent pick at same size test |
|---|---|---|---|---|---|---|---|---|---|
| d0 | E2 16x16 133.7 | B 4x4 lr 0.003 | 134.5 | 133.2 (63.0) | 1.9 (n=10) | 1.2 | 134.7 (63.6) | 15+2=17 | 146.7 (63.3) | ff_local_cl_eq 132.8 (61.8); ff_all 131.9 (61.1) |
| z0 | C 16x16 1.6362 | C 8x8 lr 0.003 | 1.6458 | 1.5795 (0.9431) | 0.0072 (n=10) | 0.0110 | 1.5745 (0.9392) | 75+7=82 | 1.6468 (0.9620) | ff_local_cl_eq 1.6455 (0.9631); ff_all 1.6020 (0.9535) |
| phi | E2 16x16 0.5996 | E2 16x16 lr 0.003 | 0.5996 | 0.5771 (0.2234) | 0.0079 (n=10) | 0.0070 | 0.5769 (0.2244) | 190+13=203 | 0.6691 (0.2346) | ff_local_cl_eq 0.6094 (0.2307); ff_all 0.6002 (0.2295) |
| pt | B 16x16 3.126 | B 16x16 lr 0.003 | 3.126 | 3.177 (2.060) | 0.054 (n=10) | 0.039 | 3.218 (2.060) | 98+2=100 | 3.730 (2.085) | ff_local_cl_eq 3.379 (2.123); ff_all 3.363 (2.127) |
| eta | F 16x16 21.68 | C 16x16 lr 0.003 | 21.73 | 21.12 (21.46) | 0.14 (n=10) | 0.13 | 21.06 (21.42) | 176+7=183 | 21.84 (21.99) | ff_local_cl_eq 21.83 (22.02); ff_all 21.58 (21.94) |

## 5. Decision (rule: cheapest eligible set and size with holdout 1 sigma within 1 % of the best eligible one)
Chosen: d0 B 4x4 (17 DSP), z0 C 8x8 (82), phi E2 16x16 (203), pT B 16x16 (100), eta C 16x16 (183). Test numbers use the 10-seed mean prediction; the first-3-seed version is in the decision table.

| target | W alone test | chosen W-cheap net test (barrel) | DSP | earlier G-dependent pick (report.md, 3 seeds) test (barrel) |
|---|---|---|---|---|
| d0 um | 146.7 (63.3) | 133.2 (63.0) | 17 | 132.6 (61.3), ff_local_cl_eq 16x16, 193 DSP + G |
| z0 mm | 1.647 (0.962) | 1.580 (0.943) | 82 | 1.599 (0.952), ff_all 8x8, 100 DSP + G |
| phi mrad | 0.669 (0.235) | 0.577 (0.223) | 203 | 0.602 (0.231), ff_local_cl_eq 8x8, 84 DSP + G |
| pT % | 3.730 (2.085) | 3.177 (2.060) | 100 | 3.342 (2.126), ff_all 8x8, 100 DSP + G |
| eta 1e-4 | 21.84 (21.99) | 21.12 (21.46) | 183 | 21.55 (22.00), ff_all 8x8, 100 DSP + G |

## 6. What the evidence says, and its limits
- Dropping G costs nothing measurable: the W-anchored picks are as good as or better than the G-dependent ones on test (z0, phi, pT, eta, barrel included) and about equal for d0 (133.2 vs 132.6 um, difference inside the seed spread of 1.2 um).
- Anchor on W, not on FastFit: O (FastFit-anchored residuals and inner fits) gives z0 1.638 and eta 21.87 at 16x16 (about the A/B level), while C (residuals from W) gives 1.552 and 21.12. For d0 and pT O and the W sets are indistinguishable.
- The residuals from W (C) carry the z0 and eta gain; for phi the best is E2 (residuals + inner fits); for d0 and pT the error sizes and W chi2 (B) already give most of the gain and extra features add < 1 % on holdout.
- Resolving power: one net's holdout 1 sigma varies by 1 to 2 % between seeds (hold std in the decision table), so with 10 seeds a difference between two sets of about 1 % is at the edge of noise. The 1 % rule therefore selects among sets that are statistically close (for d0 almost all of B, D, E2, F, O at 4x4 to 16x16 are within 2 %); the cheap B 4x4 for d0 is a consequence of the rule, not a claim that B is better than E2.
- Not tested: the d0 test spread (about 1 um across seeds) means the d0 choice could change with another seed draw. Holdout 1 sigma is slightly optimistic because the fixed-point integer bits are calibrated on the holdout (quantize.py). Seed counts: eligible sets 10, G references 3, report.md (earlier task) 3.
- z0 and eta chosen sets use 36 inputs; the 12-input B nets are no better than W alone for them (z0 1.642, eta 21.80 at 8x8).

## 7. Export and files
- reco-final/data/w_nets_opt.npz: standard keys {t}_{prompt,disp}_{pred,sigma} [3, N] float32 (first 3 seeds, 42/1337/2024, same format as w_nets.npz) plus {t}_..._all [10, N] (all seeds) of the chosen config; meta JSON per target: size, inputs, columns (data_recowf indices), lr, seeds, hold_1sigma, dsp_net, dsp_features, dsp_total, w_fit_dsp_common = 392. d0 pred is d0 itself (um); the others are corrections to W (z0 um, phi urad, pT %, eta 1e-4). The 10-seed mean error numbers above use the _all keys' predictions; the [3, N] keys give the "first 3 seeds" column.
- Scripts: wfeat.py, train_wf.py, quant_wf.py, run_wf.sh, train_wf_seeds.py, run_wf_seeds.sh, analyze_wf.py; outputs eval_features.json, tables_features.md, logs/. Cluster: fpga-config/data_recowf, fpga-config/runs_recowf (1185 nets per size).
- Commands (from claude_autorun/outerML): `PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../venv/bin/python hls4ml/reco/reco-wnets/wfeat.py [--check]`; `nohup bash hls4ml/reco/reco-wnets/run_wf.sh &`; `nohup bash hls4ml/reco/reco-wnets/run_wf_seeds.sh &`; `FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 PYTHONPATH=hls4ml/reco/reco-wnets:small-NN:small-NN/z0d0_64x64 ../venv/bin/python hls4ml/reco/reco-wnets/analyze_wf.py`.
- Timings: feature build about 1.5 min (Pool 8, 1.4M training rows); run_wf.sh (3 sizes, 450 nets each, L4, concurrent) 48 to 51 min training plus quantization; run_wf_seeds.sh (3 sizes, 735 nets each, L40, concurrent with the L4 jobs) 30 to 32 min training plus quantization. analyze_wf.py 11 s. The extra seeds ran in parallel and did not delay the decision, so no top-3 restriction was needed.
- Process note: the quantization step of run_wf.sh also picked up some seed-100x nets the L40 jobs had already written; run_wf_seeds.sh then calibrated all of them again (deterministic, same result).
