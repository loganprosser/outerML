## Table 1: 1 sigma on the 12,126 test tracks (all |eta|, all pT) and the 100 cells

| row | DSP | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] | W/T/L vs U0 | W/T/L vs U0 + NN2 |
|---|---|---|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 392 | 147.1 | 1.650 | 0.671 | 3.72 | 21.85 | reference | 0/45.4/54.6 |
| U1 both sensors, 2 steps | 758 | 141.1 | 1.633 | 0.678 | 3.50 | 21.62 | 36/63/1 | 7.2/78/14.8 |
| U2 = U1 + one chi2 removal + 1 step | 1137 | 112.2 | 1.486 | 0.519 | 3.02 | 20.13 | 73/27/0 | 52.2/45.4/2.4 |
| U3 = U2 + 0-DSP LUT | 1137 | 104.5 | 1.479 | 0.466 | 2.48 | 20.14 | 71/29/0 | 59.8/40.2/0 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 587 | 133.8 | 1.595 | 0.602 | 3.52 | 21.29 | 56/44/0 | 0/86.6/13.4 |
| U4 one hit per layer/disk (lower), U2 recipe | 862 | 121.1 | 1.440 | 0.542 | 3.17 | 18.67 | 74/26/0 | 30.6/65.8/3.6 |
| U4b = U4 + upper hits of the kept slots | 1412 | 103.3 | 1.349 | 0.471 | 2.82 | 17.67 | 80/20/0 | 62.2/37.8/0 |
| R2 converged robust fit, both sensors (not FPGA) | n/a | 110.5 | 1.481 | 0.510 | 2.99 | 20.03 | 73/27/0 | 53/46/1 |
| R2 + LUT (not FPGA) | n/a | 102.7 | 1.478 | 0.457 | 2.44 | 20.01 | 72/28/0 | 60.4/39.6/0 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | n/a | 97.0 | 1.441 | 0.431 | 2.33 | 19.56 | 80/20/0 | 63.6/36.4/0 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | n/a | 95.1 | 1.323 | 0.384 | 2.29 | 17.57 | n/a | n/a |
| manual-gigafitter plain (= U0) | 392 | 147.1 | 1.650 | 0.671 | 3.72 | 21.85 | n/a | n/a |
| manual-gigafitter + NN2 (16x16 on U0), one net | 1977 | 124.2 ± 1.1 | 1.586 ± 0.003 | 0.549 ± 0.003 | 3.14 ± 0.01 | 21.15 ± 0.06 | 54.6/45.4/0 | n/a |
| manual-gigafitter all three (16x16 on U0), one net | 6377 | 123.9 ± 1.1 | 1.568 ± 0.008 | 0.556 ± 0.017 | 3.13 ± 0.02 | 20.95 ± 0.06 | 56.6/43.4/0 | n/a |
| deck Step 5, one net | 977 | 136.1 ± 1.2 | 1.584 ± 0.011 | 0.587 ± 0.007 | 3.24 ± 0.04 | 21.20 ± 0.13 | 35.3/64.5/0.2 | n/a |

15 of the 100 cells are always empty ({transition, >=135 GeV} and {endcap, 100-135 and >=135 GeV}, x 5 parameters) and always count as ties, so at most 85 cells can be better. Single-row W/T/L counts move by up to about 2 cells with the bootstrap random stream (`spread.json`).

Limit row: 1 sigma of the mixture of the per-track Gaussians (no draws), no W/T/L (not an estimate per track). DSP: lin.py counting, ceil((150 x hits + 60) x steps x 22 / 108); the LUT is 0 DSP; nets: 392 + ceil(multiplies x 22 / 108) per net (NN1 per hit).

## Table 2: W/T/L per parameter vs U0

| row (W/T/L vs U0, 20 cells each) | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| U1 both sensors, 2 steps | 14/6/0 | 2/17/1 | 10/10/0 | 9/11/0 | 1/19/0 |
| U2 = U1 + one chi2 removal + 1 step | 16/4/0 | 12/8/0 | 16/4/0 | 16/4/0 | 13/7/0 |
| U3 = U2 + 0-DSP LUT | 16/4/0 | 11/9/0 | 16/4/0 | 16/4/0 | 12/8/0 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 14/6/0 | 8/12/0 | 13/7/0 | 13/7/0 | 8/12/0 |
| U4 one hit per layer/disk (lower), U2 recipe | 15/5/0 | 16/4/0 | 14/6/0 | 16/4/0 | 13/7/0 |
| U4b = U4 + upper hits of the kept slots | 16/4/0 | 16/4/0 | 16/4/0 | 16/4/0 | 16/4/0 |
| R2 converged robust fit, both sensors (not FPGA) | 16/4/0 | 13/7/0 | 16/4/0 | 16/4/0 | 12/8/0 |
| R2 + LUT (not FPGA) | 16/4/0 | 12/8/0 | 16/4/0 | 16/4/0 | 12/8/0 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | 17/3/0 | 14/6/0 | 16/4/0 | 17/3/0 | 16/4/0 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 14.2/5.8/0 | 6.8/13.2/0 | 14/6/0 | 12/8/0 | 7.6/12.4/0 |
| manual-gigafitter all three (16x16 on U0), one net | 14.2/5.8/0 | 8.8/11.2/0 | 13/7/0 | 11.4/8.6/0 | 9.2/10.8/0 |
| deck Step 5, one net | 5.8/14/0.2 | 8.4/11.6/0 | 6.7/13.3/0 | 6.7/13.3/0 | 7.7/12.3/0 |

## Table 3: W/T/L per parameter vs U0 + NN2 (manual-gigafitter's NN2, mean over its 5 seeds)

| row (W/T/L vs NN2, 20 cells each) | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 0/5.8/14.2 | 0/13.4/6.6 | 0/6/14 | 0/7.8/12.2 | 0/12.4/7.6 |
| U1 both sensors, 2 steps | 2.2/13.8/4 | 0/17.4/2.6 | 2/13.6/4.4 | 3/14.6/2.4 | 0/18.6/1.4 |
| U2 = U1 + one chi2 removal + 1 step | 12/7.4/0.6 | 7.2/12.8/0 | 11.8/7.4/0.8 | 14.4/4.6/1 | 6.8/13.2/0 |
| U3 = U2 + 0-DSP LUT | 14.8/5.2/0 | 6.8/13.2/0 | 14.8/5.2/0 | 16.4/3.6/0 | 7/13/0 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 0/15.8/4.2 | 0/19.2/0.8 | 0/15/5 | 0/17.4/2.6 | 0/19.2/0.8 |
| U4 one hit per layer/disk (lower), U2 recipe | 4.8/14/1.2 | 7.8/12.2/0 | 5/13.8/1.2 | 5/13.8/1.2 | 8/12/0 |
| U4b = U4 + upper hits of the kept slots | 14/6/0 | 10.2/9.8/0 | 13.4/6.6/0 | 15/5/0 | 9.6/10.4/0 |
| R2 converged robust fit, both sensors (not FPGA) | 12/8/0 | 6.8/13.2/0 | 12/8/0 | 15.2/3.8/1 | 7/13/0 |
| R2 + LUT (not FPGA) | 15/5/0 | 6.8/13.2/0 | 15/5/0 | 16.6/3.4/0 | 7/13/0 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | 15.2/4.8/0 | 8.6/11.4/0 | 15/5/0 | 17/3/0 | 7.8/12.2/0 |

## Table 5: 1 sigma by |eta| region (all pT)

**d0 [um]**, |eta| region

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 63.4 | 124.6 | 319.3 |
| U2 = U1 + one chi2 removal + 1 step | 45.3 | 98.1 | 277.2 |
| U3 = U2 + 0-DSP LUT | 45.7 | 96.1 | 240.6 |
| U4b = U4 + upper hits of the kept slots | 45.2 | 92.5 | 221.5 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 56.2 | 116.4 | 279.3 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 43.1 | 88.0 | 230.3 |

**z0 [mm]**, |eta| region

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 0.964 | 1.469 | 3.589 |
| U2 = U1 + one chi2 removal + 1 step | 0.928 | 1.260 | 3.367 |
| U3 = U2 + 0-DSP LUT | 0.930 | 1.271 | 3.389 |
| U4b = U4 + upper hits of the kept slots | 0.904 | 1.172 | 2.620 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 0.933 | 1.419 | 3.501 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 0.824 | 1.128 | 2.884 |

**phi [mrad]**, |eta| region

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 0.234 | 0.515 | 1.761 |
| U2 = U1 + one chi2 removal + 1 step | 0.174 | 0.404 | 1.502 |
| U3 = U2 + 0-DSP LUT | 0.173 | 0.394 | 1.292 |
| U4b = U4 + upper hits of the kept slots | 0.173 | 0.388 | 1.213 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 0.206 | 0.483 | 1.518 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 0.152 | 0.339 | 1.111 |

**pT [% of pT]**, |eta| region

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 2.09 | 3.08 | 6.17 |
| U2 = U1 + one chi2 removal + 1 step | 1.49 | 2.49 | 4.99 |
| U3 = U2 + 0-DSP LUT | 1.49 | 2.33 | 4.76 |
| U4b = U4 + upper hits of the kept slots | 1.49 | 2.23 | 3.57 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 1.91 | 2.96 | 5.85 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 1.45 | 2.26 | 4.28 |

**eta [1e-4]**, |eta| region

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 22.00 | 18.80 | 24.43 |
| U2 = U1 + one chi2 removal + 1 step | 21.07 | 15.83 | 23.06 |
| U3 = U2 + 0-DSP LUT | 21.06 | 15.86 | 23.07 |
| U4b = U4 + upper hits of the kept slots | 20.71 | 14.18 | 17.23 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 21.19 | 18.19 | 24.29 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 18.77 | 14.24 | 19.39 |


## Table 6: 1 sigma by pT group [GeV] (all |eta|)

**d0 [um]**, pT group [GeV]

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 308.3 | 131.9 | 79.4 | 64.3 | 52.2 |
| U2 = U1 + one chi2 removal + 1 step | 265.7 | 104.3 | 58.2 | 44.6 | 33.8 |
| U3 = U2 + 0-DSP LUT | 238.0 | 98.7 | 59.3 | 44.9 | 33.9 |
| U4b = U4 + upper hits of the kept slots | 236.9 | 93.3 | 55.9 | 45.0 | 33.8 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 253.0 | 122.0 | 73.4 | 57.1 | 47.8 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 214.3 | 90.8 | 53.5 | 41.8 | 33.6 |

**z0 [mm]**, pT group [GeV]

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 2.616 | 1.851 | 1.189 | 1.038 | 0.916 |
| U2 = U1 + one chi2 removal + 1 step | 2.407 | 1.624 | 1.050 | 0.960 | 0.893 |
| U3 = U2 + 0-DSP LUT | 2.411 | 1.625 | 1.062 | 0.968 | 0.877 |
| U4b = U4 + upper hits of the kept slots | 2.104 | 1.377 | 1.000 | 0.937 | 0.882 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 2.561 | 1.780 | 1.170 | 0.997 | 0.887 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 2.081 | 1.449 | 0.948 | 0.852 | 0.806 |

**phi [mrad]**, pT group [GeV]

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 1.675 | 0.567 | 0.296 | 0.224 | 0.170 |
| U2 = U1 + one chi2 removal + 1 step | 1.436 | 0.462 | 0.221 | 0.150 | 0.117 |
| U3 = U2 + 0-DSP LUT | 1.270 | 0.416 | 0.219 | 0.150 | 0.120 |
| U4b = U4 + upper hits of the kept slots | 1.302 | 0.407 | 0.211 | 0.151 | 0.118 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 1.376 | 0.511 | 0.274 | 0.196 | 0.157 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 0.998 | 0.362 | 0.190 | 0.141 | 0.113 |

**pT [% of pT]**, pT group [GeV]

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 3.70 | 4.08 | 3.25 | 3.37 | 3.38 |
| U2 = U1 + one chi2 removal + 1 step | 3.30 | 3.40 | 2.45 | 2.23 | 2.28 |
| U3 = U2 + 0-DSP LUT | 2.54 | 2.87 | 2.25 | 2.21 | 2.31 |
| U4b = U4 + upper hits of the kept slots | 2.97 | 2.92 | 2.30 | 2.24 | 2.31 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 2.95 | 3.58 | 2.90 | 2.97 | 3.18 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 2.16 | 2.58 | 2.15 | 2.17 | 2.32 |

**eta [1e-4]**, pT group [GeV]

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 24.73 | 19.94 | 19.54 | 21.71 | 21.70 |
| U2 = U1 + one chi2 removal + 1 step | 23.30 | 18.38 | 17.15 | 20.28 | 21.01 |
| U3 = U2 + 0-DSP LUT | 23.26 | 18.39 | 17.15 | 20.28 | 21.01 |
| U4b = U4 + upper hits of the kept slots | 20.08 | 15.17 | 15.96 | 19.86 | 20.58 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 24.22 | 19.61 | 18.69 | 20.67 | 21.45 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | 19.57 | 16.27 | 15.49 | 17.45 | 19.10 |


## Table 7: the 100 cells against the limit

The limit is a Gaussian Cramer-Rao bound; it is not a strict floor for the 1 sigma of non-Gaussian errors, and fits on the same hits (U2, U3, R2, R2 + LUT) fall below it in several cells. 15 of the 100 cells are empty (no limit, not counted).

| row | cells (of 100) with 1 sigma below the limit | cells with 1 sigma within 10 % above the limit |
|---|---|---|
| U0 lower sensor, 2 steps | 1 | 1 |
| U1 both sensors, 2 steps | 1 | 1 |
| U2 = U1 + one chi2 removal + 1 step | 6 | 28 |
| U3 = U2 + 0-DSP LUT | 7 | 36 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 2 | 0 |
| U4 one hit per layer/disk (lower), U2 recipe | 8 | 9 |
| U4b = U4 + upper hits of the kept slots | 22 | 39 |
| R2 converged robust fit, both sensors (not FPGA) | 9 | 26 |
| R2 + LUT (not FPGA) | 10 | 36 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | 22 | 42 |
| manual-gigafitter plain (= U0) | 1 | 1 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 1 | 3 |
| manual-gigafitter all three (16x16 on U0), one net | 1 | 3 |
| deck Step 5, one net | 0 | 2 |
