# The gigafitter on CMS's official L1 stubs, against the L1 Kalman filters (Study A, 2026-12-02)

Folder: `hls4ml/manual-gigafitter/stubs` (cluster mirror `$O/hls4ml/manual-gigafitter/stubs`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4.
W/T/L = better / tie / worse in a paired bootstrap 95 % interval (B = 400 resamples, kf-holistic `report.boot` / `verdict` unchanged), cells = parameter x 7 pT bins x 4 |eta| regions (all, barrel, transition, endcap): beam 112 cells, d0 28 cells.

## 1. Result in short (gun17, no pileup)

- Gigafit on stubs (lower-sensor hit, geometric stub errors, no bend, no scattering kinks) + Lorentz + LUT vs official KF: beam 92/9/11, d0 24/4/0. These counts depend on the bootstrap seed for cells at the 95 % boundary: with seed 11, d0 is 25/2/1 and PU200 beam 90/10/12 (section 6b).
- The row 'kf-holistic final + test-fitted LUT' uses a LUT cross-fitted on the gun17 test muons (not a training-sample LUT): read it as slightly optimistic.
- Same row vs improved KF + LUT: beam 0/2/110, d0 0/0/28. The improved KF (scattering process noise, bend, pre-first-stub kink) is better in 110 of 112 beam cells and in all 28 d0 cells.
- Where the gigafit loses to the official KF (beam, + Lorentz + LUT): z0|all|2-5 (1.3855), phi|all|2-5 (1.0751), eta|all|2-5 (1.1518), z0|barrel|2-5 (1.1393), phi|barrel|2-5 (1.174), phi|barrel|5-10 (1.1196), z0|transition|2-5 (1.4063), phi|transition|2-5 (1.1017), eta|transition|2-5 (1.2234), z0|endcap|2-5 (1.4955), eta|endcap|2-5 (1.2353) (cell = parameter|region|pT bin [GeV], ratio of 1 sigma gigafit / official KF in brackets). All at 2-10 GeV, in z0, phi and eta (consistent with scattering, which the gigafit has no term for; not tested by an ablation). pT: no cell worse. d0: no cell worse with the seed of the tables (7), but one boundary cell is worse with another bootstrap seed (section 6b: barrel, 2-5 GeV, ratio 1.07).
- Lorentz shift (0 DSP) is worth much at high pT: pT >= 135 GeV 4.405 % raw, 3.252 % with the shift, 3.066 % with the LUT (improved KF + LUT 2.485 %, official KF 4.933 %).
- Cost: 265 DSP per 2-step gigafit on stubs as `kf-improve/cost.py` counts (FastFit seed not counted; lin.py's own model: 392 DSP). One fit chain gives one mode: the beam-mode fit (z0, phi, pT, eta) and the free-mode fit (d0) are two chains, so the gigafit rows cost 530 DSP (lin.py 784); improved KF 185 to 308 DSP, official KF 79 / 111 DSP.
- PU200 muons, nothing refitted: gigafit + Lorentz + LUT vs official KF beam 90/8/14, d0 24/4/0; vs improved KF + LUT beam 0/8/104, d0 0/1/27.
- Neural nets (75 runs finished: 8000 steps, 0 skipped steps in all; gun17, one net = mean over 5 seeds, section 7): they beat the official KF (beam 102 to 106 of 112 cells W, 0 to 1 L; d0 27/1/0), never lose to the gigafit + Lorentz they start from (beam 72 to 83 W; d0 13 to 14 W), do not beat the improved KF + LUT (0 to 0.2 W of 112 beam cells; d0 0/7/21) and are behind the Frankenstein c 16x16 (0 W in beam and d0).
- Nets vs the gigafit + Lorentz + LUT (a table, no net: 530 DSP for its two fits): beam 58/52/2 (NN2), 58/52/2 (NN3), 70/41/1 (NN123); d0 12/13/3 (all three about the same). Nets win in z0 and eta (z0 2-5 GeV 2.665 mm LUT vs 1.75 to 1.90 mm nets) and also in phi at low pT (12 of 28 cells, 0 to 1 lost; phi 2-5 GeV 1.317 mrad LUT vs 1.035 to 1.067 mrad nets). pT >= 135 GeV is a statistical tie (3.066 % LUT vs 3.09 to 3.13 % nets; NN3 and NN123 T in every seed, NN2 T in 2 of 5 seeds and L in 3). d0 >= 135 GeV is better with the LUT (84.8 um vs 89.8 to 90.7 um; L in every seed, all three configurations). The LUT therefore captures the pT gain, and the nets add z0, eta and low-pT phi.
- DSP (fit chains x 265 + nets; lin.py 392 per fit): NN3 1,965 (2,219; 2 fits), NN2 3,575 (4,525; 5 fits + 5 C1 solves; 2,910 without the C1 solves), NN123 8,271 (9,221; 5 fits; 7,606 without C1); 5-seed mean prediction 7,705 / 17,875 / 41,355 (NN2 and NN123: 25 fits; not worth it, within a few percent of one net). Frankenstein c 16x16 at 1,711 to 1,834 DSP does better than every gigafit net row and costs less than NN2 (3,575) and NN123 (8,271); NN3 (1,965) is within 130 to 250 DSP of it.
- PU200 (nothing refitted): same ordering (section 7.4).

## 2. What was done

| file | does |
|---|---|
| `dump_stubs.py`, `dump_all.sh` | official final stub list of every muon as gigafitter arrays (raw hit `hr`, Lorentz-shifted hit `hl`, error-ellipse axes `U`, variances `lam`, `radl`, mask, truth) -> `data/{g17_0,g17_1,pu_0,pu_1,tr_0,w_1}.npz` (cluster) |
| `gfs.py` | imports `../gf.py` and replaces `errors` (kf-holistic conventions, global frame), `normal` (beam line row) and `NS`; `load`, `run_fit`, `plain_n` |
| `run_gigafit.py` | gigafit on all dumps -> `data/rows_*.npz` (cluster); `--ns` writes `ns.json` |
| `parity.py` | parity of the torch fit with kf-holistic `fitlib.wfit` and lin.py on the same stubs -> `parity.json` |
| `cost_gf.py` | multiply / DSP count as `kf-improve/cost.py` -> `cost_gf.json` |
| `evaluate_stubs.py` | 1 sigma tables, W/T/L, limit, other filters' per-muon outputs -> `results_{g17,pu}.json`, `tables_{g17,pu}.md` (all four eta regions, all bins) |
| `mkjobs.py`, `jobs.txt`, `queue_claim.sh`, `launch.sh`, `train_nets.py` | 75-run net grid (finished, section 7), own `claims/` and `runs/` |
| `evaluate_nets.py`, `make_nets_md.py` | adds the nets to the tables and W/T/L (vs official KF, improved KF + LUT, gigafit + Lorentz, gigafit + Lorentz + LUT, Frankenstein c 16x16), with DSP -> `results_nets_{g17,pu}.json`, `tables_nets_{g17,pu}.md` |
| `run.sh`, `sync.sh`, `pull.sh`, `make_report.py` | environment, code up, results down, this report |

- Samples (counts equal kf-nn's): gun17 39,486 beam muons (prompt track) and 39,616 free muons (extended track); trA+trB 394,678 prompt muons (355,180 in the training part, hold = (evt // 7) mod 10 = 0, 39,498 in the holdout); wA+wB 185,750 wide-vertex muons (167,227 in the training part); PU200 muons 39,265 beam / 39,445 free (loosely genuine tracks, as kf-nn).
- Hit = lower-sensor stub position (`common.assemble`, bend = False), covariance = pitch/sqrt12 across the strip, length/sqrt12 along, rotated by the module axes (kf-holistic), + (5 um)^2 floor on the normal (`dump.axes`, as lin.py). Raw = Pin as L1 sees it; Lorentz = Pin + per-module shift of the module table (0 DSP). No bend pseudo-hit, no scattering kinks.
- NS = 6 (largest stub count of every sample, `ns.json`); 4 to 6 stubs per track, mean 5.74 (beam) / 5.75 (free) on gun17.
- Fit = FastFit seed (Kasa circle + z line) + 2 weighted Gauss-Newton steps (`gf.plain`, float64), as `../gf.py`.
- Beam mode (z0, phi, pT, eta cells): the d0 treatment of kf-holistic / kf-nn K4c: the beam line as one more measurement, perigee d = 0 +- 10 um (`fitlib.BS` = 1e-3 cm), added to the normal equations of each Gauss-Newton step (`gfs.normal`). Free mode (d0 cells): no beam line, 5 free parameters, extended-track stubs.
- LUT = kf-nn `lut_err`: median error per (charge sign of c, |eta| bin 0.2, |c| octile) of the fit's own c and eta, from the training part of trA+trB (beam) / wA+wB (d0), frozen, applied to gun17 and PU200 (never fitted on test muons); on top of the Lorentz hits.
- Other rows: official KF, improved KF K4c, FastFit + net 16x16 and Frankenstein c 16x16 from kf-nn (`evaluate.models`, d0 nets from the wide-box runs `runs_d0w`); firmware KF as `kf-limit/report_limit.firmware`; kf-holistic final ("P2 pre-kink 0.08 at 8cm") + parity cross-fitted LUT as kf-limit; Cramer-Rao limit = L4m of `kf-limit/lim_{A,B}.npz`, 1 sigma of the Gaussian mixture of the per-muon limits (`mix1s`). Muons matched by (event, pT, eta, phi).
- Common muons: beam 39,447 of 39,486 (the 39 muons without a firmware track drop out, so firmware, limit and all other rows share the same muons), free 39,616 of 39,616 (firmware has no d0). PU200: 39,265 beam, 39,445 free.

## 3. 1 sigma, gun17 (all |eta|)

| model | pT 2-5 GeV [% of pT] | pT >=135 GeV [% of pT] | z0 2-5 GeV [mm] | z0 >=135 GeV [mm] | phi 2-5 GeV [mrad] | phi >=135 GeV [mrad] | eta 2-5 GeV [1e-4] | eta >=135 GeV [1e-4] | d0 2-5 GeV [um] | d0 >=135 GeV [um] |
|---|---|---|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 1.493 | 4.405 | 2.707 | 1.296 | 1.401 | 0.1121 | 36.22 | 16.58 | 536.8 | 124.7 |
| gigafit + Lorentz | 1.496 | 3.252 | 2.665 | 1.247 | 1.423 | 0.08242 | 35.81 | 16.09 | 538.3 | 90.6 |
| gigafit + Lorentz + LUT | 1.153 | 3.066 | 2.665 | 1.247 | 1.317 | 0.08108 | 35.77 | 16.15 | 475.5 | 84.83 |
| official KF | 1.412 | 4.933 | 1.923 | 1.73 | 1.225 | 0.1246 | 31.05 | 21 | 471.1 | 133.8 |
| official KF + LUT | 1.229 | 4.69 | 1.933 | 1.725 | 1.164 | 0.122 | 31.03 | 21 | 462.5 | 139.9 |
| firmware KF | 1.549 | 9.349 | 2.588 | 2.333 | 1.22 | 0.2134 | 37.03 | 26.95 | - | - |
| improved KF | 1.809 | 2.663 | 1.736 | 1.101 | 1.114 | 0.06634 | 29.44 | 14.55 | 471.4 | 70.05 |
| improved KF + LUT | 1.043 | 2.485 | 1.743 | 1.102 | 1.03 | 0.06637 | 29.57 | 14.57 | 405.6 | 67.68 |
| kf-holistic final + test-fitted LUT | 1.04 | 2.501 | 1.747 | 1.107 | 1.033 | 0.06649 | 29.25 | 14.69 | 404.6 | 66.94 |
| FastFit + net (old method) 16x16 | 1.655 | 7.812 | 2.005 | 1.769 | 1.433 | 0.1826 | 32.1 | 22.16 | 556.3 | 188.6 |
| Frankenstein c 16x16 | 1.027 | 2.473 | 1.712 | 1.043 | 1.03 | 0.06613 | 29.55 | 13.92 | 386.9 | 65.41 |
| Cramer-Rao limit (L4m) | 0.7524 | 2.486 | 1.547 | 1.022 | 0.9771 | 0.06926 | 26.7 | 13.44 | 344.2 | 66.77 |

Every pT bin, all |eta| (regions barrel, transition, endcap in `tables_g17.md`):

z0 [mm], beam mode, all |eta|

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 2.707 | 1.776 | 1.41 | 1.352 | 1.291 | 1.305 | 1.296 |
| gigafit + Lorentz | 2.665 | 1.728 | 1.348 | 1.289 | 1.219 | 1.256 | 1.247 |
| gigafit + Lorentz + LUT | 2.665 | 1.721 | 1.345 | 1.287 | 1.219 | 1.249 | 1.247 |
| official KF | 1.923 | 1.809 | 1.734 | 1.753 | 1.719 | 1.679 | 1.73 |
| official KF + LUT | 1.933 | 1.808 | 1.733 | 1.748 | 1.719 | 1.679 | 1.725 |
| firmware KF | 2.588 | 2.353 | 2.353 | 2.335 | 2.317 | 2.293 | 2.333 |
| improved KF | 1.736 | 1.47 | 1.239 | 1.157 | 1.085 | 1.091 | 1.101 |
| improved KF + LUT | 1.743 | 1.469 | 1.24 | 1.16 | 1.092 | 1.093 | 1.102 |
| kf-holistic final + test-fitted LUT | 1.747 | 1.479 | 1.251 | 1.165 | 1.096 | 1.09 | 1.107 |
| FastFit + net (old method) 16x16 | 2.005 | 1.818 | 1.749 | 1.774 | 1.747 | 1.738 | 1.769 |
| Frankenstein c 16x16 | 1.712 | 1.419 | 1.177 | 1.087 | 1.053 | 1.042 | 1.043 |
| Cramer-Rao limit (L4m) | 1.547 | 1.291 | 1.115 | 1.043 | 1.021 | 1.022 | 1.022 |

phi [mrad], beam mode, all |eta|

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 1.401 | 0.6343 | 0.2746 | 0.1512 | 0.1243 | 0.1161 | 0.1121 |
| gigafit + Lorentz | 1.423 | 0.6311 | 0.2638 | 0.1325 | 0.09668 | 0.08816 | 0.08242 |
| gigafit + Lorentz + LUT | 1.317 | 0.5853 | 0.2463 | 0.1286 | 0.09527 | 0.08727 | 0.08108 |
| official KF | 1.225 | 0.5675 | 0.2709 | 0.1608 | 0.138 | 0.1302 | 0.1246 |
| official KF + LUT | 1.164 | 0.54 | 0.2567 | 0.1585 | 0.1368 | 0.1309 | 0.122 |
| firmware KF | 1.22 | 0.583 | 0.3149 | 0.2346 | 0.2152 | 0.2107 | 0.2134 |
| improved KF | 1.114 | 0.5157 | 0.234 | 0.1221 | 0.08649 | 0.07477 | 0.06634 |
| improved KF + LUT | 1.03 | 0.4916 | 0.2213 | 0.1163 | 0.08413 | 0.07434 | 0.06637 |
| kf-holistic final + test-fitted LUT | 1.033 | 0.498 | 0.2225 | 0.1163 | 0.08383 | 0.07415 | 0.06649 |
| FastFit + net (old method) 16x16 | 1.433 | 0.5799 | 0.2847 | 0.1954 | 0.1726 | 0.1704 | 0.1826 |
| Frankenstein c 16x16 | 1.03 | 0.4921 | 0.2178 | 0.1166 | 0.08211 | 0.07391 | 0.06613 |
| Cramer-Rao limit (L4m) | 0.9771 | 0.4692 | 0.2061 | 0.1087 | 0.08135 | 0.07338 | 0.06926 |

pT [% of pT], beam mode, all |eta|

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 1.493 | 1.418 | 1.504 | 1.812 | 2.514 | 3.265 | 4.405 |
| gigafit + Lorentz | 1.496 | 1.407 | 1.474 | 1.679 | 2.07 | 2.571 | 3.252 |
| gigafit + Lorentz + LUT | 1.153 | 1.028 | 1.12 | 1.396 | 1.845 | 2.404 | 3.066 |
| official KF | 1.412 | 1.4 | 1.527 | 1.986 | 2.785 | 3.669 | 4.933 |
| official KF + LUT | 1.229 | 1.134 | 1.252 | 1.751 | 2.604 | 3.609 | 4.69 |
| firmware KF | 1.549 | 1.52 | 1.86 | 2.931 | 4.602 | 6.267 | 9.349 |
| improved KF | 1.809 | 1.676 | 1.529 | 1.581 | 1.847 | 2.251 | 2.663 |
| improved KF + LUT | 1.043 | 0.9913 | 1.057 | 1.272 | 1.564 | 1.949 | 2.485 |
| kf-holistic final + test-fitted LUT | 1.04 | 0.9928 | 1.064 | 1.263 | 1.582 | 1.961 | 2.501 |
| FastFit + net (old method) 16x16 | 1.655 | 1.384 | 1.647 | 2.815 | 5.184 | 6.402 | 7.812 |
| Frankenstein c 16x16 | 1.027 | 0.9718 | 1.045 | 1.248 | 1.563 | 1.929 | 2.473 |
| Cramer-Rao limit (L4m) | 0.7524 | 0.78 | 0.8903 | 1.12 | 1.456 | 1.86 | 2.486 |

eta [1e-4], beam mode, all |eta|

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 36.22 | 24.12 | 18.71 | 17.61 | 16.75 | 16.69 | 16.58 |
| gigafit + Lorentz | 35.81 | 23.71 | 18 | 16.69 | 16.37 | 16.36 | 16.09 |
| gigafit + Lorentz + LUT | 35.77 | 23.6 | 18 | 16.69 | 16.33 | 16.37 | 16.15 |
| official KF | 31.05 | 24.66 | 21.64 | 21.26 | 21.04 | 20.94 | 21 |
| official KF + LUT | 31.03 | 24.76 | 21.64 | 21.25 | 21.04 | 21.08 | 21 |
| firmware KF | 37.03 | 29.51 | 27.33 | 26.47 | 26.53 | 26.62 | 26.95 |
| improved KF | 29.44 | 21.64 | 16.78 | 14.99 | 14.71 | 14.6 | 14.55 |
| improved KF + LUT | 29.57 | 21.54 | 16.75 | 14.94 | 14.77 | 14.56 | 14.57 |
| kf-holistic final + test-fitted LUT | 29.25 | 21.7 | 16.82 | 15.01 | 14.87 | 14.71 | 14.69 |
| FastFit + net (old method) 16x16 | 32.1 | 25.68 | 22.51 | 22.52 | 21.75 | 21.99 | 22.16 |
| Frankenstein c 16x16 | 29.55 | 20.85 | 16.08 | 14.4 | 14.21 | 14 | 13.92 |
| Cramer-Rao limit (L4m) | 26.7 | 18.69 | 14.91 | 13.62 | 13.54 | 13.54 | 13.44 |

d0 [um], free mode, all |eta|

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 536.8 | 277.1 | 159.4 | 132.8 | 125.4 | 124.5 | 124.7 |
| gigafit + Lorentz | 538.3 | 266.4 | 136.3 | 101.3 | 90.6 | 90.22 | 90.6 |
| gigafit + Lorentz + LUT | 475.5 | 230.2 | 125.8 | 99.74 | 93.77 | 87.02 | 84.83 |
| official KF | 471.1 | 262.2 | 166.8 | 139.1 | 136.2 | 133.4 | 133.8 |
| official KF + LUT | 462.5 | 247.7 | 163.2 | 143.1 | 142.9 | 124.1 | 139.9 |
| improved KF | 471.4 | 240.5 | 121.8 | 82.71 | 74.11 | 72.92 | 70.05 |
| improved KF + LUT | 405.6 | 210.3 | 110.9 | 81.7 | 76.96 | 70.97 | 67.68 |
| kf-holistic final + test-fitted LUT | 404.6 | 210.9 | 111.5 | 81.37 | 74.96 | 72.84 | 66.94 |
| FastFit + net (old method) 16x16 | 556.3 | 301.7 | 202.2 | 185.6 | 180.8 | 175.8 | 188.6 |
| Frankenstein c 16x16 | 386.9 | 205.4 | 111.2 | 81.21 | 71.69 | 70.54 | 65.41 |
| Cramer-Rao limit (L4m) | 344.2 | 177 | 98.08 | 73.86 | 67.74 | 66.76 | 66.77 |

## 4. W/T/L, gun17

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT | DSP |
|---|---|---|---|---|---|
| gigafit, raw stubs | 72/22/18 | 0/1/111 | 15/6/7 | 0/0/28 | 530 (2 fits of 265; lin.py: 784) |
| gigafit + Lorentz | 86/10/16 | 0/2/110 | 21/2/5 | 0/0/28 | 530 (2 fits of 265; lin.py: 784) |
| gigafit + Lorentz + LUT | 92/9/11 | 0/2/110 | 24/4/0 | 0/0/28 | 530 (2 fits of 265; lin.py: 784) |
| official KF | - | 0/5/107 | - | 0/1/27 | 79 (4 par) / 111 (5 par) |
| official KF + LUT | 22/90/0 | 0/7/105 | 8/14/6 | 0/1/27 | 79 / 111 |
| firmware KF | 1/8/103 | 0/0/112 | - | - | not available |
| improved KF | 102/8/2 | 0/85/27 | 23/4/1 | 2/13/13 | 185 to 308 |
| improved KF + LUT | 107/5/0 | - | 27/1/0 | - | 185 to 308 |
| kf-holistic final + test-fitted LUT | 107/5/0 | 0/109/3 | 27/1/0 | 1/24/3 | 683 |
| FastFit + net (old method) 16x16 | 9/37/66 | 0/1/111 | 1/6/21 | 0/0/28 | 846 |
| Frankenstein c 16x16 | 109/3/0 | 44/68/0 | 27/1/0 | 9/18/1 | 1,711 to 1,834 |

- DSP: gigafit rows = 2 Gauss-Newton steps x (hits x 88 + 80) + 2 x hits x 11 multiplies at 5.74 hits = 1299 multiplies, ceil(x 22/108) = 265 DSP (3 steps: 397); beam line row adds 1 multiply per step; the beam-mode and the d0 free-mode fits are two chains, so every gigafit row costs 2 x 265 = 530 DSP (lin.py 784); FastFit seed, Lorentz table and LUT not counted (0). lin.py 'odr 2 steps' on reco hits: 392 DSP (a different, rougher model: 150 multiplies per measurement per step + 60 per solve). Other rows: kf-nn report section 6 and `kf-improve/cost.md`; firmware KF: no number exists.
- Net DSP and totals: `evaluate_nets.py` (DSP = fit + nets).

W/T/L per parameter against improved KF + LUT (28 cells each, gun17):

| model | z0 | phi | pT | eta | d0 |
|---|---|---|---|---|---|
| gigafit, raw stubs | 0/0/28 | 0/0/28 | 0/1/27 | 0/0/28 | 0/0/28 |
| gigafit + Lorentz | 0/0/28 | 0/0/28 | 0/1/27 | 0/1/27 | 0/0/28 |
| gigafit + Lorentz + LUT | 0/0/28 | 0/0/28 | 0/2/26 | 0/0/28 | 0/0/28 |
| official KF | 0/2/26 | 0/0/28 | 0/1/27 | 0/2/26 | 0/1/27 |
| official KF + LUT | 0/2/26 | 0/2/26 | 0/1/27 | 0/2/26 | 0/1/27 |
| firmware KF | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | - |
| improved KF | 0/28/0 | 0/16/12 | 0/13/15 | 0/28/0 | 2/13/13 |
| kf-holistic final + test-fitted LUT | 0/26/2 | 0/28/0 | 0/28/0 | 0/27/1 | 1/24/3 |
| FastFit + net (old method) 16x16 | 0/0/28 | 0/0/28 | 0/0/28 | 0/1/27 | 0/0/28 |
| Frankenstein c 16x16 | 18/10/0 | 4/24/0 | 3/25/0 | 19/9/0 | 9/18/1 |

W/T/L per parameter against official KF (28 cells each, gun17):

| model | z0 | phi | pT | eta | d0 |
|---|---|---|---|---|---|
| gigafit, raw stubs | 20/4/4 | 12/6/10 | 20/7/1 | 20/5/3 | 15/6/7 |
| gigafit + Lorentz | 22/2/4 | 18/2/8 | 24/3/1 | 22/3/3 | 21/2/5 |
| gigafit + Lorentz + LUT | 22/2/4 | 21/3/4 | 27/1/0 | 22/3/3 | 24/4/0 |
| official KF + LUT | 0/28/0 | 8/20/0 | 14/14/0 | 0/28/0 | 8/14/6 |
| firmware KF | 0/0/28 | 1/7/20 | 0/1/27 | 0/0/28 | - |
| improved KF | 26/2/0 | 28/0/0 | 22/4/2 | 26/2/0 | 23/4/1 |
| improved KF + LUT | 26/2/0 | 28/0/0 | 27/1/0 | 26/2/0 | 27/1/0 |
| kf-holistic final + test-fitted LUT | 26/2/0 | 28/0/0 | 27/1/0 | 26/2/0 | 27/1/0 |
| FastFit + net (old method) 16x16 | 0/19/9 | 4/5/19 | 3/4/21 | 2/9/17 | 1/6/21 |
| Frankenstein c 16x16 | 27/1/0 | 28/0/0 | 28/0/0 | 26/2/0 | 27/1/0 |

## 5. PU200 muons (nothing refitted: LUT from the no-pileup training, module table frozen)

| model | pT 2-5 GeV [% of pT] | pT >=135 GeV [% of pT] | z0 2-5 GeV [mm] | z0 >=135 GeV [mm] | phi 2-5 GeV [mrad] | phi >=135 GeV [mrad] | eta 2-5 GeV [1e-4] | eta >=135 GeV [1e-4] | d0 2-5 GeV [um] | d0 >=135 GeV [um] |
|---|---|---|---|---|---|---|---|---|---|---|
| gigafit, raw stubs | 1.347 | 4.554 | 2.789 | 1.393 | 1.36 | 0.116 | 37.16 | 17.48 | 526.2 | 126.1 |
| gigafit + Lorentz | 1.365 | 3.33 | 2.751 | 1.345 | 1.344 | 0.08474 | 37.42 | 16.86 | 526.9 | 89.88 |
| gigafit + Lorentz + LUT | 1.08 | 3.182 | 2.732 | 1.345 | 1.247 | 0.08227 | 37.35 | 16.91 | 469.4 | 87.5 |
| official KF | 1.316 | 5.095 | 1.935 | 1.79 | 1.183 | 0.1287 | 32.78 | 22.22 | 469.5 | 135.8 |
| official KF + LUT | 1.127 | 4.812 | 1.935 | 1.77 | 1.117 | 0.128 | 32.95 | 22.19 | 447.4 | 142.6 |
| improved KF | 1.595 | 2.879 | 1.846 | 1.188 | 1.04 | 0.07184 | 31.09 | 15.38 | 469.8 | 71.1 |
| improved KF + LUT | 1.014 | 2.608 | 1.818 | 1.186 | 1.036 | 0.07031 | 31.07 | 15.45 | 424.4 | 71.55 |
| FastFit + net (old method) 16x16 | 1.598 | 7.648 | 2.046 | 1.83 | 1.396 | 0.1797 | 33.84 | 23.61 | 563.9 | 191.4 |
| Frankenstein c 16x16 | 0.9892 | 2.621 | 1.703 | 1.133 | 1.028 | 0.07028 | 29.94 | 15.08 | 423.8 | 68.72 |

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT | DSP |
|---|---|---|---|---|---|
| gigafit, raw stubs | 70/24/18 | 0/2/110 | 14/11/3 | 0/0/28 | 530 (2 fits of 265; lin.py: 784) |
| gigafit + Lorentz | 87/9/16 | 0/4/108 | 22/2/4 | 0/0/28 | 530 (2 fits of 265; lin.py: 784) |
| gigafit + Lorentz + LUT | 90/8/14 | 0/8/104 | 24/4/0 | 0/1/27 | 530 (2 fits of 265; lin.py: 784) |
| official KF | - | 0/7/105 | - | 0/2/26 | 79 (4 par) / 111 (5 par) |
| official KF + LUT | 19/93/0 | 0/8/104 | 7/13/8 | 0/3/25 | 79 / 111 |
| improved KF | 100/10/2 | 0/91/21 | 23/3/2 | 2/15/11 | 185 to 308 |
| improved KF + LUT | 105/7/0 | - | 26/2/0 | - | 185 to 308 |
| FastFit + net (old method) 16x16 | 10/40/62 | 0/6/106 | 1/6/21 | 0/0/28 | 846 |
| Frankenstein c 16x16 | 107/5/0 | 37/75/0 | 28/0/0 | 9/18/1 | 1,711 to 1,834 |

Per parameter vs improved KF + LUT (PU200):

| model | z0 | phi | pT | eta | d0 |
|---|---|---|---|---|---|
| gigafit, raw stubs | 0/0/28 | 0/0/28 | 0/2/26 | 0/0/28 | 0/0/28 |
| gigafit + Lorentz | 0/1/27 | 0/0/28 | 0/2/26 | 0/1/27 | 0/0/28 |
| gigafit + Lorentz + LUT | 0/1/27 | 0/0/28 | 0/5/23 | 0/2/26 | 0/1/27 |
| official KF | 0/2/26 | 0/2/26 | 0/1/27 | 0/2/26 | 0/2/26 |
| official KF + LUT | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 | 0/3/25 |
| improved KF | 0/28/0 | 0/19/9 | 0/16/12 | 0/28/0 | 2/15/11 |
| FastFit + net (old method) 16x16 | 0/2/26 | 0/2/26 | 0/1/27 | 0/1/27 | 0/0/28 |
| Frankenstein c 16x16 | 17/11/0 | 3/25/0 | 4/24/0 | 13/15/0 | 9/18/1 |

- Every pT bin and region: `tables_pu.md`. Firmware KF, kf-holistic final and the limit exist for gun17 only.

## 6. Parity of the torch gigafit on stubs (random 2,000 tracks of the whole gun17 sample, 2 to 200 GeV, raw stub hits)

| mode, quantity | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| beam A: max abs estimate difference, converged torch vs kf-holistic wfit | 1.3e-05 | 1.3e-05 | 9.7e-07 | 7.6e-06 | 7.2e-05 |
| beam A: max difference of the predicted sigma (same units) | 0.00036 | 0.00098 | 3.5e-05 | 0.0014 | 0.0051 |
| beam A: max relative difference of the predicted sigma | 3.6e-05 | 2.1e-04 | 9.9e-05 | 1.0e-04 | 2.0e-04 |
| beam A: max abs estimate difference in reference sigma | 1.3e-06 | 4.9e-06 | 4.8e-06 | 4.7e-06 | 4.6e-06 |
| free A: max abs estimate difference, converged torch vs kf-holistic wfit | 0.001 | 1.3e-05 | 5e-06 | 0.028 | 6.1e-05 |
| free A: max difference of the predicted sigma (same units) | 0.72 | 0.0014 | 0.00028 | 16 | 0.0062 |
| free A: max relative difference of the predicted sigma | 1.2e-03 | 2.3e-04 | 8.5e-05 | 3.0e-04 | 2.2e-04 |
| free A: max abs estimate difference in reference sigma | 4.5e-06 | 3.7e-06 | 4.3e-06 | 4.1e-06 | 3.6e-06 |
| free B: 2 steps vs lin.py numpy 'odr 2 steps', max abs perigee difference in sigma (order kappa, phi0, d, z0, tanl) | 3.1e-05 | 6.2e-05 | 7.0e-05 | 5.4e-05 | 5.6e-05 |

- A: independent reference = kf-holistic `fitlib.wfit` (scipy Levenberg-Marquardt to convergence on the whitened 3D residuals, one arc length per hit, beam line in beam mode), no kinks, no bend. The torch fit run for 12 Gauss-Newton steps agrees to 5e-6 sigma in the estimates and 1.2e-3 (relative, d0 free; at most 3e-4 for the other parameters) in the predicted sigmas. The remaining difference in the sigma is the finite-difference propagation of `fitlib.sigma` against the analytic one of `gf.sigmas`.
- B: lin.py is the numpy 'odr 2 steps' (no beam row, so free mode only): agreement 7e-5 sigma on 2,000 random tracks, 0 failures.
- C (2 steps vs converged; the columns are in perigee order kappa, phi0, d, z0, tanl, not the report order; in beam mode d is pinned by the beam line):

| 2 steps vs converged, random 2,000 tracks of the whole gun17 sample | kappa | phi0 | d | z0 | tanl | tracks off by > 0.5 sigma (any) |
|---|---|---|---|---|---|---|
| beam: p99 of abs(estimate difference) in sigma | 0.039 | 0.024 | 0.001 | 0.019 | 0.020 | 6 of 2000 |
| beam: max abs(estimate difference) in sigma | 223 | 12.1 | 2.21 | 8.22 | 13.6 | |
| beam: max relative difference of the predicted sigma | 8.9e-05 | 0.073 | 0.19 | 0.91 | 0.046 | |
| free: p99 of abs(estimate difference) in sigma | 0.029 | 0.025 | 0.020 | 0.009 | 0.011 | 2 of 2000 |
| free: max abs(estimate difference) in sigma | 0.307 | 1.24 | 6.05 | 0.61 | 0.287 | |
| free: max relative difference of the predicted sigma | 0.00079 | 0.00034 | 0.00037 | 0.031 | 0.00029 | |

- C on the whole sample (2 steps vs 20 steps, all muons, Lorentz hits; `parity_full.py`):

| whole gun17 sample, 2 vs 20 steps (Lorentz hits) | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV | all |
|---|---|---|---|---|---|---|---|---|
| beam: muons | 2171 | 3548 | 14014 | 4170 | 4148 | 3910 | 7525 | 39486 |
| beam: muons with a 2-step estimate off by > 0.5 sigma (z0, phi, pT or eta) | 0 | 0 | 0 | 2 | 4 | 9 | 45 | 60 |
| beam: 1 sigma of z0 [mm], 2 steps / 20 steps | 2.668 / 2.6702 | 1.7314 / 1.7303 | 1.3507 / 1.3505 | 1.2895 / 1.2892 | 1.2198 / 1.2195 | 1.2561 / 1.2545 | 1.2471 / 1.2417 | |
| beam: 1 sigma of phi [mrad], 2 steps / 20 steps | 1.4214 / 1.4202 | 0.63078 / 0.6308 | 0.26397 / 0.264 | 0.13249 / 0.13243 | 0.09666 / 0.09666 | 0.08846 / 0.08804 | 0.08251 / 0.08165 | |
| beam: 1 sigma of pt [% of pT], 2 steps / 20 steps | 1.4959 / 1.4959 | 1.4082 / 1.408 | 1.4743 / 1.4745 | 1.6782 / 1.6785 | 2.0696 / 2.0677 | 2.5788 / 2.5749 | 3.2529 / 3.2367 | |
| beam: 1 sigma of eta [1e-4], 2 steps / 20 steps | 35.799 / 35.8 | 23.682 / 23.722 | 18.003 / 18 | 16.689 / 16.687 | 16.361 / 16.362 | 16.361 / 16.336 | 16.086 / 16.052 | |
| free: muons | 2183 | 3558 | 14071 | 4178 | 4158 | 3918 | 7550 | 39616 |
| free: muons with a 2-step estimate off by > 0.5 sigma (d0) | 2 | 0 | 0 | 1 | 4 | 10 | 37 | 54 |
| free: 1 sigma of d0 [um], 2 steps / 20 steps | 538.3 / 538.18 | 266.42 / 266.4 | 136.31 / 136.36 | 101.32 / 101.24 | 90.601 / 90.638 | 90.217 / 90.016 | 90.597 / 89.223 | |

- C result: the 2-step fit is not converged for about 0.15 % of the muons (beam 60 of 39486, free 54 of 39616; 0.5 sigma threshold), almost all at pT >= 65 GeV (cause not investigated). Their chi2 is of order 1e5 (median 4.3e+05 beam, 3.8e+05 free; median over all muons 5.8) and 25 of each mode have a pT (beam) or d0 (free) error above 5 of their own predicted sigma. The fits are finite (0 non-finite chi2), so a finiteness check does not catch them. The rows keep 2 steps (the gigafitter's definition, 265 DSP); more steps remove them (the 20-step fit agrees with kf-holistic `wfit` on 60 of 66 / 74 of 80 of the verifier's cases), but a 3-step variant costs 397 DSP and was not evaluated. Effect on the tables: at most 1.5 % of the 1 sigma (d0 >= 135 GeV 90.60 um with 2 steps, 89.22 um with 20 steps), pT >= 135 GeV 3.253 % vs 3.237 %, phi >= 135 GeV 0.0825 mrad vs 0.0817 mrad, z0 >= 135 GeV 1.247 mm vs 1.242 mm, eta >= 135 GeV 16.09 vs 16.05 (1e-4); at pT < 65 GeV below 0.3 %.
- D: torch `params(p)` equals `fitlib.params(hits, p)` to 7e-13 (conversion of kappa, tanl, d to c, eta, d0 and the pT / phi / d0 / eta error conventions).

## 6b. Bootstrap seed

W/T/L of the gigafit + Lorentz + LUT row with bootstrap seeds 7 (the tables) and 11 (`WTL_SEED=11 evaluate_stubs.py`, files `results_*_s11.json`); cells near the 95 % boundary flip.

| gigafit + Lorentz + LUT | seed 7 (tables) | seed 11 |
|---|---|---|
| g17 beam vs official KF | 92/9/11 | 92/9/11 |
| g17 beam vs improved KF + LUT | 0/2/110 | 0/2/110 |
| g17 d0 vs official KF | 24/4/0 | 25/2/1 |
| g17 d0 vs improved KF + LUT | 0/0/28 | 0/0/28 |
| PU200 beam vs official KF | 90/8/14 | 90/10/12 |
| PU200 beam vs improved KF + LUT | 0/8/104 | 0/8/104 |
| PU200 d0 vs official KF | 24/4/0 | 24/4/0 |
| PU200 d0 vs improved KF + LUT | 0/1/27 | 0/2/26 |

d0 cells (gun17, vs official KF) that are L or change verdict between the seeds: d0|barrel|2-5 (ratio gigafit / official KF, seed 7: 1.069, seed 11: 1.069, verdict T / L); d0|endcap|2-5 (ratio gigafit / official KF, seed 7: 0.9389, seed 11: 0.9389, verdict T / W)

## 7. Neural networks (75 runs, evaluated 2026-12-02)

Runs: cfg 2 (NN2), 3 (NN3), 123 (all three) x targets z0, phi, pT, eta (beam mode, trained on trA+trB) and d0 (free mode, trained on wA+wB) x seeds 1-5; 16x16, lr 3e-3, 8000 steps, batch 2048; base = Lorentz-shifted stubs; train code `train_nets.py`, evaluation `evaluate_nets.py g17|pu 400` (CPU, `results_nets_g17.json`, `results_nets_pu.json`, `tables_nets_{g17,pu}.md`; the tables below by `make_nets_md.py`).
One net = the five parameter nets of one cfg and seed: 1 sigma and W/T/L counts per seed, averaged over the 5 seeds (min-max over seeds in brackets). 5-seed mean prediction = per-muon mean of the 5 seeds' errors (pT: mean of the relative errors, an approximation), then 1 sigma and W/T/L.
Same muons in every row: gun17 39,447 beam / 39,616 free, PU200 39,265 beam / 39,445 free (identical to the counts without the net rows; no net row removed a muon). Bootstrap as the other tables: B = 400, seed 7, kf-holistic `report.boot` / `verdict`, beam 112 cells, d0 28 cells.
Reference rows: official KF, improved KF + LUT, gigafit + Lorentz (what the nets start from), gigafit + Lorentz + LUT (0 DSP: a table), Frankenstein c 16x16 (improved KF + correction net, the Kalman-side counterpart; 1,711 to 1,834 DSP).

### 7.1 Completion and skipped steps

| check | result |
|---|---|
| runs with json and npz | 75 of 75 (cfg 2: 25, cfg 3: 25, cfg 123: 25) |
| `steps` in the json | 8000 in all 75 |
| skipped (non-finite loss or gradient) training steps | 0 in all 75 runs (every run, every cfg, every target) |
| holdout 1 sigma (`hold_s68`) | finite in all 75 (the train / hold / test / PU loss fields were not scanned run by run) |
| muons excluded from the loss and holdout check only (`ok` False: FastFit seed with R < 1 m, or fit at |d| > 3 cm, |z0| > 50 cm) | gun17 test: 19 beam / 21 free; PU200: 12 beam / 19 free (their net errors are finite and stay in the tables) |
| incomplete rows in `evaluate_nets.py` (a parameter without a run) | 0 |

### 7.2 1 sigma and DSP

| model | pt 2-5 GeV [% of pT] | pt >=135 GeV [% of pT] | z0 2-5 GeV [mm] | z0 >=135 GeV [mm] | phi 2-5 GeV [mrad] | phi >=135 GeV [mrad] | eta 2-5 GeV [1e-4] | eta >=135 GeV [1e-4] | d0 2-5 GeV [um] | d0 >=135 GeV [um] | DSP (fits x 265, + nets; lin.py 392) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gigafit + Lorentz | 1.496 | 3.252 | 2.665 | 1.247 | 1.423 | 0.08242 | 35.81 | 16.09 | 538.3 | 90.6 | 530 (2 fits; lin.py: 784) |
| gigafit + Lorentz + LUT | 1.153 | 3.066 | 2.665 | 1.247 | 1.317 | 0.08108 | 35.77 | 16.15 | 475.5 | 84.83 | 530 (2 fits; lin.py: 784) |
| official KF | 1.412 | 4.933 | 1.923 | 1.73 | 1.225 | 0.1246 | 31.05 | 21 | 471.1 | 133.8 | 79 / 111 |
| improved KF + LUT | 1.043 | 2.485 | 1.743 | 1.102 | 1.03 | 0.06637 | 29.57 | 14.57 | 405.6 | 67.68 | 185 to 308 |
| Frankenstein c 16x16 | 1.027 | 2.473 | 1.712 | 1.043 | 1.03 | 0.06613 | 29.55 | 13.92 | 386.9 | 65.41 | 1,711 to 1,834 |
| NN2 16x16, one net (mean over seeds) | 1.127 (1.113-1.145) | 3.125 (3.109-3.141) | 1.791 (1.76-1.816) | 1.211 (1.2-1.216) | 1.042 (1.032-1.049) | 0.08084 (0.08052-0.08129) | 29.85 (29.78-30.09) | 15.68 (15.64-15.76) | 409.9 (404.2-415.3) | 89.8 (89.39-90.05) | 3,575 (lin.py 4,525; 5 fits; nets 1,585; without C1 2,910) |
| NN3 16x16, one net (mean over seeds) | 1.118 (1.107-1.133) | 3.093 (3.07-3.118) | 1.898 (1.847-1.938) | 1.207 (1.205-1.211) | 1.067 (1.06-1.073) | 0.08124 (0.08083-0.08157) | 31.28 (31.13-31.48) | 15.79 (15.7-15.85) | 415.4 (410.2-418.1) | 90.67 (90.41-90.95) | 1,965 (lin.py 2,219; 2 fits; nets 1,435; without C1 1,965) |
| NN123 16x16, one net (mean over seeds) | 1.117 (1.069-1.141) | 3.103 (3.084-3.114) | 1.754 (1.74-1.765) | 1.199 (1.182-1.206) | 1.035 (1.027-1.043) | 0.08042 (0.08006-0.0808) | 29.82 (29.49-30.31) | 15.62 (15.55-15.69) | 406.3 (402.6-407.5) | 90 (89.32-90.97) | 8,271 (lin.py 9,221; 5 fits; nets 6,281; without C1 7,606) |
| NN2 16x16, 5-seed mean prediction | 1.129 | 3.104 | 1.785 | 1.206 | 1.042 | 0.08034 | 29.88 | 15.66 | 405.1 | 89.65 | 17,875 (lin.py 22,625; 25 fits; nets 7,925; without C1 14,550) |
| NN3 16x16, 5-seed mean prediction | 1.105 | 3.094 | 1.871 | 1.206 | 1.07 | 0.08138 | 31.03 | 15.82 | 412.9 | 90.36 | 7,705 (lin.py 7,959; 2 fits; nets 7,175; without C1 7,705) |
| NN123 16x16, 5-seed mean prediction | 1.118 | 3.105 | 1.742 | 1.203 | 1.033 | 0.08034 | 29.91 | 15.67 | 403.1 | 90.29 | 41,355 (lin.py 46,105; 25 fits; nets 31,405; without C1 38,030) |

- DSP counting (no synthesis; multiplies x 22/108). Nets: per parameter ceil(NN1 multiplies x mean hits x 22/108) + ceil(NN2 multiplies x 22/108) + ceil(NN3 multiplies x 22/108), summed over five parameters (`make_table.py nets_dsp`): NN2 1,585, NN3 1,435, NN123 6,281 DSP. Fit chains (`gf.py` `Pipe.forward`): NN3 leaves the fit untouched (cached plain fit), so one net needs 2 chains (beam mode for z0, phi, pT, eta; free mode for d0) = 2 x 265 (lin.py 2 x 392). NN2 rescales the hit variances and sets a prior before its own 2 Gauss-Newton steps, and NN1 moves the hits (NN123), so each of the five parameter pipelines runs its own chain: 5 x 265, plus the C1 normal + solve ahead of NN2, counted as one Gauss-Newton step (133 DSP each, 196 for lin.py; row 'without C1' = lower bound in the json). NN2 one net 5 x 265 + 5 x 133 + 1,585 = 3,575; NN3 2 x 265 + 1,435 = 1,965; NN123 5 x 265 + 5 x 133 + 6,281 = 8,271. 5-seed mean prediction: NN3 shares its 2 plain-fit chains across seeds (2 x 265 + 5 x 1,435 = 7,705); NN2 and NN123 need 25 chains + 25 C1 solves + 5 x nets (17,875; 41,355). The FastFit seed, Lorentz table and LUT are not counted (0). Official KF 79 / 111, improved KF 185 to 308, Frankenstein 1,711 to 1,834 as in section 4 (taken from there, not re-audited for filter chains).

pT [% of pT], all |eta|, per pT bin (gun17)

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit + Lorentz | 1.496 | 1.407 | 1.474 | 1.679 | 2.07 | 2.571 | 3.252 |
| gigafit + Lorentz + LUT | 1.153 | 1.028 | 1.12 | 1.396 | 1.845 | 2.404 | 3.066 |
| official KF | 1.412 | 1.4 | 1.527 | 1.986 | 2.785 | 3.669 | 4.933 |
| improved KF + LUT | 1.043 | 0.9913 | 1.057 | 1.272 | 1.564 | 1.949 | 2.485 |
| Frankenstein c 16x16 | 1.027 | 0.9718 | 1.045 | 1.248 | 1.563 | 1.929 | 2.473 |
| NN2 16x16, one net (mean over seeds) | 1.127 (1.113-1.145) | 1.011 (0.9936-1.03) | 1.094 (1.091-1.097) | 1.382 (1.375-1.386) | 1.837 (1.83-1.845) | 2.339 (2.319-2.365) | 3.125 (3.109-3.141) |
| NN3 16x16, one net (mean over seeds) | 1.118 (1.107-1.133) | 1.013 (0.9996-1.027) | 1.091 (1.086-1.097) | 1.391 (1.384-1.395) | 1.854 (1.85-1.859) | 2.36 (2.336-2.389) | 3.093 (3.07-3.118) |
| NN123 16x16, one net (mean over seeds) | 1.117 (1.069-1.141) | 0.993 (0.9852-1.001) | 1.086 (1.081-1.092) | 1.395 (1.378-1.408) | 1.852 (1.848-1.858) | 2.328 (2.303-2.354) | 3.103 (3.084-3.114) |
| NN2 16x16, 5-seed mean prediction | 1.129 | 1.006 | 1.088 | 1.378 | 1.825 | 2.331 | 3.104 |
| NN3 16x16, 5-seed mean prediction | 1.105 | 0.9942 | 1.085 | 1.392 | 1.855 | 2.352 | 3.094 |
| NN123 16x16, 5-seed mean prediction | 1.118 | 0.9874 | 1.082 | 1.393 | 1.86 | 2.325 | 3.105 |

z0 [mm], all |eta|, per pT bin (gun17)

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit + Lorentz | 2.665 | 1.728 | 1.348 | 1.289 | 1.219 | 1.256 | 1.247 |
| gigafit + Lorentz + LUT | 2.665 | 1.721 | 1.345 | 1.287 | 1.219 | 1.249 | 1.247 |
| official KF | 1.923 | 1.809 | 1.734 | 1.753 | 1.719 | 1.679 | 1.73 |
| improved KF + LUT | 1.743 | 1.469 | 1.24 | 1.16 | 1.092 | 1.093 | 1.102 |
| Frankenstein c 16x16 | 1.712 | 1.419 | 1.177 | 1.087 | 1.053 | 1.042 | 1.043 |
| NN2 16x16, one net (mean over seeds) | 1.791 (1.76-1.816) | 1.528 (1.522-1.534) | 1.312 (1.305-1.315) | 1.248 (1.242-1.253) | 1.195 (1.189-1.202) | 1.211 (1.201-1.22) | 1.211 (1.2-1.216) |
| NN3 16x16, one net (mean over seeds) | 1.898 (1.847-1.938) | 1.511 (1.5-1.52) | 1.274 (1.27-1.278) | 1.241 (1.234-1.248) | 1.174 (1.171-1.178) | 1.212 (1.207-1.216) | 1.207 (1.205-1.211) |
| NN123 16x16, one net (mean over seeds) | 1.754 (1.74-1.765) | 1.483 (1.465-1.499) | 1.27 (1.259-1.274) | 1.23 (1.216-1.246) | 1.167 (1.159-1.173) | 1.195 (1.188-1.207) | 1.199 (1.182-1.206) |
| NN2 16x16, 5-seed mean prediction | 1.785 | 1.522 | 1.304 | 1.248 | 1.194 | 1.209 | 1.206 |
| NN3 16x16, 5-seed mean prediction | 1.871 | 1.489 | 1.265 | 1.239 | 1.169 | 1.204 | 1.206 |
| NN123 16x16, 5-seed mean prediction | 1.742 | 1.48 | 1.262 | 1.226 | 1.165 | 1.193 | 1.203 |

### 7.3 W/T/L, gun17

| model | beam vs official KF | d0 vs official KF | beam vs improved KF + LUT | d0 vs improved KF + LUT | beam vs gigafit + Lorentz | d0 vs gigafit + Lorentz | beam vs gigafit + Lorentz + LUT | d0 vs gigafit + Lorentz + LUT | beam vs Frankenstein c 16x16 | d0 vs Frankenstein c 16x16 |
|---|---|---|---|---|---|---|---|---|---|---|
| NN2 16x16, one net (mean over seeds) | 105.0/7.0/0.0 (104-106 W, 0-0 L) | 27.0/1.0/0.0 (27-27 W, 0-0 L) | 0.0/34.6/77.4 (0-0 W, 76-80 L) | 0.0/7.4/20.6 (0-0 W, 20-21 L) | 73.2/38.8/0.0 (69-78 W, 0-0 L) | 14.0/14.0/0.0 (13-15 W, 0-0 L) | 58.4/52.0/1.6 (54-62 W, 1-2 L) | 11.8/12.8/3.4 (11-12 W, 3-4 L) | 0.0/23.4/88.6 (0-0 W, 85-92 L) | 0.0/3.6/24.4 (0-0 W, 24-25 L) |
| NN3 16x16, one net (mean over seeds) | 102.2/8.8/1.0 (101-103 W, 1-1 L) | 27.0/1.0/0.0 (27-27 W, 0-0 L) | 0.0/27.6/84.4 (0-0 W, 82-90 L) | 0.0/7.8/20.2 (0-0 W, 20-21 L) | 72.4/39.6/0.0 (70-74 W, 0-0 L) | 13.0/15.0/0.0 (13-13 W, 0-0 L) | 57.8/52.0/2.2 (55-62 W, 2-3 L) | 11.2/13.0/3.8 (11-12 W, 3-4 L) | 0.0/13.8/98.2 (0-0 W, 94-102 L) | 0.0/2.6/25.4 (0-0 W, 25-26 L) |
| NN123 16x16, one net (mean over seeds) | 106.4/5.6/0.0 (105-107 W, 0-0 L) | 27.2/0.8/0.0 (27-28 W, 0-0 L) | 0.2/40.8/71.0 (0-1 W, 70-72 L) | 0.0/7.8/20.2 (0-0 W, 20-21 L) | 82.8/29.2/0.0 (81-85 W, 0-0 L) | 13.8/14.2/0.0 (13-14 W, 0-0 L) | 69.8/40.8/1.4 (68-71 W, 1-2 L) | 11.8/12.6/3.6 (11-12 W, 3-5 L) | 0.0/29.0/83.0 (0-0 W, 81-86 L) | 0.0/2.8/25.2 (0-0 W, 25-26 L) |
| NN2 16x16, 5-seed mean prediction | 106/6/0 | 27/1/0 | 0/36/76 | 0/8/20 | 77/35/0 | 15/13/0 | 65/46/1 | 12/13/3 | 0/25/87 | 0/4/24 |
| NN3 16x16, 5-seed mean prediction | 102/9/1 | 27/1/0 | 0/35/77 | 0/8/20 | 78/34/0 | 13/15/0 | 64/46/2 | 12/12/4 | 0/17/95 | 0/3/25 |
| NN123 16x16, 5-seed mean prediction | 108/4/0 | 28/0/0 | 0/41/71 | 0/8/20 | 87/25/0 | 15/13/0 | 75/35/2 | 14/10/4 | 0/32/80 | 0/3/25 |

Base rows against the gigafit + Lorentz + LUT (same cells):

| model | beam vs gigafit + Lorentz + LUT | d0 vs gigafit + Lorentz + LUT |
|---|---|---|
| gigafit + Lorentz | 0/87/25 | 2/14/12 |
| official KF | 11/9/92 | 0/4/24 |
| improved KF + LUT | 110/2/0 | 28/0/0 |
| Frankenstein c 16x16 | 110/2/0 | 28/0/0 |

Per parameter, one net, mean over 5 seeds (28 cells each):

vs improved KF + LUT

| model | z0 | phi | pT | eta | d0 |
|---|---|---|---|---|---|
| NN2 16x16, one net (mean over seeds) | 0.0/8.4/19.6 | 0.0/7.0/21.0 | 0.0/7.8/20.2 | 0.0/11.4/16.6 | 0.0/7.4/20.6 |
| NN3 16x16, one net (mean over seeds) | 0.0/7.0/21.0 | 0.0/6.4/21.6 | 0.0/6.4/21.6 | 0.0/7.8/20.2 | 0.0/7.8/20.2 |
| NN123 16x16, one net (mean over seeds) | 0.0/12.8/15.2 | 0.0/7.0/21.0 | 0.0/9.0/19.0 | 0.2/12.0/15.8 | 0.0/7.8/20.2 |
| NN2 16x16, 5-seed mean prediction | 0/8/20 | 0/7/21 | 0/9/19 | 0/12/16 | 0/8/20 |
| NN3 16x16, 5-seed mean prediction | 0/11/17 | 0/7/21 | 0/8/20 | 0/9/19 | 0/8/20 |
| NN123 16x16, 5-seed mean prediction | 0/13/15 | 0/7/21 | 0/9/19 | 0/12/16 | 0/8/20 |

vs gigafit + Lorentz + LUT

| model | z0 | phi | pT | eta | d0 |
|---|---|---|---|---|---|
| NN2 16x16, one net (mean over seeds) | 20.4/7.6/0.0 | 12.0/16.0/0.0 | 6.2/20.2/1.6 | 19.8/8.2/0.0 | 11.8/12.8/3.4 |
| NN3 16x16, one net (mean over seeds) | 24.2/3.8/0.0 | 12.2/15.0/0.8 | 4.8/21.8/1.4 | 16.6/11.4/0.0 | 11.2/13.0/3.8 |
| NN123 16x16, one net (mean over seeds) | 26.0/2.0/0.0 | 12.4/15.6/0.0 | 7.6/19.0/1.4 | 23.8/4.2/0.0 | 11.8/12.6/3.6 |
| NN2 16x16, 5-seed mean prediction | 23/5/0 | 12/16/0 | 10/17/1 | 20/8/0 | 12/13/3 |
| NN3 16x16, 5-seed mean prediction | 26/2/0 | 12/15/1 | 8/19/1 | 18/10/0 | 12/12/4 |
| NN123 16x16, 5-seed mean prediction | 28/0/0 | 12/15/1 | 9/18/1 | 26/2/0 | 14/10/4 |

### 7.4 PU200 muons (nothing refitted: nets trained on no-pileup stubs)

| model | pt 2-5 GeV [% of pT] | pt >=135 GeV [% of pT] | z0 2-5 GeV [mm] | z0 >=135 GeV [mm] | phi 2-5 GeV [mrad] | phi >=135 GeV [mrad] | eta 2-5 GeV [1e-4] | eta >=135 GeV [1e-4] | d0 2-5 GeV [um] | d0 >=135 GeV [um] | DSP (fits x 265, + nets; lin.py 392) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gigafit + Lorentz | 1.365 | 3.33 | 2.751 | 1.345 | 1.344 | 0.08474 | 37.42 | 16.86 | 526.9 | 89.88 | 530 (2 fits; lin.py: 784) |
| gigafit + Lorentz + LUT | 1.08 | 3.182 | 2.732 | 1.345 | 1.247 | 0.08227 | 37.35 | 16.91 | 469.4 | 87.5 | 530 (2 fits; lin.py: 784) |
| official KF | 1.316 | 5.095 | 1.935 | 1.79 | 1.183 | 0.1287 | 32.78 | 22.22 | 469.5 | 135.8 | 79 / 111 |
| improved KF + LUT | 1.014 | 2.608 | 1.818 | 1.186 | 1.036 | 0.07031 | 31.07 | 15.45 | 424.4 | 71.55 | 185 to 308 |
| Frankenstein c 16x16 | 0.9892 | 2.621 | 1.703 | 1.133 | 1.028 | 0.07028 | 29.94 | 15.08 | 423.8 | 68.72 | 1,711 to 1,834 |
| NN2 16x16, one net (mean over seeds) | 1.089 (1.064-1.12) | 3.216 (3.206-3.222) | 1.821 (1.749-1.898) | 1.294 (1.287-1.301) | 1.055 (1.033-1.073) | 0.08367 (0.08298-0.0844) | 31.3 (30.97-31.69) | 16.47 (16.4-16.57) | 428.7 (422.6-433.2) | 89.3 (88.62-89.59) | 3,575 (lin.py 4,525; 5 fits; nets 1,585; without C1 2,910) |
| NN3 16x16, one net (mean over seeds) | 1.061 (1.048-1.084) | 3.211 (3.197-3.235) | 1.931 (1.881-2.027) | 1.273 (1.264-1.286) | 1.073 (1.06-1.087) | 0.08329 (0.08303-0.08343) | 32.41 (31.42-32.88) | 16.74 (16.69-16.83) | 430.5 (421-443.1) | 90.42 (90.14-91.07) | 1,965 (lin.py 2,219; 2 fits; nets 1,435; without C1 1,965) |
| NN123 16x16, one net (mean over seeds) | 1.032 (1.019-1.055) | 3.213 (3.146-3.267) | 1.758 (1.725-1.807) | 1.272 (1.265-1.285) | 1.035 (1.023-1.052) | 0.08283 (0.08243-0.08339) | 30.73 (30.17-31.28) | 16.47 (16.25-16.58) | 431.5 (426-439.1) | 89.4 (88.52-90.7) | 8,271 (lin.py 9,221; 5 fits; nets 6,281; without C1 7,606) |
| NN2 16x16, 5-seed mean prediction | 1.089 | 3.218 | 1.796 | 1.293 | 1.04 | 0.08366 | 31.06 | 16.36 | 432.3 | 88.47 | 17,875 (lin.py 22,625; 25 fits; nets 7,925; without C1 14,550) |
| NN3 16x16, 5-seed mean prediction | 1.08 | 3.223 | 1.918 | 1.274 | 1.079 | 0.08308 | 32.12 | 16.75 | 428.6 | 90.39 | 7,705 (lin.py 7,959; 2 fits; nets 7,175; without C1 7,705) |
| NN123 16x16, 5-seed mean prediction | 1.024 | 3.231 | 1.754 | 1.281 | 1.046 | 0.08291 | 30.61 | 16.41 | 429 | 88.82 | 41,355 (lin.py 46,105; 25 fits; nets 31,405; without C1 38,030) |

| model | beam vs official KF | d0 vs official KF | beam vs improved KF + LUT | d0 vs improved KF + LUT | beam vs gigafit + Lorentz | d0 vs gigafit + Lorentz | beam vs gigafit + Lorentz + LUT | d0 vs gigafit + Lorentz + LUT | beam vs Frankenstein c 16x16 | d0 vs Frankenstein c 16x16 |
|---|---|---|---|---|---|---|---|---|---|---|
| NN2 16x16, one net (mean over seeds) | 104.0/8.0/0.0 (102-105 W, 0-0 L) | 26.2/1.8/0.0 (25-28 W, 0-0 L) | 0.4/41.4/70.2 (0-2 W, 66-73 L) | 0.0/6.6/21.4 (0-0 W, 21-22 L) | 73.4/38.4/0.2 (70-78 W, 0-1 L) | 16.0/12.0/0.0 (15-17 W, 0-0 L) | 59.6/49.8/2.6 (56-63 W, 2-3 L) | 7.8/17.2/3.0 (6-10 W, 3-3 L) | 0.2/30.4/81.4 (0-1 W, 77-85 L) | 0.0/5.6/22.4 (0-0 W, 21-23 L) |
| NN3 16x16, one net (mean over seeds) | 100.0/11.2/0.8 (98-101 W, 0-1 L) | 25.4/2.6/0.0 (25-26 W, 0-0 L) | 0.4/38.0/73.6 (0-1 W, 68-77 L) | 0.0/6.2/21.8 (0-0 W, 21-22 L) | 68.0/44.0/0.0 (67-70 W, 0-0 L) | 12.8/15.0/0.2 (12-14 W, 0-1 L) | 54.0/56.6/1.4 (49-58 W, 1-3 L) | 7.6/16.2/4.2 (6-10 W, 3-5 L) | 0.0/22.2/89.8 (0-0 W, 89-92 L) | 0.0/4.8/23.2 (0-0 W, 23-24 L) |
| NN123 16x16, one net (mean over seeds) | 105.8/6.2/0.0 (104-107 W, 0-0 L) | 25.8/2.2/0.0 (25-26 W, 0-0 L) | 1.0/46.6/64.4 (0-2 W, 62-67 L) | 0.0/6.4/21.6 (0-0 W, 21-22 L) | 78.8/33.2/0.0 (77-80 W, 0-0 L) | 16.0/11.6/0.4 (16-16 W, 0-1 L) | 65.6/43.0/3.4 (61-69 W, 2-4 L) | 10.2/14.8/3.0 (8-13 W, 3-3 L) | 0.8/33.8/77.4 (0-1 W, 77-78 L) | 0.0/5.2/22.8 (0-0 W, 21-25 L) |
| NN2 16x16, 5-seed mean prediction | 106/6/0 | 27/1/0 | 0/45/67 | 0/7/21 | 79/33/0 | 18/10/0 | 64/45/3 | 9/16/3 | 0/33/79 | 0/7/21 |
| NN3 16x16, 5-seed mean prediction | 100/12/0 | 25/3/0 | 0/40/72 | 0/6/22 | 71/41/0 | 14/14/0 | 57/54/1 | 7/17/4 | 0/25/87 | 0/6/22 |
| NN123 16x16, 5-seed mean prediction | 107/5/0 | 26/2/0 | 2/48/62 | 0/7/21 | 81/31/0 | 16/11/1 | 68/41/3 | 14/11/3 | 1/38/73 | 0/5/23 |

Base rows against the gigafit + Lorentz + LUT:

| model | beam vs gigafit + Lorentz + LUT | d0 vs gigafit + Lorentz + LUT |
|---|---|---|
| gigafit + Lorentz | 0/91/21 | 2/12/14 |
| official KF | 14/8/90 | 0/4/24 |
| improved KF + LUT | 104/8/0 | 27/1/0 |
| Frankenstein c 16x16 | 106/6/0 | 27/1/0 |

### 7.5 Reading (gun17 unless stated)

- Nets vs the official KF: beam 105/7/0 (NN2), 102/9/1 (NN3), 106/5/0 (NN123), d0 27/1/0 for NN2 and NN3 and 27/1/0 for NN123 (one net, mean over seeds). Nets beat the official KF in all or nearly all cells; the 1 sigma at pT >= 135 GeV is 3.10 % vs 4.93 % (NN123, official KF), z0 1.20 mm vs 1.73 mm.
- Nets vs improved KF + LUT: 0/35/77 (NN2), 0/28/84 (NN3), 0.2/41/71 (NN123) in beam, 0/7/21 in d0: the nets do not beat it in any seed-averaged cell count; the improved KF + LUT is better in 71 to 84 of 112 beam cells and 20 to 21 of 28 d0 cells. z0 at pT >= 135 GeV: nets 1.20 to 1.21 mm, improved KF + LUT 1.102 mm, Frankenstein c 1.043 mm.
- Nets vs Frankenstein c 16x16 (improved KF + correction net, the Kalman-side counterpart): 0/23/89 (NN2), 0/14/98 (NN3), 0/29/83 (NN123) beam, 0/3 to 4/24 to 26 d0. The Frankenstein net is better than every gigafit net row, at 1,711 to 1,834 DSP against 1,965 (NN3), 3,575 (NN2) and 8,271 (NN123) for the one-net gigafit rows (fits counted per chain): the Kalman side is both better and cheaper.
- Nets vs the gigafit + Lorentz they start from: beam 73/39/0, 72/40/0, 83/29/0, d0 14/14/0, 13/15/0, 14/14/0: never worse, better mainly in z0 (20 to 26 of 28 cells) and eta (17 to 23 of 28), phi and pT 15 to 17 of 28.
- Nets vs the gigafit + Lorentz + LUT (no net; 530 DSP for its two fits): beam 58/52/2 (NN2), 58/52/2 (NN3), 70/41/1 (NN123); d0 11.8/12.8/3.4, 11.2/13/3.8, 11.8/12.6/3.6. By parameter (NN123): z0 26/2/0, eta 24/4/0, phi 12/16/0, pT 8/19/1 and d0 12/13/4 (W/T/L of 28 cells); phi is W in 12.0 (NN2), 12.2 (NN3), 12.4 (NN123) cells and L in 0 to 0.8, and cell phi|all|2-5 GeV is W in every seed. pT >= 135 GeV is a tie: 3.066 % (LUT) vs 3.09 to 3.13 % (nets; one-net NN2 3.125 %); the cell pT|all|>=135 GeV is T in all 5 seeds for NN3 (ratio net / LUT 1.001 to 1.017) and NN123 (1.006 to 1.016), and T / L / T / L / L for NN2 (1.014 to 1.024). d0 >= 135 GeV is better with the LUT: 84.8 um vs 89.8 to 90.7 um, L in every seed for all three configurations (ratio 1.05 to 1.07); d0 L cells (any seed): d0|all|100-135, d0|all|>=135, d0|endcap|100-135, d0|endcap|>=135 (NN3 and NN123 also d0|transition|>=135). The nets win clearly in z0 and eta (which the LUT, applied to c and eta, does not change: z0 2-5 GeV 2.665 mm LUT vs 1.75 to 1.90 mm nets) and in low-pT phi; they tie in pT and lose in d0 at the highest pT. Per-seed cells and the cells of the 5-seed mean prediction are in the json (`wtl[...]['cells_per_seed']`, `['cells']`).
- Seeds: seed-to-seed spread of the 1 sigma is small (e.g. NN2 pT >= 135 GeV 3.109 to 3.141 %); the exception is the 2-5 GeV bin, e.g. NN123 pT 1.069 to 1.141 %. The 5-seed mean prediction is within a few percent of one net (NN123 z0 2-5 GeV 1.742 vs 1.754 mm; pT >= 135 GeV 3.105 vs 3.103 %) at 5 x the nets' DSP (and 25 fit chains for NN2 and NN123): not worth the multiplier.
- NN123 vs NN2 / NN3: NN123 is best in z0 (1.754 mm at 2-5 GeV vs 1.791 / 1.898) and in the W/T/L vs gigafit + Lorentz (83 vs 73 / 72), but costs 8,271 DSP against 3,575 / 1,965 for one-net NN2 / NN3 (fits per chain).
- PU200 (nothing refitted): same ordering. vs official KF beam 104/8/0 (NN2), 100/11/1 (NN3), 106/6/0 (NN123); vs improved KF + LUT 0.4/41/70, 0.4/38/74, 1.0/47/64; vs gigafit + Lorentz + LUT 60/50/3, 54/57/1, 66/43/3 (d0 8/17/3, 8/16/4, 10/15/3). In pT the nets generalise to pileup as well as the gigafit + LUT does (PU200 pT >= 135 GeV: NN 3.21 to 3.22 %, gigafit + Lorentz + LUT 3.18 %). In d0 they lose ground: d0 2-5 GeV goes from 409.9 to 428.7 um (NN2, +4.6 %), 415.4 to 430.5 um (NN3), 406.3 to 431.5 um (NN123), while the gigafit + Lorentz + LUT goes from 475.5 to 469.4 um; the d0 W/T/L vs the LUT drops from 11.8/12.8/3.4 (gun17) to 7.8/17.2/3.0 (PU200) for NN2, from 11.2 to 7.6 W for NN3 and from 11.8 to 10.2 W for NN123. The nets stay below the LUT in absolute d0 at 2-5 GeV (428 to 432 um vs 469 um).
- Caveat: the 5-seed pT row averages relative errors per muon; one-net counts are averages of per-seed counts, so they are not integers. W/T/L for cells at the 95 % boundary depend on the bootstrap seed (section 6b); the net rows were run with seed 7 only.

## 7b. Neural net jobs and smoke test (before the runs)

- `jobs.txt`: 75 runs = cfg 2 (NN2), 3 (NN3), 123 (all three) x targets z0, phi, pt, eta (beam mode, trA+trB) and d0 (free mode, wA+wB) x seeds 1 to 5; 16x16, lr 3e-3, 8000 steps, batch 2048 (`gf.py` defaults), base = Lorentz-shifted hits, loss, optimiser, schedule, checkpoint rule as `gf.py`. Format `cfg target hidden seed lr name`, claims in `claims/`, outputs in `runs/NAME.{json,npz,pt,sc.pt}`. `launch.sh` (8 workers on the L40, 4 on the L4) was not run.
- Each run also writes its errors on the gun17 test set (`test_e`), the holdout and the PU200 muons (`pu_e`, nothing refitted).
- Smoke test (GPU 0 of lnx4555, `CUDA_VISIBLE_DEVICES=0`, cfg 123, target z0, seed 1, 300 steps, ~1 min of GPU time in all): trains without NaN (0 skipped steps, train loss 0.595 / 0.579 / 0.543 at steps 100 / 200 / 300, hold loss 0.578 / 0.558 / 0.556, hold 1 sigma of z0 1.334 / 1.310 / 1.307 mm). steady state about 30 s per 1000 steps (steps 100 to 300: 38 s, 41 s, 44 s, so 3 s per 100 steps including a holdout evaluation every 100 steps; 8000 steps = about 4 min); the 145 s per 1000 steps in `smoke_123_z0.json` is the 300-step loop time (44 s) including the start-up, scaled up, and 24 evaluation processes shared the machine; torch peak GPU memory 1.55 GB allocated / 1.78 GB reserved (nvidia-smi: 2.2 GB for the process). 354,973 training tracks, 39,498 holdout tracks.
- CPU runs of the other code paths (30,000 training tracks, 20 steps each; cfg 3 d0 free mode, cfg 2 pt, cfg 123 d0): all run to the end with 0 skipped steps and finite losses (cfg 2 pt starts at a loss of 9.9 because the plain fit's predicted pT sigma is much smaller than its pT error, an rms pull of about 4: no scattering term; the sigma head learns this).
- After 300 steps the net already moves the gun17 z0 1 sigma over all pT from 1.369 mm (plain gigafit + Lorentz) to 1.311 mm; this is a smoke test, not a result (no learning-rate schedule length, one seed).
- (before the runs) `evaluate_nets.py g17|pu [B]` was tested on the smoke run (partial: only the z0 net, the other parameters keep the gigafit + Lorentz value and are flagged incomplete); the real call is `bash run.sh evaluate_nets.py g17 400; bash run.sh evaluate_nets.py pu 400`. It reports one net = mean over the 5 seeds of the per-seed 1 sigma and W/T/L (min and max in the json), the 5-seed mean prediction (mean of the seeds' errors per muon), W/T/L vs official KF, improved KF + LUT and the gigafit + Lorentz, and DSP = nets by the `make_table.py nets_dsp` rule + fit chains (265, or 392 with lin.py, per chain; first version of this evaluation counted one chain for all rows, corrected 2026-12-02 after verification: see section 7.2).

## 8. Checks and their outcome

| check | outcome |
|---|---|
| dump counts equal kf-nn's fitted muons (gun17 39,486 / 39,616; trA+trB 394,678; wA+wB 185,750; PU200 39,265 / 39,445) | all equal |
| every muon of the base set found once in my dump, in kf-holistic and in the limit files (key = event, pT, eta, phi) | 0 missing, 0 duplicate keys (PU200 needs the event number: first attempt without it matched wrong muons, found by 25,270 duplicate keys, fixed and rerun) |
| gigafit non-finite fits | 0 of every set |
| official KF, improved KF + LUT, FastFit + net 1 sigma equal kf-nn report 4.1 (pT 2-5 / >=135 GeV: official 1.412 / 4.933 %, improved KF + LUT 1.043 / 2.485 %, FastFit + net 1.655 / 7.812 %) | equal to the 3 digits of the report; kf-holistic final + test-fitted LUT 1.04 / 2.50 % as kf-limit; limit L4m pT >= 135 GeV 2.486 % (kf-limit 2.49 %) |
| W/T/L of the existing rows against kf-nn report 4.2 / 5.2 | improved KF + LUT vs official 107/5/0 (kf-nn 108/4/0), FastFit + net vs official 9/37/66 (11/33/68), Frankenstein c vs improved KF + LUT 44/68/0 (40/72/0), PU200 105/7/0, 10/40/62, 37/75/0 identical; gun17 differences from the 39 muons dropped for the firmware common set and the bootstrap draws |
| parity of the fit (section 6) | converged fit: 5e-6 sigma in the estimates, 1.2e-3 relative in predicted sigmas (kf-holistic wfit); 7e-5 sigma (lin.py), on 2,000 random tracks of the whole gun17 sample. 2 steps vs converged: NOT equal for about 0.15 % of the muons (section 6), effect on the 1 sigma at most 1.5 % |
| no LUT or net fitted on test muons | true for the gigafit rows, official KF + LUT, improved KF + LUT and the nets (LUT = training parts of trA+trB / wA+wB; PU200 uses the same frozen LUT). NOT true for the row 'kf-holistic final + test-fitted LUT': its LUT is event-parity cross-fitted on the gun17 muons themselves (even muons train the table for odd ones, kf-holistic `with_lut`); no per-muon output of that filter exists for the training sample, so it could not be refit there. Read that row as slightly optimistic; it is not in the PU200 tables |
| smoke test of the net training (section 7b) | no NaN, 0 skipped steps |
| 75 net runs (section 7.1) | all finished, steps 8000, 0 skipped steps, 0 incomplete rows in the evaluation, same muon counts as without nets |

## 9. Not done, and caveats

- Net runs: 75 of 75 finished and evaluated (section 7); the net rows are in section 7 only (not in the tables of sections 3 to 5). Only 16x16, lr 3e-3 and 5 seeds were run: no size, learning-rate or step-count scan. The net W/T/L use bootstrap seed 7 only. No synthesis: DSP are multiply counts; the C1 solve is counted as one Gauss-Newton step (an estimate; the json keeps the lower bound without it). The Frankenstein and Kalman DSP are taken from section 4 without re-checking how many filter chains they need.
- No bend pseudo-hit and no scattering kinks in the gigafit, by the brief; the gap to the improved KF at 2-10 GeV is consistent with missing scattering but no ablation that adds a kink term was run.
- The gigafit uses 2 Gauss-Newton steps from the FastFit seed; a 3-step variant (397 DSP) was counted but not evaluated.
- Firmware KF DSP: no number exists. The bias LUT, module table and Lorentz shifts are costed as 0 DSP (tables), as in kf-improve.
- The row 'kf-holistic final + test-fitted LUT' uses a LUT cross-fitted on the gun17 test muons (section 8); all other LUTs and nets are trained on the training samples only.
- The 2-step fit diverges for about 0.15 % of the muons at high pT (section 6); the rows are not corrected for it.
- Hit errors are the geometric stub errors (the 5 um floor on the normal is a convention of the reco-hit fit); the measured stub errors of kf-limit are not used.
- W/T/L use B = 400 resamples (kf-nn), not the 2,000 of the reco-hit gigafitter study; cells at the 95 % boundary can flip between runs.
- No synthesis, latency or fixed-point study of the gigafit on stubs.
