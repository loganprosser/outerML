# The gigafitter on CMS's official L1 stubs, against the L1 Kalman filters (Study A, 2026-12-02)

Folder: `hls4ml/manual-gigafitter/stubs` (cluster mirror `$O/hls4ml/manual-gigafitter/stubs`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4.
W/T/L = better / tie / worse in a paired bootstrap 95 % interval (B = 400 resamples, kf-holistic `report.boot` / `verdict` unchanged), cells = parameter x 7 pT bins x 4 |eta| regions (all, barrel, transition, endcap): beam 112 cells, d0 28 cells.

## 1. Result in short (gun17, no pileup)

- Gigafit on stubs (lower-sensor hit, geometric stub errors, no bend, no scattering kinks) + Lorentz + LUT vs official KF: beam 92/9/11, d0 24/4/0.
- Same row vs improved KF + LUT: beam 0/2/110, d0 0/0/28. The improved KF (scattering process noise, bend, pre-first-stub kink) is better in 110 of 112 beam cells and in all 28 d0 cells.
- Where the gigafit loses to the official KF (beam, + Lorentz + LUT): z0|all|2-5 (1.3855), phi|all|2-5 (1.0751), eta|all|2-5 (1.1518), z0|barrel|2-5 (1.1393), phi|barrel|2-5 (1.174), phi|barrel|5-10 (1.1196), z0|transition|2-5 (1.4063), phi|transition|2-5 (1.1017), eta|transition|2-5 (1.2234), z0|endcap|2-5 (1.4955), eta|endcap|2-5 (1.2353) (cell = parameter|region|pT bin [GeV], ratio of 1 sigma gigafit / official KF in brackets). All at 2-10 GeV, in z0, phi and eta (consistent with scattering, which the gigafit has no term for; not tested by an ablation). pT: no cell worse. d0: no cell worse.
- Lorentz shift (0 DSP) is worth much at high pT: pT >= 135 GeV 4.405 % raw, 3.252 % with the shift, 3.066 % with the LUT (improved KF + LUT 2.485 %, official KF 4.933 %).
- Cost: 265 DSP for the 2-step gigafit on stubs counted as `kf-improve/cost.py` counts (FastFit seed not counted; lin.py's own model: 392 DSP); improved KF 185 to 308 DSP, official KF 79 / 111 DSP.
- PU200 muons, nothing refitted: gigafit + Lorentz + LUT vs official KF beam 90/8/14, d0 24/4/0; vs improved KF + LUT beam 0/8/104, d0 0/1/27.
- Neural nets: jobs only (75 runs, `jobs.txt`), smoke test passed (section 7). Net rows are added by `evaluate_nets.py` once `runs/` is filled.

## 2. What was done

| file | does |
|---|---|
| `dump_stubs.py`, `dump_all.sh` | official final stub list of every muon as gigafitter arrays (raw hit `hr`, Lorentz-shifted hit `hl`, error-ellipse axes `U`, variances `lam`, `radl`, mask, truth) -> `data/{g17_0,g17_1,pu_0,pu_1,tr_0,w_1}.npz` (cluster) |
| `gfs.py` | imports `../gf.py` and replaces `errors` (kf-holistic conventions, global frame), `normal` (beam line row) and `NS`; `load`, `run_fit`, `plain_n` |
| `run_gigafit.py` | gigafit on all dumps -> `data/rows_*.npz` (cluster); `--ns` writes `ns.json` |
| `parity.py` | parity of the torch fit with kf-holistic `fitlib.wfit` and lin.py on the same stubs -> `parity.json` |
| `cost_gf.py` | multiply / DSP count as `kf-improve/cost.py` -> `cost_gf.json` |
| `evaluate_stubs.py` | 1 sigma tables, W/T/L, limit, other filters' per-muon outputs -> `results_{g17,pu}.json`, `tables_{g17,pu}.md` (all four eta regions, all bins) |
| `mkjobs.py`, `jobs.txt`, `queue_claim.sh`, `launch.sh`, `train_nets.py` | 75-run net grid (not started), own `claims/` and `runs/` |
| `evaluate_nets.py` | adds the nets to the tables and W/T/L, with DSP |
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
| kf-holistic final + LUT | 1.04 | 2.501 | 1.747 | 1.107 | 1.033 | 0.06649 | 29.25 | 14.69 | 404.6 | 66.94 |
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
| kf-holistic final + LUT | 1.747 | 1.479 | 1.251 | 1.165 | 1.096 | 1.09 | 1.107 |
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
| kf-holistic final + LUT | 1.033 | 0.498 | 0.2225 | 0.1163 | 0.08383 | 0.07415 | 0.06649 |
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
| kf-holistic final + LUT | 1.04 | 0.9928 | 1.064 | 1.263 | 1.582 | 1.961 | 2.501 |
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
| kf-holistic final + LUT | 29.25 | 21.7 | 16.82 | 15.01 | 14.87 | 14.71 | 14.69 |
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
| kf-holistic final + LUT | 404.6 | 210.9 | 111.5 | 81.37 | 74.96 | 72.84 | 66.94 |
| FastFit + net (old method) 16x16 | 556.3 | 301.7 | 202.2 | 185.6 | 180.8 | 175.8 | 188.6 |
| Frankenstein c 16x16 | 386.9 | 205.4 | 111.2 | 81.21 | 71.69 | 70.54 | 65.41 |
| Cramer-Rao limit (L4m) | 344.2 | 177 | 98.08 | 73.86 | 67.74 | 66.76 | 66.77 |

## 4. W/T/L, gun17

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT | DSP |
|---|---|---|---|---|---|
| gigafit, raw stubs | 72/22/18 | 0/1/111 | 15/6/7 | 0/0/28 | 265 (lin.py: 392) |
| gigafit + Lorentz | 86/10/16 | 0/2/110 | 21/2/5 | 0/0/28 | 265 (lin.py: 392) |
| gigafit + Lorentz + LUT | 92/9/11 | 0/2/110 | 24/4/0 | 0/0/28 | 265 (lin.py: 392) |
| official KF | - | 0/5/107 | - | 0/1/27 | 79 (4 par) / 111 (5 par) |
| official KF + LUT | 22/90/0 | 0/7/105 | 8/14/6 | 0/1/27 | 79 / 111 |
| firmware KF | 1/8/103 | 0/0/112 | - | - | not available |
| improved KF | 102/8/2 | 0/85/27 | 23/4/1 | 2/13/13 | 185 to 308 |
| improved KF + LUT | 107/5/0 | - | 27/1/0 | - | 185 to 308 |
| kf-holistic final + LUT | 107/5/0 | 0/109/3 | 27/1/0 | 1/24/3 | 683 |
| FastFit + net (old method) 16x16 | 9/37/66 | 0/1/111 | 1/6/21 | 0/0/28 | 846 |
| Frankenstein c 16x16 | 109/3/0 | 44/68/0 | 27/1/0 | 9/18/1 | 1,711 to 1,834 |

- DSP: gigafit rows = 2 Gauss-Newton steps x (hits x 88 + 80) + 2 x hits x 11 multiplies at 5.74 hits = 1299 multiplies, ceil(x 22/108) = 265 DSP (3 steps: 397); beam line row adds 1 multiply per step; FastFit seed, Lorentz table and LUT not counted (0). lin.py 'odr 2 steps' on reco hits: 392 DSP (a different, rougher model: 150 multiplies per measurement per step + 60 per solve). Other rows: kf-nn report section 6 and `kf-improve/cost.md`; firmware KF: no number exists.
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
| kf-holistic final + LUT | 0/26/2 | 0/28/0 | 0/28/0 | 0/27/1 | 1/24/3 |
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
| kf-holistic final + LUT | 26/2/0 | 28/0/0 | 27/1/0 | 26/2/0 | 27/1/0 |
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
| gigafit, raw stubs | 70/24/18 | 0/2/110 | 14/11/3 | 0/0/28 | 265 (lin.py: 392) |
| gigafit + Lorentz | 87/9/16 | 0/4/108 | 22/2/4 | 0/0/28 | 265 (lin.py: 392) |
| gigafit + Lorentz + LUT | 90/8/14 | 0/8/104 | 24/4/0 | 0/1/27 | 265 (lin.py: 392) |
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

## 6. Parity of the torch gigafit on stubs (first 2,000 tracks of g17_0 and g17_1, raw stub hits)

| mode, quantity | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| beam A: max abs estimate difference, converged torch vs kf-holistic wfit | 2.6e-05 | 1.3e-05 | 8.8e-07 | 2.2e-06 | 9.1e-05 |
| beam A: max difference of the predicted sigma (same units) | 4e-05 | 0.00086 | 1.5e-05 | 0.00014 | 0.004 |
| beam A: max relative difference of the predicted sigma | 4.0e-06 | 1.6e-04 | 5.9e-05 | 6.9e-05 | 1.5e-04 |
| beam A: max abs estimate difference in reference sigma | 2.7e-06 | 8.1e-06 | 6.9e-06 | 7.5e-06 | 7.8e-06 |
| beam C: 2 steps vs converged, max relative difference of the predicted sigma | 7.6e-07 | 1.5e-04 | 3.5e-04 | 2.2e-04 | 7.0e-05 |
| beam C: 2 steps vs converged, p99 / max abs estimate difference in sigma | 0.012 / 0.167 | 0.010 / 0.124 | 0.001 / 0.012 | 0.013 / 0.049 | 0.014 / 0.061 |
| free A: max abs estimate difference, converged torch vs kf-holistic wfit | 0.0018 | 7.8e-05 | 1.2e-05 | 1.5e-05 | 0.00054 |
| free A: max difference of the predicted sigma (same units) | 0.052 | 0.0011 | 0.00024 | 0.00078 | 0.0054 |
| free A: max relative difference of the predicted sigma | 1.5e-04 | 2.9e-04 | 1.3e-04 | 1.2e-04 | 2.7e-04 |
| free A: max abs estimate difference in reference sigma | 1.2e-05 | 2.2e-05 | 1.8e-05 | 2.0e-05 | 2.2e-05 |
| free C: 2 steps vs converged, max relative difference of the predicted sigma | 2.2e-04 | 1.4e-04 | 2.6e-04 | 1.6e-03 | 1.3e-04 |
| free C: 2 steps vs converged, p99 / max abs estimate difference in sigma | 0.019 / 0.062 | 0.018 / 0.055 | 0.015 / 0.051 | 0.007 / 0.030 | 0.007 / 0.037 |
| free B: 2 steps vs lin.py numpy 'odr 2 steps', max abs perigee difference in sigma (order kappa, phi0, d, z0, tanl) | 2.0e-05 | 2.3e-05 | 2.4e-05 | 2.7e-05 | 2.6e-05 |

- A: independent reference = kf-holistic `fitlib.wfit` (scipy Levenberg-Marquardt to convergence on the whitened 3D residuals, one arc length per hit, beam line in beam mode), no kinks, no bend. The torch fit run for 12 Gauss-Newton steps agrees to 1e-5 sigma in the estimates and 1.6e-4 (relative) in the predicted sigmas. The remaining difference in the sigma is the finite-difference propagation of `fitlib.sigma` against the analytic one of `gf.sigmas`.
- B: lin.py is the numpy 'odr 2 steps' (no beam row, so free mode only): agreement 3e-5 sigma on 2,000 tracks, 0 failures.
- C: the 2 steps used by the gigafit are not fully converged for a few tracks: the p99 of abs(estimate(2 steps) - estimate(12 steps)) is 0.02 sigma at most, the maximum 0.17 sigma (d0, beam). The rows of the tables use 2 steps.
- D: torch `params(p)` equals `fitlib.params(hits, p)` to 7e-13 (conversion of kappa, tanl, d to c, eta, d0 and the pT / phi / d0 / eta error conventions).

## 7. Neural nets (job list only)

- `jobs.txt`: 75 runs = cfg 2 (NN2), 3 (NN3), 123 (all three) x targets z0, phi, pt, eta (beam mode, trA+trB) and d0 (free mode, wA+wB) x seeds 1 to 5; 16x16, lr 3e-3, 8000 steps, batch 2048 (`gf.py` defaults), base = Lorentz-shifted hits, loss, optimiser, schedule, checkpoint rule as `gf.py`. Format `cfg target hidden seed lr name`, claims in `claims/`, outputs in `runs/NAME.{json,npz,pt,sc.pt}`. `launch.sh` (8 workers on the L40, 4 on the L4) was not run.
- Each run also writes its errors on the gun17 test set (`test_e`), the holdout and the PU200 muons (`pu_e`, nothing refitted).
- Smoke test (GPU 0 of lnx4555, `CUDA_VISIBLE_DEVICES=0`, cfg 123, target z0, seed 1, 300 steps, ~1 min of GPU time in all): trains without NaN (0 skipped steps, train loss 0.595 / 0.579 / 0.543 at steps 100 / 200 / 300, hold loss 0.578 / 0.558 / 0.556, hold 1 sigma of z0 1.334 / 1.310 / 1.307 mm). 145 s per 1000 steps (8000 steps = about 19 min) while 24 evaluation processes shared the machine; torch peak GPU memory 1.55 GB allocated / 1.78 GB reserved (nvidia-smi: 2.2 GB for the process). 354,973 training tracks, 39,498 holdout tracks.
- CPU runs of the other code paths (30,000 training tracks, 20 steps each; cfg 3 d0 free mode, cfg 2 pt, cfg 123 d0): all run to the end with 0 skipped steps and finite losses (cfg 2 pt starts at a loss of 9.9 because the plain fit's predicted pT sigma is much smaller than its pT error, an rms pull of about 4: no scattering term; the sigma head learns this).
- After 300 steps the net already moves the gun17 z0 1 sigma over all pT from 1.369 mm (plain gigafit + Lorentz) to 1.311 mm; this is a smoke test, not a result (no learning-rate schedule length, one seed).
- `evaluate_nets.py g17|pu [B]` was tested on the smoke run (partial: only the z0 net, the other parameters keep the gigafit + Lorentz value and are flagged incomplete); the real call is `bash run.sh evaluate_nets.py g17 400; bash run.sh evaluate_nets.py pu 400`. It reports one net = mean over the 5 seeds of the per-seed 1 sigma and W/T/L (min and max in the json), the 5-seed mean prediction (mean of the seeds' errors per muon), W/T/L vs official KF, improved KF + LUT and the gigafit + Lorentz, and DSP = fit (265, or 392 with lin.py) + nets by the `make_table.py nets_dsp` rule (5-seed mean prediction = 5 x nets).

## 8. Checks and their outcome

| check | outcome |
|---|---|
| dump counts equal kf-nn's fitted muons (gun17 39,486 / 39,616; trA+trB 394,678; wA+wB 185,750; PU200 39,265 / 39,445) | all equal |
| every muon of the base set found once in my dump, in kf-holistic and in the limit files (key = event, pT, eta, phi) | 0 missing, 0 duplicate keys (PU200 needs the event number: first attempt without it matched wrong muons, found by 25,270 duplicate keys, fixed and rerun) |
| gigafit non-finite fits | 0 of every set |
| official KF, improved KF + LUT, FastFit + net 1 sigma equal kf-nn report 4.1 (pT 2-5 / >=135 GeV: official 1.412 / 4.933 %, improved KF + LUT 1.043 / 2.485 %, FastFit + net 1.655 / 7.812 %) | equal to the 3 digits of the report; kf-holistic final + LUT 1.04 / 2.50 % as kf-limit; limit L4m pT >= 135 GeV 2.486 % (kf-limit 2.49 %) |
| W/T/L of the existing rows against kf-nn report 4.2 / 5.2 | improved KF + LUT vs official 107/5/0 (kf-nn 108/4/0), FastFit + net vs official 9/37/66 (11/33/68), Frankenstein c vs improved KF + LUT 44/68/0 (40/72/0), PU200 105/7/0, 10/40/62, 37/75/0 identical; gun17 differences from the 39 muons dropped for the firmware common set and the bootstrap draws |
| parity of the fit (section 6) | 1e-5 sigma in the estimates, 1.6e-4 relative in predicted sigmas (kf-holistic wfit); 3e-5 sigma (lin.py) |
| LUT and nets never see test muons | LUT trained on the training parts of trA+trB / wA+wB only; PU200 uses the same frozen LUT |
| smoke test of the net training (section 7) | no NaN, 0 skipped steps |

## 9. Not done, and caveats

- Net runs: not started (job list only), so no net rows in the tables above; `evaluate_nets.py` is tested on the smoke run only, not on a full set of 5 seeds x 15 configurations.
- No bend pseudo-hit and no scattering kinks in the gigafit, by the brief; the gap to the improved KF at 2-10 GeV is consistent with missing scattering but no ablation that adds a kink term was run.
- The gigafit uses 2 Gauss-Newton steps from the FastFit seed; a 3-step variant (397 DSP) was counted but not evaluated.
- Firmware KF DSP: no number exists. The bias LUT, module table and Lorentz shifts are costed as 0 DSP (tables), as in kf-improve.
- The kf-holistic final row's LUT is cross-fitted on the kf-holistic muons with a finite fit, not on the common set of this study (differences are in the LUT training only; the 1 sigma agrees with kf-limit).
- Hit errors are the geometric stub errors (the 5 um floor on the normal is a convention of the reco-hit fit); the measured stub errors of kf-limit are not used.
- W/T/L use B = 400 resamples (kf-nn), not the 2,000 of the reco-hit gigafitter study; cells at the 95 % boundary can flip between runs.
- No synthesis, latency or fixed-point study of the gigafit on stubs.
