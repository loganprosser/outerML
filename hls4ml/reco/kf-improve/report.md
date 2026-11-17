# Improving the L1 Kalman filter (gun17, official final stub sets)

Written by the study agent (it could not write files itself; text saved by the main session, 2026-11-17).
Verification by the main session: all 780 W/T/L grids in `rep.json` recounted from their cells (0 mismatches); key rows re-listed below from `rep.json`; cost table read from `cost.md`. Not re-run.

All numbers on gun17 with the official final stub sets: 39,486 muons (beam mode), 39,616 (free mode). W/T/L over 112 cells (beam) and 140 (free), paired bootstrap B = 300; odd events are the clean score.

## 1. Reproduction of the default KF

`kfimp.py: official_kf` = Python port of the CMSSW TMTT float KF (4-par beam, 5-par free). Official output quantisation measured from the data: 1/pT step 1.0449e-6 cm^-1 (pT = 0.0114192/rinv_q); tanL 1/512; z0 0.586 mm; free d0 24.4 um; prompt d0 a constant 12.2 um (no information).

Per muon, port vs official, full sample, after quantisation:

| | pT | eta | phi | z0 | d0 |
|---|---|---|---|---|---|
| beam, agree within 1e-3 relative | 0.72 | 0.997 | 0.995 | 0.965 | n.a. |
| free, agree within 1e-3 relative | 0.56 | 0.997 | 0.983 | 0.964 | 0.72 |
| beam, 99th percentile of the difference | 2.9 % of pT | 5.6e-4 | 0.077 mrad | 0.59 mm (one z0 quantum) | n.a. |

- pT agreement is limited by the quantum itself (0.09 % of pT at 10 GeV, 0.9 % at 100 GeV).
- Worst differences: max pT difference 22 % (beam) and 600 % (free) (`logs/check_port_full.txt`). The agent attributes them to high-pT disk tracks: fraction with pT difference > 1 % (2000-muon subsets) beam A (pT < 30 GeV) 0.1 %; beam B no disk stubs 1.6 %; beam B PS disks only 1.5 %; beam B with 2S-disk stubs 33.8 %; free B PS-disk 24 %; free B 2S-disk 56 %. These per-class numbers and the ruled-out list below come from console output of `diag_port.py` / `diag_var.py` that was not saved (fact-check: unavailable).
- Cause not resolved: the tracklet seed, the Kalman-layer order and the strip number are not in the dump. Ruled out as single causes (unsaved output): seed pT scale (0.8 to 1.25), update order, alpha sign and magnitude (x0.5 and x2 much worse), strip-centre offset up to 4 strips.
- Constant +7.7 urad phi offset (median signed difference, beam; free 7.8 urad), possibly floor quantisation of phi0 (not verified).
- As W/T/L vs the official output the port is 7/105/0 (beam) and 9/127/4 (free); per track class at pT >= 65 GeV its 1 sigma is 0.957 to 1.025 of the official (`logs/classes_main.txt`).
- All comparisons below are against the real official KF output, not the port.

## 2. Improvements one at a time

Improved filters: a perigee-parameter KF with 3D stub hits and process noise, using only stubs and module tables. Each cell: all / odd / even.

**Beam**

| step | vs official KF | with LUT vs official+LUT | with LUT vs kf-holistic final+LUT |
|---|---|---|---|
| K0 exact module covariance, same information | 76/34/2 · 70/42/0 · 72/40/0 | 79/33/0 · 73/39/0 · 74/38/0 | 0/9/103 · 0/16/96 · 0/16/96 |
| K1 + Lorentz | 89/22/1 · 85/27/0 · 87/25/0 | 90/22/0 · 87/25/0 · 88/24/0 | 0/11/101 · 0/21/91 · 0/24/88 |
| K2 + bend | 83/13/16 · 81/18/13 · 83/16/13 | 86/12/14 · 83/16/13 · 86/15/11 | 0/66/46 · 0/71/41 · 0/71/41 |
| K3a + process noise, filtered state only | 89/9/14 · 87/11/14 · 85/13/14 | 94/6/12 · 90/11/11 · 90/11/11 | 0/95/17 · 0/97/15 · 0/95/17 |
| K3b + RTS smoother | 96/11/5 · 94/13/5 · 91/17/4 | 103/8/1 · 97/15/0 · 98/14/0 | 0/100/12 · 0/104/8 · 0/103/9 |
| K3c + outside-in refit | 95/12/5 · 93/14/5 · 91/17/4 | 103/8/1 · 98/14/0 · 98/14/0 | 0/101/11 · 0/104/8 · 0/103/9 |
| K4 + material before first stub + beam row | 102/8/2 · 100/10/2 · 96/14/2 | 106/6/0 · 100/12/0 · 100/12/0 | 0/112/0 on all three |

**Free**

| step | vs official KF | with LUT vs official+LUT | with LUT vs kf-holistic final+LUT |
|---|---|---|---|
| K0 | 98/39/3 · 87/51/2 · 89/49/2 | 96/44/0 · 77/63/0 · 89/51/0 | 0/17/123 · 0/27/113 · 0/27/113 |
| K1 | 118/19/3 · 111/27/2 · 111/28/1 | 122/18/0 · 113/27/0 · 116/24/0 | 0/24/116 · 0/33/107 · 0/38/102 |
| K2 | 113/21/6 · 112/23/5 · 109/26/5 | 118/20/2 · 115/24/1 · 115/24/1 | 0/115/25 · 0/123/17 · 0/130/10 |
| K3a | 118/7/15 · 113/13/14 · 112/19/9 | 121/12/7 · 115/17/8 · 114/22/4 | 0/121/19 · 0/122/18 · 0/124/16 |
| K3b | 122/13/5 · 121/16/3 · 119/17/4 | 129/11/0 · 123/17/0 · 122/18/0 | 0/140/0 on all three |
| K3c | 123/12/5 · 121/16/3 · 119/16/5 | 129/11/0 · 124/16/0 · 122/18/0 | 0/140/0 on all three |
| K4 | 122/13/5 · 121/16/3 · 119/17/4 | 129/11/0 · 124/16/0 · 122/18/0 | 0/140/0 on all three |

Outside-in variant of K4 (K4c, the cheap form; main-session recount, all muons): with LUT vs official+LUT 108/4/0 (beam), 129/11/0 (free); vs kf-holistic final+LUT 0/112/0 and 0/140/0 (largest deviation 3.2 % beam, transition pT 2-5 GeV, ratio 0.968; 1.3 % free; largest ratio above 1: 1.020 beam, 1.012 free); vs K4 with RTS 0/112/0 and 0/140/0.

What each step buys (1 sigma ratio to the previous step, all |eta|):
- K0: at pT >= 135 GeV beam, z0 0.747 and eta 0.784 of the official; near 1 at 2-5 GeV.
- K1 Lorentz: at >= 135 GeV beam, phi 0.733 and pT 0.738 of K0; free d0 0.721.
- K2 bend: at >= 135 GeV beam, phi 0.814, pT 0.820 of K1. At 2-5 GeV z0 gets 1.44x worse (1.857 -> 2.670 mm) until process noise is added.
- K3a: repairs low-pT z0 (0.674) but worsens low-pT phi (1.497) and pT (1.181); the likely reason (not tested) is that the filtered state describes the outermost segment, not the beam line.
- K3b and K3c: all ties with each other (112/112 beam, 140/140 free), as expected if the smoother and the outside-in pass give the same estimator.
- K4: beam phi 0.862 (2-5 GeV) and 0.937 (10-30 GeV) of K3c; free within 0.994 to 1.005.
- LUT: K4 beam pT at 2-5 GeV 1.831 -> 1.040 %.

Other ideas, W/T/L vs kf-holistic final+LUT, beam all/odd/even:
- Scattering scale x0.5: 0/104/8, 0/108/4, 0/110/2. x2: 0/109/3, 0/112/0, 0/112/0. No gain; scale 1 kept.
- Fixed seed pT in the process noise: same as the state pT (0/112/0 with LUT), so the seed pT suffices.
- No bend: loses 81 beam cells (0/31/81) and 106 free cells against kf-holistic.
- Keeping the official uncorrelated phi term on top of process noise (X6 vs K3b, with LUT, 28 all-|eta| beam cells): ratios 0.993 to 1.019, mean 1.003; pT up to 1.9 % worse at 2-5 GeV, phi and z0 equal or slightly better. No gain.
- Linearising at the official output instead of our W fit: identical (112/112, 140/140); one extra re-linearisation changes nothing.
- Seed covariance: inconclusive (a wider prior makes it worse, which a prior should not do; suspected dynamic range of the double-precision covariance-form filter, not verified).
- Bend in the chi2 for stub choice: not testable on final stub sets.

## 3. Best KF vs the official KF and vs our pipeline

- vs kf-holistic: K4 + LUT matches the pipeline in every cell (0/112/0 beam, 0/140/0 free; all, odd, even). Ratio to kf-holistic: median 1.000, mean |deviation| 0.30 % beam, 0.20 % free, worst cell 1.6 % beam, 2.3 % free. For a linear model a global fit with kinks equals a KF with process noise plus a smoother; the K4 and K4c rows vs kf-holistic in `rep.json` (all ties) show it holds here. Small remaining differences: one linearisation vs iterating to convergence; kink after each module vs after each hit; weak seed prior vs none; process-noise pT from the state vs a fixed seed value.
- vs the official KF: K4 + LUT vs official + LUT is 106/6/0 beam and 129/11/0 free (all muons); odd muons 100/12/0 and 124/16/0.
- Novel finding, the official KF's stub covariance (`logs/classes_cov.txt`, beam, pT >= 65 GeV): with the exact module-geometry covariance (K0) the z0 1 sigma is 0.834 of the official for tilted-barrel tracks, 0.800 for PS-disk tracks, 0.668 for tracks with 2S-disk stubs, and 0.979 for flat-barrel tracks (free mode: tilted 0.934, PS disk 0.833). The official-style diagonal (phi, z) covariance inside the same exact engine gives 0.995 (tilted) and 0.998 (PS disk), so the gain comes from the covariance, not from the engine. A (phi, z) KF with the exact projected covariance (P4 float) vs K0: 0/108/4 beam, 1/137/2 free.

## 4. Cost

reco-cheapfit counting, DSP = ceil(mults x 22/108), 5.74 stubs per track. "Calibrated" = scaled by the ratio of the published updaters (52 DSP 4-par, 67 DSP 5-par; arXiv:1910.12668 Table 2) to this count's multiplies per update (66, 93), i.e. this counting is 1.27 to 1.39x above published hardware; per track at our rate the published updaters correspond to 61 and 79 DSP (`cost.json` published_scaled_dsp).

| variant | mults per track | DSP | calibrated DSP | sequential steps |
|---|---|---|---|---|
| default KF 4-par (beam) | 384 | 79 | 61 | 5.7 |
| default KF 5-par (free) | 540 | 111 | 79 | 5.75 |
| K0/K1 exact covariance + Lorentz (4-par / 5-par) | 407 / 563 | 83 / 115 | 65 / 83 | 5.7 |
| K2 + bend (4-par / 5-par) | 579 / 782 | 118 / 160 | 93 / 115 | 5.7 |
| K3a process noise, filter only (not a usable output) | 860 | 176 | 127 | 5.7 |
| K3b + RTS smoother | 1,377 | 281 | 202 | 11.5 |
| K3c default pass (stub choice) + outside-in refit | 1,239 | 253 | 182 | 11.5 |
| K3d outside-in only (stub list known) | 860 | 176 | 127 | 5.7 |
| K4 with RTS smoother (inside-out) | 1,510 | 308 | 222 | 13.5 |
| K4' outside-in only + pre-kink + beam row (stub list known) | 904 | 185 | 133 | 6.7 |
| kf-holistic G, 2 GN steps, banded kink priors | 3,352 | 683 | not scaled | about 25 |
| kf-holistic G, 3 steps | 5,028 | 1,025 | not scaled | about 37 |
| KF + RTS in the same 3D-hit form as the G fit | 2,497 | 509 | not scaled | 11.5 |

- The improved KF reaches the G pipeline's resolution at 27 to 45 % of its multiplier cost: 185 DSP (single outside-in pass, stub list known) or 308 DSP (inside-out with smoother), vs 683 DSP for the G fit counted the same way. Main-session note: if the default inside-out pass is kept to choose stubs, the cost is the K3c line plus the pre-kink/beam row, about 250 to 265 DSP.
- K0 + K1 add only 4 multiplies per update and already win 89/22/1 (beam) and 118/19/3 (free) against the official KF.
- Caveat: accuracy was measured with the exact 3D-projection filter; the DSP counts assume the sparse (phi, z, bend) form, tested only for the covariance step. Bend row and process noise in sparse form are untested; the fallback is the 3D-hit KF + RTS at 509 DSP.

## 5. Not checked

- Reproduction imperfect for high-pT disk tracks (section 1).
- Sparse FPGA form of the bend row and process noise not run.
- No fixed-point study or synthesis; dynamic range and the smoother's per-module storage not modelled; the G fit's banded-kink cost (80 mults per module) is an estimate.
- No energy loss, no per-module radiation length; material before the first stub is one effective kink (x/X0 = 0.08 cosh eta at 8 cm, from kf-holistic).
- No pileup: fakes and wrong stubs absent; no stub choice tested.
- B field: our fits use 3.8 T; the official chain uses 3.8112 T in the fit (`kfimp.py:14`), 0.29 % from 3.8 T, and an effective 3.8090 T in the output pT conversion (0.0114192 / 2.99792458e-3), 0.24 % from 3.8 T; the LUT absorbs such scale differences. The field used in the simulation was not checked.
- Official outputs are quantised, ours float. In the port, quantised vs float at pT >= 65 GeV: eta and z0 1 sigma 1.006 to 1.021, phi and pT 0.998 to 1.007; vs the official KF the float port has 16 W cells and the quantised port 7 (beam).

Nothing in kf-holistic, kf-compare or gun17 was modified; kf-holistic `report.py` and `common.py` imported unchanged. At most 22 processes; cluster load about 215 at the start.

## 6. Commands

```
bash sync.sh                                       # local -> cluster (code)
bash run.sh run_rows.py A,B main all               # steps K0-K4c and port rows
bash run.sh run_rows.py A,B extra all              # scale, fixed pT in Q, no bend, uncorrelated term
bash run.sh run_rows.py A,B extra2 all             # seed-prior variants
bash run.sh run_rows.py A,B cov all                # official-style covariance variants
bash run.sh run_rows.py A,B seedoff all            # linearisation at the official output
bash run.sh run_rows.py A,B portonly all           # port rows only
bash run.sh check_port.py main                     # reproduction vs official output
bash run.sh classes.py main ; bash run.sh classes.py cov
bash run.sh report_imp.py portonly,main,extra,extra2,cov,seedoff rep 300   # grids, LUT, W/T/L
bash pull.sh ; python3 cost.py ; python3 make_report.py                    # local tables and results.json
```

Evidence: `results.json`, `rep.json`, `rep_summary.md`, `rep_tables.md`, `fragments.md`, `cost.json`, `cost.md`, `stubstats.json`; logs `logs/check_port_full.txt`, `logs/classes_main.txt`, `logs/classes_cov.txt`, `logs/report.log`. Per-muon outputs `imp_{A,B}_*.npz` stay on the cluster (`claude_autorun/outerML/hls4ml/reco/kf-improve`).
