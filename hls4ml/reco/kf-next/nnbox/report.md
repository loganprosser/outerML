# nnbox: does a small correction net add resolution on top of B1? (2026-12-06)

Official L1 stubs, single muons. Numbers: `results_nnbox_{g17,pu}.json`, `tables_nnbox.md` (all tables, both bootstrap seeds), `results_post_{g17,pu}.json` (post-hoc diagnostic), `declared_primary.json`, logs in `logs/`. 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth). W/T/L = harness paired bootstrap 95 %, 400 resamples, cells = 7 true-pT bins x 4 |eta| regions (beam 112 cells = z0, phi, pT, eta; d0 28 cells). Units: z0 mm, eta 1e-4, pT % of the true pT, phi mrad, d0 um.

Written by the experiment agent through the shell (the file tool refused report files); corrected by the main session after an independent verifier (notes at the end).

## Result in short
- **Beam mode: a real but small gain.** B1 + net c 16x16 vs B1 + LUT, mean over 3 net seeds: gun17 21.3 / 90.3 / 0.3 (bootstrap seed 7) and 24.3 / 87.3 / 0.3 (seed 8); PU200 21.3 / 90.3 / 0.3 and 21.0 / 90.7 / 0.3. Every net seed, both bootstrap seeds, both tests: W 20 to 27, L 0 or 1. Passes the declared rule (mean W >= 6, every seed W > L and L <= 1, PU200 W > L).
- Size (gun17, all |eta|, mean of 3 seeds, 2-5 / 10-30 / >=135 GeV): z0 -1.9 / -1.5 / -1.3 %, eta +1.1 / -2.4 / -2.1 %, pT -0.5 / -1.6 / -1.6 %, phi -0.8 / -1.6 / +0.3 %. Over all bins at 5 GeV and above the change is 0 to 3 % (PU200 pT up to -4.8 % at 5-10 GeV). Phi: small but not zero (2 to 3 of 28 phi cells won per seed on gun17, 0 lost).
- 2-5 GeV is not resolved at this sample size (2,168 muons in the all-|eta| cell, 611 to 803 per region): 0 of 48 beam seed-cells won with bootstrap seed 7, 3 with seed 8 (PU200 1 and 1); point estimates gun17 z0 -1.9 %, PU200 pT -2.8 %, eta -1.6 %.
- **d0: fails the declared rule, but the null is not firm.** 6.0 / 19.0 / 3.0 (gun17), 5.7 / 19.3 / 3.0 (PU200): wins at 2-10 and 65-100 GeV, but every seed loses the endcap 100-135 and >= 135 GeV cells (1 sigma 10 to 12 % worse on gun17, 4 to 6 % on PU200). The control fails the d0 rule too (6.7 / 18.7 / 2.7, L 2 to 3 per seed; best9 6 / 20 / 2), while kf-nn's original net passes it in the same harness (9 / 18 / 1, both bootstrap seeds). So the d0 null may come from this training run (chosen d0 learning rate 3e-4 for B1, 1e-3 for the control; seed variation) rather than from B1. Cause not found.
- **Hypothesis "the kf-nn net was learning the box": its z0/eta gain overlaps strongly with the box gain.** A net on K4c wins 19 to 21 z0 and 15 to 18 eta cells against improved KF + LUT; a net on B1 wins 4 to 6 z0 and 9 eta cells against B1 + LUT. At 5 GeV and above B1 + LUT alone beats the control's z0/eta 1 sigma on gun17 (z0 -5.9 / -8.8 / -7.8 % at 10-30 / 30-65 / >=135 GeV vs the control's -5.0 / -6.4 / -5.8 %), but not at 2-5 GeV (gun17 z0 -2.2 % vs -2.4 %; PU200 eta -0.2 % vs -2.7 %) nor PU200 z0 10-30 GeV (-5.5 vs -5.8 %). 1 sigma comparisons only: no paired W/T/L of B1 + LUT vs the control was run. B1 + net beats the control by 35.3 / 76.0 / 0.7 (gun17 beam; 14 to 17 z0 and 17 to 18 eta cells), so the K4c net captured only part of the box.
- **Control reproduced in beam mode only**: K4c + net c 16x16 vs improved KF + LUT 42.3 / 69.7 / 0.0 (b7), 40.7 / 71.3 / 0.0 (b8) on gun17 beam; kf-nn reported 40 / 72 / 0. Not in d0: 6.7 / 18.7 / 2.7 vs kf-nn's 9 / 18 / 1 (fewer wins, more losses; see the d0 bullet).
- Post-hoc (not declared, one bootstrap seed): most of the gain comes from the covariance, chi2 and layer-pattern inputs; the per-stub residuals add 4 to 10 W against 0 to 3 L. B1 + net b_cov 16x16 (34 inputs) vs B1 + LUT: 20 / 20 / 17 W on gun17 but only 13 / 17 / 12 W on PU200 (net c: 20 to 23), L <= 1 per seed; net c over net b_cov 4 to 7 W on gun17, 6 to 10 W on PU200. A net on the 5 B1 parameters alone is about the LUT on gun17 (2 to 5 W).
- Cost: B1 + LUT 538 DSP; B1 + net c 16x16 2,064 DSP (3.8 x); B1 + net b_cov 16x16 about 1,440 DSP (post-hoc option). 64x64 nets and the EP-residual input (c_ep) give no extra gain.

## 1. Primary comparisons, 16x16 (W/T/L, mean over net seeds 42 / 1337 / 2024; bootstrap seed 7 / 8)

| comparison | gun17 beam (112) | gun17 d0 (28) | PU200 beam (112) | PU200 d0 (28) |
|---|---|---|---|---|
| (a) B1 + net vs B1 + LUT | 21.3/90.3/0.3 / 24.3/87.3/0.3 | 6.0/19.0/3.0 / 7.0/18.7/2.3 | 21.3/90.3/0.3 / 21.0/90.7/0.3 | 5.7/19.3/3.0 / 5.3/19.3/3.3 |
| (b) K4c + net (control) vs improved KF + LUT | 42.3/69.7/0.0 / 40.7/71.3/0.0 | 6.7/18.7/2.7 / 6.7/18.3/3.0 | 38.7/73.0/0.3 / 39.0/72.7/0.3 | 7.7/19.0/1.3 / 7.7/19.0/1.3 |
| (c) B1 + net vs K4c + net (seed sets, not matched initializations) | 35.3/76.0/0.7 / 35.3/76.0/0.7 | 7.3/20.7/0.0 / 7.0/20.7/0.3 | 38.3/72.7/1.0 / 40.0/71.3/0.7 | 6.0/21.3/0.7 / 5.3/21.7/1.0 |

Per net seed (bootstrap seed 7), beam , d0:

| comparison | test | s42 | s1337 | s2024 |
|---|---|---|---|---|
| (a) | gun17 | 22/90/0 , 6/19/3 | 22/90/0 , 6/19/3 | 20/91/1 , 6/19/3 |
| (a) | PU200 | 23/89/0 , 6/19/3 | 20/91/1 , 7/18/3 | 21/91/0 , 4/21/3 |
| (b) | gun17 | 46/66/0 , 8/17/3 | 42/70/0 , 6/19/3 | 39/73/0 , 6/20/2 |
| (b) | PU200 | 42/70/0 , 7/19/2 | 35/77/0 , 8/19/1 | 39/72/1 , 8/19/1 |
| (c) | gun17 | 32/78/2 , 8/20/0 | 37/75/0 , 7/21/0 | 37/75/0 , 7/21/0 |
| (c) | PU200 | 38/73/1 , 8/19/1 | 41/71/0 , 7/21/0 | 36/74/2 , 3/24/1 |

- Seed-averaged prediction (mean3, secondary): (a) gun17 27/85/0 beam, 7/18/3 d0; PU200 25/87/0, 6/19/3.
- kf-nn's own protocol (best9 = single lowest-holdout-NLL net of 9): (a) gun17 19/93/0, (b) 45/67/0.
- 8x8 (secondary): (a) gun17 18.3/92.7/1.0, PU200 17.7/94.0/0.3; (b) gun17 33.7/78.3/0.0; (c) gun17 39.7/72.3/0.0 (bootstrap seed 7).
- Losing cells of (a), all seeds: beam only pT endcap >= 135 GeV (s2024, gun17, ratio 1.026) and phi endcap >= 135 GeV (s1337, PU200, ratio 1.029); d0 endcap 100-135 and >= 135 GeV in every seed (gun17 ratio 1.10 to 1.12, PU200 1.04 to 1.06).

## 2. W/T/L per parameter (28 cells each, bootstrap seed 7)

| comparison | test | seed | z0 | phi | pT | eta | d0 |
|---|---|---|---|---|---|---|---|
| (a) B1 + net vs B1 + LUT | gun17 | s42 | 6/22/0 | 2/26/0 | 5/23/0 | 9/19/0 | 6/19/3 |
| | gun17 | s1337 | 5/23/0 | 2/26/0 | 6/22/0 | 9/19/0 | 6/19/3 |
| | gun17 | s2024 | 4/24/0 | 3/25/0 | 4/23/1 | 9/19/0 | 6/19/3 |
| | PU200 | s42 | 5/23/0 | 3/25/0 | 8/20/0 | 7/21/0 | 6/19/3 |
| | PU200 | s1337 | 2/26/0 | 2/25/1 | 10/18/0 | 6/22/0 | 7/18/3 |
| | PU200 | s2024 | 3/25/0 | 1/27/0 | 8/20/0 | 9/19/0 | 4/21/3 |
| (b) control vs improved KF + LUT | gun17 | s42 | 21/7/0 | 2/26/0 | 5/23/0 | 18/10/0 | 8/17/3 |
| | gun17 | s1337 | 19/9/0 | 2/26/0 | 6/22/0 | 15/13/0 | 6/19/3 |
| | gun17 | s2024 | 19/9/0 | 1/27/0 | 3/25/0 | 16/12/0 | 6/20/2 |
| (c) B1 + net vs control | gun17 | s42 | 14/14/0 | 1/27/0 | 0/26/2 | 17/11/0 | 8/20/0 |
| | gun17 | s1337 | 15/13/0 | 4/24/0 | 1/27/0 | 17/11/0 | 7/21/0 |
| | gun17 | s2024 | 17/11/0 | 1/27/0 | 1/27/0 | 18/10/0 | 7/21/0 |

kf-nn (gun17, single net, vs improved KF + LUT): z0 18/10/0, phi 3/25/0, pT 1/27/0, eta 18/10/0, d0 9/18/1. PU200 per parameter for (b) and (c), and bootstrap seed 8: `tables_nnbox.md`.

## 3. 1 sigma, all |eta|, 2-5 / 10-30 / >=135 GeV (nets: mean of the 3 seeds)

gun17 (39,447 beam muons, 39,616 free muons):

| row | DSP | z0 [mm] | eta [1e-4] | pT [% of pT] | phi [mrad] | d0 [um] |
|---|---|---|---|---|---|---|
| improved KF + LUT (harness) | 360 | 1.743 / 1.240 / 1.102 | 29.57 / 16.75 / 14.57 | 1.043 / 1.057 / 2.485 | 1.030 / 0.2213 / 0.0664 | 405.6 / 110.9 / 67.68 |
| B1 + LUT | 538 | 1.703 / 1.167 / 1.016 | 29.02 / 15.93 / 13.67 | 1.029 / 1.056 / 2.496 | 1.031 / 0.2216 / 0.0656 | 408.2 / 108.5 / 65.87 |
| Frankenstein c 16x16 (kf-nn's net) | 1,886 | 1.712 / 1.177 / 1.043 | 29.55 / 16.08 / 13.92 | 1.027 / 1.045 / 2.473 | 1.030 / 0.2178 / 0.0661 | 386.9 / 111.2 / 65.41 |
| K4c + net c 8x8 (control) | 1,106 | 1.714 / 1.185 / 1.054 | 29.35 / 16.25 / 14.18 | 1.038 / 1.045 / 2.485 | 1.029 / 0.2190 / 0.0666 | 391.5 / 110.2 / 68.75 |
| K4c + net c 16x16 (control) | 1,886 | 1.701 / 1.177 / 1.038 | 29.39 / 16.07 / 14.10 | 1.031 / 1.040 / 2.446 | 1.022 / 0.2185 / 0.0665 | 391.9 / 110.9 / 69.18 |
| B1 + net c 8x8 | 1,284 | 1.701 / 1.152 / 1.002 | 29.36 / 15.65 / 13.49 | 1.042 / 1.039 / 2.458 | 1.031 / 0.2181 / 0.0661 | 397.2 / 108.7 / 68.63 |
| **B1 + net c 16x16** | 2,064 | 1.671 / 1.149 / 1.003 | 29.34 / 15.55 / 13.38 | 1.024 / 1.039 / 2.456 | 1.023 / 0.2181 / 0.0658 | 389.9 / 108.8 / 68.05 |
| B1 + net c 64x64 | 9,499 | 1.667 / 1.148 / 1.006 | 29.29 / 15.61 / 13.39 | 1.034 / 1.043 / 2.461 | 1.023 / 0.2176 / 0.0662 | 396.2 / 109.1 / 67.83 |
| B1 + net c_ep 16x16 | 2,164 | 1.688 / 1.148 / 1.007 | 29.31 / 15.59 / 13.43 | 1.026 / 1.040 / 2.424 | 1.018 / 0.2174 / 0.0660 | 393.9 / 109.2 / 66.28 |
| B1 + net b_cov 16x16 (post-hoc) | about 1,440 | 1.679 / 1.156 / 1.008 | 29.55 / 15.70 / 13.65 | 1.036 / 1.038 / 2.450 | 1.022 / 0.2173 / 0.0661 | - |

PU200 (frozen, nothing retrained; 39,008 beam, 39,181 free muons):

| row | z0 [mm] | eta [1e-4] | pT [% of pT] | phi [mrad] | d0 [um] |
|---|---|---|---|---|---|
| improved KF + LUT (harness) | 1.805 / 1.307 / 1.188 | 31.18 / 17.31 / 15.49 | 1.008 / 1.062 / 2.580 | 1.022 / 0.2254 / 0.0703 | 421.3 / 120.7 / 71.21 |
| B1 + LUT | 1.701 / 1.236 / 1.094 | 31.12 / 16.80 / 14.54 | 1.004 / 1.075 / 2.565 | 1.019 / 0.2251 / 0.0698 | 429.0 / 118.0 / 69.20 |
| K4c + net c 16x16 (control) | 1.711 / 1.231 / 1.128 | 30.35 / 16.80 / 15.21 | 0.976 / 1.057 / 2.601 | 1.022 / 0.2253 / 0.0702 | 412.0 / 119.2 / 70.37 |
| **B1 + net c 16x16** | 1.698 / 1.205 / 1.084 | 30.61 / 16.28 / 14.41 | 0.976 / 1.055 / 2.554 | 1.017 / 0.2237 / 0.0691 | 415.4 / 117.5 / 69.59 |
| B1 + net c 64x64 | 1.663 / 1.203 / 1.085 | 30.51 / 16.34 / 14.40 | 0.979 / 1.058 / 2.557 | 1.014 / 0.2243 / 0.0701 | 411.6 / 117.6 / 69.60 |
| B1 + net b_cov 16x16 (post-hoc) | 1.670 / 1.212 / 1.086 | 30.38 / 16.58 / 14.57 | 1.001 / 1.061 / 2.564 | 1.018 / 0.2241 / 0.0698 | - |

## 4. Change of 1 sigma per pT bin, (a) B1 + net c 16x16 vs B1 + LUT [% of B1 + LUT, all |eta|, mean of 3 seeds; negative = better]

| test | parameter | 2-5 GeV | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|---|
| gun17 | z0 | -1.9 | -1.0 | -1.5 | -3.0 | -0.5 | -1.1 | -1.3 |
| gun17 | eta | +1.1 | -1.8 | -2.4 | -2.0 | -1.4 | -1.4 | -2.1 |
| gun17 | pT | -0.5 | -2.8 | -1.6 | -1.5 | -0.4 | -1.2 | -1.6 |
| gun17 | phi | -0.8 | +1.1 | -1.6 | -0.1 | -1.9 | -0.0 | +0.3 |
| gun17 | d0 | -4.5 | -2.5 | +0.3 | +0.3 | -6.7 | +0.9 | +3.3 |
| PU200 | z0 | -0.2 | +0.2 | -2.5 | +0.1 | -2.4 | -1.4 | -0.9 |
| PU200 | eta | -1.6 | -2.6 | -3.1 | -1.6 | -2.2 | -1.0 | -0.9 |
| PU200 | pT | -2.8 | -4.8 | -1.8 | -2.7 | -2.0 | -1.7 | -0.5 |
| PU200 | phi | -0.2 | +0.1 | -0.6 | -0.8 | -2.1 | -1.1 | -0.9 |
| PU200 | d0 | -3.2 | +1.1 | -0.5 | -1.0 | -4.2 | +3.9 | +0.6 |

- Significant (a) wins per pT bin, beam, summed over 4 regions x 4 parameters x 3 seeds (48 per bin), bootstrap seed 7: gun17 0 / 8 / 28 / 8 / 4 / 7 / 9, PU200 1 / 12 / 26 / 5 / 11 / 3 / 6 at 2-5 / 5-10 / 10-30 / 30-65 / 65-100 / 100-135 / >=135 GeV.
- 2-5 GeV: beam changes not significant cell by cell. d0 2-5 GeV all |eta|: won by 2 of 3 seeds (b7) / 3 of 3 (b8) on gun17 (1 sigma ratio 0.95 to 0.96), 1 of 3 on PU200.
- Same table for (b), (c), B1 + LUT vs improved KF + LUT and 64x64: `tables_nnbox.md`.

## 5. Seed spread ((max - min) / mean of the 1 sigma over 3 seeds, all |eta|, largest over the 7 pT bins)

| row | test | z0 | eta | pT | phi | d0 |
|---|---|---|---|---|---|---|
| K4c + net c 16x16 | gun17 | 2.9 % | 1.1 % | 2.9 % | 1.5 % | 2.8 % |
| B1 + net c 16x16 | gun17 | 3.4 % | 1.6 % | 2.2 % | 1.8 % | 1.5 % |
| K4c + net c 16x16 | PU200 | 3.6 % | 1.7 % | 3.2 % | 3.0 % | 2.7 % |
| B1 + net c 16x16 | PU200 | 1.9 % | 2.1 % | 2.6 % | 1.7 % | 3.0 % |

- The seed spread (up to 3.4 % in one bin) is as large as the per-bin gain of (a) (1 to 3 %); the W/T/L counts per seed are nevertheless stable (20 to 22 W at bootstrap seed 7 on gun17, 20 to 23 on PU200).

## 6. Post-hoc diagnostic: which inputs carry the gain (decided after the primary results; 16x16, beam, 3 seeds, bootstrap seed 7)

| comparison | gun17 s42 / s1337 / s2024 | PU200 s42 / s1337 / s2024 |
|---|---|---|
| B1 + net b_kf (5 B1 parameters) vs B1 + LUT | 5/107/0, 4/107/1, 2/109/1 | 13/99/0, 10/102/0, 9/103/0 |
| B1 + net b_cov (+ covariance, chi2, stub count, pattern; 34 inputs) vs B1 + LUT | 20/91/1, 20/92/0, 17/95/0 | 13/98/1, 17/95/0, 12/100/0 |
| B1 + net c (+ per-stub residuals) vs B1 + net b_cov | 5/104/3, 7/103/2, 4/108/0 | 10/100/2, 6/104/2, 8/101/3 |

- On gun17 the residuals add 4 to 7 W against 0 to 3 L, mostly eta; the PU200 b_kf wins are pT (a learned calibration beats the LUT there).
- B1 + net b_cov 16x16: 538 + 850 + about 52 = about 1,440 DSP (kf-nn's input-cost estimate for set b).

## 7. DSP (kf-nn section 6 counting: each net ceil(multiplies x 22/108), five nets; extra inputs about 91 DSP for set c, kf-nn estimate; fits from kf-improve/cost.md and boxcheap)

| pipeline | fit [DSP] | nets, 5 parameters [DSP] | extra inputs [DSP] | total [DSP] |
|---|---|---|---|---|
| improved KF (K4c as emulated) + LUT | 360 | 0 | 0 | 360 |
| B1 + LUT | 538 | 0 | 0 | 538 |
| K4c + net c 8x8 (control) | 360 | 655 | 91 | 1,106 |
| K4c + net c 16x16 (control) | 360 | 1,435 | 91 | 1,886 |
| B1 + net c 8x8 | 538 | 655 | 91 | 1,284 |
| B1 + net c 16x16 | 538 | 1,435 | 91 | 2,064 |
| B1 + net c_ep 16x16 | 538 | 1,535 | 91 | 2,164 |
| B1 + net c 64x64 | 538 | 8,870 | 91 | 9,499 |
| B1 + net b_cov 16x16 (post-hoc) | 538 | 850 | about 52 | about 1,440 |

## 8. What was trained on what
- B1: boxcheap's code path (`b1feat.py` imports bckf, run_bk, run_bf; module table kf-holistic modtab.pkl, cavity tables boxfast cavtab_{0,1}.json, moment LUT beta edge 0.0625) with extra outputs: full covariance, chi2 of position and bend, per-stub residuals to B1's final track, EP-corrected along residual b (m' - Hm x) per stub slot. K4c: kf-nn's existing fit products (feat.py), unchanged.
- Training muons: ALL of kf-nn's samples, the same muons for both arms (both fits succeeded): trA + trB beam 392,438 (353,149 train + 39,289 holdout; B1 fails on 2,240 = 0.57 % of the 394,678 K4c muons, modules missing in the kf-holistic table, as in boxcheap); wA + wB free 184,818 (166,398 train + 18,420 holdout). Holdout = (evt // 7) % 10 == 0, used only for the checkpoint and the learning-rate choice.
- Nets: kf-nn train_nn.py (copy: fpga-config path changed, "ep" input block added): Gaussian NLL, AdamW, OneCycle, batch 512, 200k steps, best-holdout-NLL checkpoint, 3 learning rates (3e-3, 1e-3, 3e-4) x 3 seeds, fixed point 18/18/20 bits; input set c = 70 inputs (c_ep 76). Learning rate per (arm, size, set, parameter) = lowest mean holdout NLL over the 3 seeds (chosen: 16x16 B1 z0 3e-3, phi 1e-3, pT 1e-3, eta 3e-3, d0 3e-4; control z0 3e-3, phi 1e-3, pT 1e-3, eta 3e-3, d0 1e-3). 360 nets in the declared runs (control 90, test 270) + 72 post-hoc, GPU 0 (L40) of lnx4555, 7 to 12 min per call.
- LUTs: kf-nn median-error LUT, fitted on the non-holdout training muons of the same row (B1 + LUT: 353,149 beam / 166,398 free). The harness 'improved KF + LUT' uses kf-nn's 355,180 / 167,227 muons; refitting it on the nnbox muons changes nothing (0/112/0, 0/28/0). B1 + LUT here beats improved KF + LUT 47/65/0 (boxcheap, LUT on 40,000 muons: 41/71/0).
- Tests: gun17 once (39,447 beam muons common to every harness row, 39,616 free), PU200 once (39,008 / 39,181; 257 / 264 muons without a B1 fit drop out, as in boxcheap). The post-hoc diagnostic evaluated gun17 and PU200 a second time, new rows only.

## 9. Protocol
- `declared_primary.json` written (22:47:26 cluster time) before any nnbox net was trained and before any gun17 / PU200 evaluation; earlier runs: `b1feat.py check` (B1 here vs boxcheap's B1 code on 597 gun17 fits) and the B1 fits on all gun17 and PU200 muons (`data/b1_g17.npz` 22:44:52, `data/b1_pu.npz` 22:47:03; logs print counts only, no truth comparison).
- Real-gain rule (declared): mean W >= 6 of 112 (or >= 3 of 28 for d0) on gun17, every net seed and both bootstrap seeds W > L and L <= 1, PU200 W > L for every seed. Beam (a): passes. d0 (a): fails (L = 2 to 4).
- At most 16 of my processes on lnx4555 (14 workers); GPU 1 left free.

## 10. Checked and not checked
Checked
- B1 code here = boxcheap's B1: max parameter difference 0 on 597 gun17 fits (beam and free); raw B1 1 sigma identical to boxcheap's stored table in every gun17 cell (max relative difference 0, both modes, 39,447 / 39,616 muons).
- Control reproduces kf-nn (section 1); kf-nn's original Frankenstein c 16x16 in the same harness: 44/68/0 (b7), 40/72/0 (b8) gun17 beam.
- Control nets' test rows equal kf-nn's nn_*_c*.npz rows (asserted: event, pT, base fits); B1 rows matched by (pT, eta, phi, event), 0 missing on gun17.
- Two bootstrap seeds (7, 8), three net seeds, gun17 and PU200; seed-averaged and best-of-9 rows as cross-checks.
Not checked
- No firmware or synthesis; DSP from formulas; the extra-input costs (91 / 52 DSP) are kf-nn's estimates; B1's along residual (c_ep) not costed separately.
- Fixed-point / float ratio of the new nets not tabulated (fixed-point predictions used throughout).
- The post-hoc diagnostic (section 6) was not declared and used one bootstrap seed.
- Whether a cheaper non-net correction using B1's predicted sigma or chi2 (for example a LUT binned also in predicted sigma) recovers the b_cov gain: not tried.
- Cells are correlated (the 'all' region overlaps the three |eta| regions), so W counts are not independent tests; no multiple-test correction beyond the declared rule.
- Wrong-stub subset of PU200, ttbar, other pT spectra: not studied.

## 11. Commands (cluster `claude_autorun/outerML/hls4ml/reco/kf-next/nnbox`)
```
bash sync.sh ; bash pull.sh                  # local <-> cluster (code up, small results down)
bash run.sh b1feat.py check 300              # B1 here == boxcheap B1
bash chain_feat.sh                           # B1 products on all samples, merge with kf-nn K4c (same muons), datasets
bash chain_train.sh ; bash chain_eval.sh     # nets (GPU 0), then eval_nb.py g17 / pu (bootstrap seeds 7, 8)
bash chain_post.sh                           # post-hoc b_kf / b_cov diagnostic
python3 make_tables.py                       # local: tables_nnbox.md
```
Big files (data/, nb_*/nk_* datasets, runs_*) stay on the cluster.

## Verification notes (independent verifier, 46 items checked; corrections applied above)
- Recomputed and matching: every W/T/L count of (a), (b), (c), 8x8, mean3, best9, 64x64, c_ep and the post-hoc rows (per seed, per parameter, per pT bin); the 2-5 GeV seed-cell counts; the losing cells and ratios; all sigma tables and per-bin changes; seed spreads; the net DSP counts (655, 1,435, 1,535, 8,870, 850).
- Recomputed from per-muon net outputs on the cluster: z0, eta and d0 1 sigma of both arms on gun17 and PU200 (within the 39-muon common-set difference); the chosen learning rates are the lowest mean holdout NLL.
- Leakage: none found. Checkpoints and learning rates from holdout NLL only; LUTs fitted on the *_train files; `declared_primary.json` (22:47:26) unchanged; training began 22:52:59, evaluation 23:31; PU200 drops the 257 muons without a B1 fit from every row.
- Corrected: d0 verdict (the control does not reproduce kf-nn's d0); declared net count (360, not 342); B1 test fits ran before the declaration (counts only); size of the gain (0 to 3 %, phi small but nonzero, 2-5 GeV unresolved); the box-overlap claim rests on 1 sigma comparisons; the per-stub residuals add 4 to 10 W, not nothing.
- (c) is not seed-paired: in train_nn.py the initialization is init(10_000*SEEDS.index(sd) + k), k = the net's index in the call, and the B1 call also trains the c_ep nets, so equal seed labels do not mean equal initial weights or minibatches. No bias follows; read (c) as a comparison of seed sets.
- Not verified: the b1feat.py check log (597 fits, not saved; the identical raw-B1 sigma covers it); the K4c 360 and B1 538 DSP were taken from earlier reports; the harness bootstrap was not re-run; kf-nn feat.py K4c features were not re-derived.
