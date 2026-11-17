# Improved KF, old FastFit + NN, or improved KF + correction NN (official L1 stubs, gun17 and PU200)

All numbers come from `results.json` (assembled by `make_report.py` and `build_md.py` from `res_g17.json`, `res_pu.json`, `ablation_d0.json`, `d0_hold.json`, `sample_stats.json`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); pT in % of the true pT, z0 mm, phi mrad, eta 1e-4, d0 um. Regions: barrel |eta| < 0.9, transition 0.9-1.6, endcap >= 1.6. Verdict per cell (parameter, pT bin, region): paired bootstrap over muons (B = 400, kf-holistic `report.py` code unchanged), W = better with 95 % confidence, T = tie, L = worse; cells with fewer than 20 muons count as T. Beam mode (z0, phi, pT, eta) = 112 cells, free mode (d0) = 28 cells. "improved KF" = K4c of `../kf-improve/report.md` (outside-in, Lorentz, bend, scattering process noise, pre-first-stub kink, beam line in beam mode). LUT = median error per (charge sign, |eta| bin 0.2, |c| octile), trained once on the new training sample and frozen (not fitted on any test muon). Nets are in fixed point (18/18/20 bits, as `fpga-config/train.py`).

## 1. Result in short

1. Best is the Frankenstein (improved KF followed by a small correction net), but only by a few percent over the improved KF with its 0-DSP LUT. Frankenstein c 16x16 vs improved KF + LUT: beam 40/72/0, d0 9/18/1 (W/T/L, gun17); PU200 frozen beam 37/75/0, d0 9/18/1. Never a clear loss in beam mode.
2. The gain is in z0 and eta (3 to 6 % at 10 GeV and above), a little in pT and d0, none in phi (section 4.3).
3. Old method (FastFit on raw stubs + nets, inputs a) is far behind: vs the official KF 2/17/93 (8x8) and 11/33/68 (16x16) in beam mode, vs improved KF + LUT 0/2/110; its d0 is worse than the official KF (1 sigma 556 um vs 471 um at 2-5 GeV, 189 um vs 134 um at >= 135 GeV).
4. A net cannot rebuild the improved KF from the official KF outputs (d): vs improved KF + LUT 0/8/104; it gains only vs the official KF (27/85/0, beam), about what the official KF + LUT gains (21/91/0).
5. A net on the 5 KF parameters alone is about the LUT (b_kf 16x16 vs improved KF + LUT: gun17 3/109/0, PU200 10/102/0, mostly pT and d0); the covariance, chi2, layer pattern (b) and the per-stub residuals (c) carry the extra information.
6. Cost (section 6): nets of b_kf 125 (8x8) to 375 (16x16) DSP, b 360 to 850, c 655 to 1,435, on top of the KF (185 to 308 DSP; the LUT itself is free); the gain they buy over improved KF + LUT is 3 to 6 % in 1 sigma for z0 and eta (c only), at most 4 % in pT (b) and 5 % in d0 (b, c), none in phi.
7. d0 nets must be trained on a wide displaced-vertex sample: trained on prompt muons they give 10 um on gun17 (true d0 is 0), on a +-1.4 mm sample they shrink towards 0 (slope 0.80 at 2-5 GeV, 1 sigma 349 um on gun17 but only the prior), on a +-1.4 cm sample the slope is 0.994 to 0.999 for the KF-based nets and 0.97 to 1.02 for the FastFit nets (section 7). All d0 rows below use the +-1.4 cm sample.
8. The PU200 ordering is the same with nothing retrained (section 5).

## 2. Samples (CMSSW_17_0_0, D121, Phase2C22I13M9, setup of gun17, kf-pileup dump plugin `L1VPU`; no pileup in the new samples)

| sample | generator | events | muons generated | muons with a track (prompt or extended) | muons fitted and used | CPU-h | note |
|---|---|---|---|---|---|---|---|
| trA + trB | A: 5 mu pairs per event, flat pT 2-30 GeV, |eta| < 2.4, no pileup, seeds 1000-1079; B: 30-200 GeV, seeds 2000-2079 | 40,000 | 400,000 | 394,875 (genuine prompt track) | 394,678 (355,180 train + 39,498 holdout) | 36.2 | beam-mode training |
| dA + dB | same, vertex flat in x, y +-1.4 mm, z +-10 cm | 10,000 | 100,000 | 98,788 (genuine extended track) | 98,742 | 9.6 | narrow-box d0 sample (ablation only) |
| wA + wB | same, vertex flat in x, y +-1.4 cm, z +-10 cm | 20,000 | 200,000 | 185,855 (genuine extended track) | 185,750 (167,227 train + 18,523 holdout) | 18.6 | d0 training |
| gun17 | A 2-30 GeV, B 30-200 GeV, no pileup | 4,000 | 40,000 | 39,486 prompt / 39,616 extended (genuine) | 39,486 / 39,616 | - | test (unchanged) |
| PU200 muons (kf-pileup puA + puB) | same pT ranges, PU200 | 4,000 | 40,000 | 39,287 prompt / 39,467 extended (loosely genuine) | 39,265 / 39,445 | - | second test, nothing retrained |

- Time: 70,000 events cost 64.5 CPU-h (3.14 to 3.58 CPU-s per event, step 2 with the L1 chains is about 80 %); the prompt + narrow-box samples ran as 200 single-thread jobs on lnx4555 (80 in parallel; launched 03:26, last dump 04:16), the wide sample as 80 jobs (launched 04:46, last dump about 05:11). Disk 1.4 GB.
- Muon selection as gun17: signal muon = primary (event 0, bx 0) |pdg| 13, its best-chi2 genuine track per collection (prompt for beam mode, extended for d0); PU200 test uses loosely genuine tracks as kf-pileup.
- Holdout: events with (event number // 7) mod 10 = 0 (10 %), never used for training, used for the net choice. gun17 is the test; the PU200 muons are a second, frozen test.
- Vertex smearing of the displaced samples: `FlatEvtVtxGenerator` replaces the HLLHC smearing (`mkgen.sh`); true d0 sd 0.81 mm (narrow box) and 8.1 mm (wide box).

## 3. What was fitted and trained

- Fits per muon (`feat.py`), all from the official final stub list: FastFit on the raw stub positions (`hits-signal/data.py features`: unweighted algebraic circle fit + z(s) line; per-hit offsets of the first 6 stubs in radial order; 4 inner-hit fits of `fpga-config/classic.py`); improved KF K4c (code of `kf-improve/run_rows.py`; a copy with extra outputs, equal to `kfimp.run_kf` to 1e-9 on 120 tracks); official KF outputs (pT, eta, phi, z0, d0, chi2/dof, number of stubs of the stored track).
- Input sets: a_cl (FastFit 5 + inner-hit fits 4), a_local (FastFit + 24 offset inputs), a_local_cl (33); b_kf (5 KF parameters); b = b_cov (KF params, predicted sigma of the five output parameters, 10 correlations of the perigee state, chi2/ndf of the position and of the bend measurements, number of stubs, 11 layer-pattern bits = 34 inputs); c = b + per-stub residuals to the final KF track (6 stubs x (r, lower-hit residual in 2 directions, bend-hit residual in 2 directions) + 6 masks = 70 inputs); d (official params + chi2/dof + number of stubs = 7).
- Nets (`train_nn.py`, `fpga-config/train.py` protocol): 2 hidden layers 8x8 and 16x16, mean + sigma head, Gaussian NLL, AdamW, OneCycle, batch 512, 200k steps, best-holdout-NLL checkpoint, 3 learning rates (3e-3, 1e-3, 3e-4) x 3 seeds, fixed point. Beam nets 4 parameters x 7 sets x 9 runs x 2 sizes = 504, d0 nets 1 x 7 x 9 x 2 = 126, plus 36 direct-d0 nets; the two ablation d0 sets (prompt, narrow box) added 324 more. Per (parameter, set, size) the run with the lowest holdout NLL is used; for a, the best of its three sets.
- Targets: corrections to the base fit of the set (FastFit, improved KF or official KF) in um (d0, z0), urad (phi), % of pT (pT) and 1e-4 (eta); train.py's direct d0 target is also run for the FastFit sets (`a NN-direct-d0`, no better).
- Differences to train.py: inputs scaled by median / 1.4826 MAD and clipped to +-10 (fixed affine + clip, 0 DSP); training targets clipped at +-15 robust widths; 200k steps (not 300k); stub-level data without displaced copies.

## 4. gun17 (test, no pileup, 39,486 beam muons, 39,616 free muons)

### 4.1 1 sigma, all |eta|

| model | pt 2-5 GeV | pt >=135 GeV | z0 2-5 GeV | z0 >=135 GeV | phi 2-5 GeV | phi >=135 GeV | eta 2-5 GeV | eta >=135 GeV | d0 2-5 GeV | d0 >=135 GeV |
|---|---|---|---|---|---|---|---|---|---|---|
| FastFit | 4.19 | 33.5 | 10.1 | 10 | 6.57 | 1.76 | 149.8 | 148.4 | 1227.9 | 379.1 |
| FastFit + LUT | 3.83 | 26.3 | 10.2 | 10 | 6.47 | 1.01 | 149.8 | 148.5 | 1217.7 | 228.8 |
| FastFit + net (old method) 8x8 | 1.9 | 10.7 | 2.08 | 1.94 | 1.5 | 0.196 | 36.6 | 26.3 | 613.3 | 204.2 |
| FastFit + net (old method) 16x16 | 1.66 | 7.81 | 2.01 | 1.77 | 1.44 | 0.183 | 32.1 | 22.2 | 556.3 | 188.6 |
| official KF | 1.41 | 4.93 | 1.93 | 1.73 | 1.22 | 0.125 | 31.0 | 21.0 | 471.1 | 133.8 |
| official KF + LUT | 1.23 | 4.69 | 1.94 | 1.73 | 1.16 | 0.122 | 31.0 | 21.0 | 462.5 | 139.9 |
| official KF + chi2 + net 8x8 | 1.2 | 4.38 | 1.93 | 1.73 | 1.18 | 0.124 | 31.3 | 21.0 | 455.3 | 135.6 |
| official KF + chi2 + net 16x16 | 1.18 | 4.35 | 1.94 | 1.72 | 1.15 | 0.119 | 30.7 | 21.0 | 434.0 | 135.5 |
| improved KF | 1.81 | 2.66 | 1.74 | 1.1 | 1.11 | 0.0664 | 29.4 | 14.5 | 471.4 | 70.0 |
| improved KF + LUT | 1.04 | 2.48 | 1.75 | 1.1 | 1.03 | 0.0664 | 29.6 | 14.6 | 405.6 | 67.7 |
| improved KF + net (KF params only) 8x8 | 1.05 | 2.4 | 1.73 | 1.1 | 1.05 | 0.0672 | 29.5 | 14.5 | 421.3 | 70.7 |
| improved KF + net (KF params only) 16x16 | 1.01 | 2.4 | 1.74 | 1.1 | 1.02 | 0.0673 | 29.4 | 14.5 | 402.3 | 70.5 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 1.05 | 2.45 | 1.71 | 1.09 | 1.02 | 0.0669 | 29.4 | 14.5 | 391.1 | 70.7 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 1.04 | 2.39 | 1.71 | 1.08 | 1.01 | 0.0659 | 29.5 | 14.4 | 388.8 | 60.8 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 1.01 | 2.43 | 1.69 | 1.05 | 1.04 | 0.0665 | 29.7 | 14.3 | 393.2 | 60.7 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 1.03 | 2.47 | 1.71 | 1.04 | 1.03 | 0.0661 | 29.5 | 13.9 | 386.9 | 65.4 |

### 4.2 W/T/L (all muons), against the official KF and against the improved KF + LUT

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT |
|---|---|---|---|---|
| FastFit | 1/1/110 | 0/0/112 | 0/6/22 | 0/0/28 |
| FastFit + LUT | 1/1/110 | 0/0/112 | 2/4/22 | 0/0/28 |
| FastFit + net (old method) 8x8 | 2/17/93 | 0/0/112 | 0/7/21 | 0/0/28 |
| FastFit + net (old method) 16x16 | 11/33/68 | 0/2/110 | 1/6/21 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | 0/7/21 | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | 1/5/22 | 0/0/28 |
| official KF | - | 0/4/108 | - | 0/1/27 |
| official KF + LUT | 21/91/0 | 0/7/105 | 8/14/6 | 0/1/27 |
| official KF + chi2 + net 8x8 | 23/89/0 | 0/7/105 | 5/15/8 | 0/1/27 |
| official KF + chi2 + net 16x16 | 27/85/0 | 0/8/104 | 6/16/6 | 0/2/26 |
| improved KF | 102/8/2 | 0/85/27 | 23/4/1 | 2/13/13 |
| improved KF + LUT | 108/4/0 | - | 27/1/0 | - |
| improved KF + net (KF params only) 8x8 | 107/5/0 | 4/107/1 | 27/1/0 | 2/21/5 |
| improved KF + net (KF params only) 16x16 | 108/4/0 | 3/109/0 | 27/1/0 | 2/22/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 107/5/0 | 17/95/0 | 27/1/0 | 4/20/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 108/4/0 | 20/92/0 | 27/1/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 108/4/0 | 31/80/1 | 27/1/0 | 8/19/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 109/3/0 | 40/72/0 | 27/1/0 | 9/18/1 |

### 4.3 W/T/L per parameter against the improved KF + LUT (28 cells each)

| model | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| FastFit | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + LUT | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 8x8 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 16x16 | 0/0/28 | 0/1/27 | 0/0/28 | 0/1/27 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | - | - | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | - | - | 0/0/28 |
| official KF | 0/0/28 | 0/2/26 | 0/0/28 | 0/2/26 | 0/1/27 |
| official KF + LUT | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/1/27 |
| official KF + chi2 + net 8x8 | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/1/27 |
| official KF + chi2 + net 16x16 | 0/1/27 | 0/2/26 | 0/3/25 | 0/2/26 | 0/2/26 |
| improved KF | 0/13/15 | 0/28/0 | 0/16/12 | 0/28/0 | 2/13/13 |
| improved KF + net (KF params only) 8x8 | 4/24/0 | 0/28/0 | 0/27/1 | 0/28/0 | 2/21/5 |
| improved KF + net (KF params only) 16x16 | 3/25/0 | 0/28/0 | 0/28/0 | 0/28/0 | 2/22/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 3/25/0 | 7/21/0 | 2/26/0 | 5/23/0 | 4/20/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 6/22/0 | 6/22/0 | 2/26/0 | 6/22/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 5/23/0 | 16/12/0 | 0/27/1 | 10/18/0 | 8/19/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 1/27/0 | 18/10/0 | 3/25/0 | 18/10/0 | 9/18/1 |

### 4.4 Best per parameter (most W minus L against the improved KF + LUT, ties by fewer DSP)

| parameter | best model | W/T/L vs improved KF + LUT, gun17 (28 cells) | same, PU200 frozen | 1 sigma 2-5 GeV: model / improved KF + LUT / official KF | 1 sigma >=135 GeV: same | net DSP |
|---|---|---|---|---|---|---|
| pT [%] | Frankenstein b 16x16 | 6/22/0 | 10/18/0 | 1.04 / 1.04 / 1.41 | 2.39 / 2.48 / 4.93 | 170 |
| z0 [mm] | Frankenstein c 16x16 | 18/10/0 | 17/11/0 | 1.71 / 1.75 / 1.93 | 1.04 / 1.1 / 1.73 | 287 |
| phi [mrad] | Frankenstein c 16x16 | 3/25/0 | 3/25/0 | 1.03 / 1.03 / 1.22 | 0.0661 / 0.0664 / 0.125 | 287 |
| eta [1e-4] | Frankenstein c 16x16 | 18/10/0 | 13/15/0 | 29.5 / 29.6 / 31.0 | 13.9 / 14.6 / 21.0 | 287 |
| d0 [um] | Frankenstein c 16x16 | 9/18/1 | 9/18/1 | 386.9 / 405.6 / 471.1 | 65.4 / 67.7 / 133.8 | 287 |

- pT: b 16x16 adds up to 3.6 % (2.48 to 2.39 % at >= 135 GeV); z0: c 16x16 3.5 to 6.4 % and eta 3.6 to 4.4 % at >= 10 GeV (the residuals matter, b gives under 4 % in z0, under 3 % in eta); phi: nothing measurable; d0: 4.6 % at 2-5 GeV (387 vs 406 um), at >= 135 GeV the nets scatter between 61 and 71 um (net to net), see section 7.
- Fixed point costs almost nothing: fixed / float 1 sigma ratio of the chosen nets 0.9995 to 1.0002 on gun17 and 0.9972 to 1.0005 on PU200 (`results.json`, `fixed_over_float_s68`). Seed scatter (max - min over 3 seeds)/mean of the overall 1 sigma at the chosen set and learning rate: at most 2.5 % for nets on KF fits (c NN 8x8, d0), at most 10.6 % for FastFit nets (a NN 8x8, pt) (`seed_s68_all`).

## 5. PU200 muons (frozen: nets, LUT, module table from the no-pileup training; nothing retrained)

### 5.1 1 sigma, all |eta|

| model | pt 2-5 GeV | pt >=135 GeV | z0 2-5 GeV | z0 >=135 GeV | phi 2-5 GeV | phi >=135 GeV | eta 2-5 GeV | eta >=135 GeV | d0 2-5 GeV | d0 >=135 GeV |
|---|---|---|---|---|---|---|---|---|---|---|
| FastFit | 4.13 | 33.5 | 10.7 | 10 | 5.51 | 1.64 | 160.9 | 150.2 | 1033.9 | 363.5 |
| FastFit + LUT | 3.96 | 26.3 | 10.7 | 9.96 | 5.66 | 0.944 | 160.3 | 150.4 | 1024.9 | 224.6 |
| FastFit + net (old method) 8x8 | 1.69 | 10.9 | 2.04 | 1.93 | 1.34 | 0.194 | 38.1 | 28.2 | 571.4 | 208.8 |
| FastFit + net (old method) 16x16 | 1.6 | 7.65 | 2.05 | 1.83 | 1.4 | 0.18 | 33.8 | 23.6 | 563.9 | 191.4 |
| official KF | 1.32 | 5.1 | 1.94 | 1.79 | 1.18 | 0.129 | 32.8 | 22.2 | 469.5 | 135.8 |
| official KF + LUT | 1.13 | 4.81 | 1.94 | 1.77 | 1.12 | 0.128 | 33.0 | 22.2 | 447.4 | 142.6 |
| official KF + chi2 + net 8x8 | 1.13 | 4.43 | 1.94 | 1.78 | 1.14 | 0.129 | 33.2 | 22.2 | 471.7 | 137.7 |
| official KF + chi2 + net 16x16 | 1.15 | 4.42 | 1.95 | 1.78 | 1.11 | 0.124 | 32.7 | 22.1 | 449.0 | 137.4 |
| improved KF | 1.59 | 2.88 | 1.85 | 1.19 | 1.04 | 0.0718 | 31.1 | 15.4 | 469.8 | 71.1 |
| improved KF + LUT | 1.01 | 2.61 | 1.82 | 1.19 | 1.04 | 0.0703 | 31.1 | 15.5 | 424.4 | 71.5 |
| improved KF + net (KF params only) 8x8 | 1.01 | 2.51 | 1.85 | 1.19 | 1.03 | 0.0708 | 31.0 | 15.4 | 435.9 | 72.1 |
| improved KF + net (KF params only) 16x16 | 0.977 | 2.53 | 1.85 | 1.19 | 1.02 | 0.0706 | 30.9 | 15.5 | 427.3 | 71.7 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 0.989 | 2.63 | 1.81 | 1.17 | 1.05 | 0.0707 | 30.7 | 15.3 | 415.6 | 71.8 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 0.956 | 2.54 | 1.8 | 1.17 | 1.05 | 0.0685 | 30.5 | 15.4 | 415.8 | 63.6 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 0.977 | 2.57 | 1.76 | 1.14 | 1.04 | 0.0708 | 30.9 | 15.2 | 417.5 | 64.0 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 0.989 | 2.62 | 1.7 | 1.13 | 1.03 | 0.0703 | 29.9 | 15.1 | 423.8 | 68.7 |

### 5.2 W/T/L

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT |
|---|---|---|---|---|
| FastFit | 0/2/110 | 0/0/112 | 0/7/21 | 0/0/28 |
| FastFit + LUT | 0/2/110 | 0/1/111 | 1/5/22 | 0/0/28 |
| FastFit + net (old method) 8x8 | 2/16/94 | 0/2/110 | 0/5/23 | 0/0/28 |
| FastFit + net (old method) 16x16 | 10/40/62 | 0/6/106 | 1/6/21 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | 0/5/23 | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | 1/5/22 | 0/0/28 |
| official KF | - | 0/7/105 | - | 0/2/26 |
| official KF + LUT | 19/93/0 | 0/8/104 | 7/13/8 | 0/3/25 |
| official KF + chi2 + net 8x8 | 19/91/2 | 0/7/105 | 3/18/7 | 0/2/26 |
| official KF + chi2 + net 16x16 | 22/90/0 | 0/8/104 | 5/16/7 | 0/2/26 |
| improved KF | 100/10/2 | 0/91/21 | 23/3/2 | 2/15/11 |
| improved KF + LUT | 105/7/0 | - | 26/2/0 | - |
| improved KF + net (KF params only) 8x8 | 105/7/0 | 7/105/0 | 26/2/0 | 2/23/3 |
| improved KF + net (KF params only) 16x16 | 106/6/0 | 10/102/0 | 28/0/0 | 7/19/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 106/6/0 | 12/100/0 | 28/0/0 | 5/21/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 106/6/0 | 23/89/0 | 27/1/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 106/6/0 | 31/81/0 | 27/1/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 107/5/0 | 37/75/0 | 28/0/0 | 9/18/1 |

### 5.3 W/T/L per parameter against the improved KF + LUT (28 cells each)

| model | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| FastFit | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + LUT | 0/1/27 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 8x8 | 0/1/27 | 0/1/27 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 16x16 | 0/1/27 | 0/2/26 | 0/2/26 | 0/1/27 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | - | - | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | - | - | 0/0/28 |
| official KF | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 |
| official KF + LUT | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 | 0/3/25 |
| official KF + chi2 + net 8x8 | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 |
| official KF + chi2 + net 16x16 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 |
| improved KF | 0/16/12 | 0/28/0 | 0/19/9 | 0/28/0 | 2/15/11 |
| improved KF + net (KF params only) 8x8 | 4/24/0 | 0/28/0 | 3/25/0 | 0/28/0 | 2/23/3 |
| improved KF + net (KF params only) 16x16 | 9/19/0 | 0/28/0 | 1/27/0 | 0/28/0 | 7/19/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 4/24/0 | 4/24/0 | 0/28/0 | 4/24/0 | 5/21/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 10/18/0 | 6/22/0 | 2/26/0 | 5/23/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 7/21/0 | 13/15/0 | 2/26/0 | 9/19/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 4/24/0 | 17/11/0 | 3/25/0 | 13/15/0 | 9/18/1 |

- Same ordering as gun17. The PU200 test contains the 13 % of tracks with at least one wrong stub (kf-pileup report section 5) that the training never saw; no wrong-stub subset was evaluated separately here.

## 6. Cost (DSP = ceil(multiplies x 22 / 108), `fpga-config/train.py dsp()`; no synthesis)

| model | nets, 5 parameters [DSP] | extra inputs [DSP] | fit [DSP] | total [DSP] |
|---|---|---|---|---|
| FastFit + net 8x8 | 341 (beam 4 nets 270, d0 net 71) | 11 | FastFit not counted (0) | 352 |
| FastFit + net 16x16 | 835 (beam 4 nets 668, d0 net 167) | 11 | FastFit not counted (0) | 846 |
| improved KF (params only) + net 8x8 | 125 (beam 4 nets 100, d0 net 25) | 0 | 185 to 308 | 310 to 433 |
| improved KF (params only) + net 16x16 | 375 (beam 4 nets 300, d0 net 75) | 0 | 185 to 308 | 560 to 683 |
| Frankenstein b 8x8 | 360 (beam 4 nets 288, d0 net 72) | about 52 (estimate) | 185 to 308 | 597 to 720 |
| Frankenstein b 16x16 | 850 (beam 4 nets 680, d0 net 170) | about 52 (estimate) | 185 to 308 | 1087 to 1210 |
| Frankenstein c 8x8 | 655 (beam 4 nets 524, d0 net 131) | about 91 (estimate) | 185 to 308 | 931 to 1054 |
| Frankenstein c 16x16 | 1435 (beam 4 nets 1148, d0 net 287) | about 91 (estimate) | 185 to 308 | 1711 to 1834 |
| official KF + chi2 + net 8x8 | 140 (beam 4 nets 112, d0 net 28) | 0 | 79 (4 par) / 111 (5 par) | 251 |
| official KF + chi2 + net 16x16 | 410 (beam 4 nets 328, d0 net 82) | 0 | 79 (4 par) / 111 (5 par) | 521 |
| official KF + LUT | 0 | 0 | 79 (4 par) / 111 (5 par) | 79 to 111 |
| improved KF + LUT | 0 | 0 | 185 to 308 | 185 to 308 |

- Net DSP: multiplies = n_in h1 + h1 h2 + 2 h2 per net, five nets (z0, phi, pT, eta in beam mode, d0 in free mode); the chosen input sets are in `results.json` (`info`).
- FastFit itself is not counted in `fpga-config` (0); its extra inputs cost 5 DSP (offsets) + 6 DSP (inner-hit fits). Official KF 79 DSP (4 par) / 111 DSP (5 par) and improved KF 185 DSP (outside-in only, stub list and pT known, K4') to 308 DSP (inside-out with smoother, K4) from `../kf-improve/cost.md`. This study ran an extra K3a filter pass for the pT of the process noise (kf-improve showed a fixed seed pT is equivalent), so the 185 DSP is the cost of the intended build, not of the code run here.
- "Extra inputs" for b and c: chi2 accumulation (about 15 DSP), conversion of the covariance to the output parameters and correlations (about 37 DSP), residuals to the final track for c (about 39 DSP). These are my estimates by multiply count, not in `cost.json`.
- The beam nets use the prompt-collection (4 par) fit and the d0 net the extended-collection (5 par) fit; the totals count one fit engine (official 111 DSP, improved KF 185 to 308 DSP with the beam row switched on or off). Two separate engines would add 79 DSP (official KF).
- Latency, LUT and memory use of the nets, of the scaling stage and of the log transforms are not costed.

## 7. d0: why the wide-vertex sample (prior ablation)

| d0 net trained on | net | gun17 d0 1 sigma [um] 2-5 / 30-65 / >=135 GeV | slope of d0 estimate vs true d0 on its own holdout 2-5 / 30-65 / >=135 GeV |
|---|---|---|---|
| prompt muons (d0 ~ 0) | Frankenstein b 16x16 | 10 / 9 / 8 | - / - / - |
| prompt muons (d0 ~ 0) | FastFit + net 16x16 | 12 / 9 / 10 | - / - / - |
| displaced box +-1.4 mm | Frankenstein b 16x16 | 349 / 80 / 69 | 0.80 / 0.99 / 0.98 |
| displaced box +-1.4 mm | FastFit + net 16x16 | 446 / 183 / 159 | 0.80 / 0.94 / 1.27 |
| displaced box +-1.4 cm | Frankenstein b 16x16 | 389 / 82 / 61 | 0.99 / 1.00 / 1.00 |
| displaced box +-1.4 cm | FastFit + net 16x16 | 556 / 186 / 189 | 0.97 / 1.02 / 0.97 |

- Slope = linear fit of the d0 estimate on the true d0. Prompt muons: the nets learn d0 = 0 (10 um on gun17, impossible for a fit). Box +-1.4 mm: shrinkage to the prior centre (slope 0.80 at 2-5 GeV, 1 sigma 349 um vs 471 um of the KF on gun17, whose true d0 is the prior centre). Box +-1.4 cm: slope 0.994 to 0.999 for b and c, 0.97 to 1.02 for the FastFit nets, no shrinkage; the gun17 d0 1 sigma of b 16x16 is 389 um at 2-5 GeV (improved KF 471 um, improved KF + LUT 406 um).
- Prior-free cross-check: d0 1 sigma [um] on the holdout of the wide displaced sample (true d0 spread over +-2 cm, 18,523 muons, LUT trained on the wide training sample):

| model: d0 1 sigma [um] in pT bins [GeV] | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 555 | 309 | 208 | 194 | 188 | 186 | 196 |
| official KF + LUT | 540 | 304 | 209 | 198 | 193 | 171 | 179 |
| improved KF | 483 | 255 | 124 | 85 | 75 | 74 | 75 |
| improved KF + LUT | 434 | 234 | 117 | 82 | 76 | 72 | 75 |
| a NN 16x16 | 644 | 312 | 220 | 204 | 191 | 211 | 222 |
| d NN 16x16 | 499 | 294 | 202 | 192 | 180 | 184 | 195 |
| b_kf NN 16x16 | 432 | 234 | 118 | 84 | 74 | 76 | 77 |
| b NN 8x8 | 431 | 234 | 117 | 83 | 75 | 74 | 77 |
| b NN 16x16 | 424 | 233 | 117 | 82 | 76 | 73 | 67 |
| c NN 8x8 | 422 | 233 | 117 | 83 | 74 | 74 | 68 |
| c NN 16x16 | 428 | 227 | 115 | 81 | 75 | 73 | 73 |

- On the displaced holdout the nets are within about 5 % of improved KF + LUT at 2-135 GeV and from 10 % better to 3 % worse at >= 135 GeV, where net to net scatter (61 to 71 um on gun17, 67 to 77 um on the holdout) is as large as the effect. d0 is the weakest claim of this study.

## 8. Checked and not checked

Checked
- Reproduction: official KF 1 sigma equals the kf-holistic / kf-pileup tables (official pT 1.41 % at 2-5 GeV, 4.93 % at >= 135 GeV on gun17; 1.32 % and 5.10 % on PU200); improved KF + LUT agrees within 1 % with kf-holistic final + LUT (pT 1.04 % vs 1.04 % at 2-5 GeV, 2.48 % vs 2.50 % at >= 135 GeV; different LUT training sample); official d0 sign convention checked on displaced muons (official KF d0 1 sigma 555 um at 2-5 GeV on the displaced holdout; a wrong sign would give the 8 mm spread of the true d0).
- The K4c copy with extra outputs equals `kfimp.run_kf` (assert in `feat.py check=True`, 120 gun17 tracks).
- Fixed-point nets equal their float versions to 0.3 % (ratio 0.9995 to 1.0002 gun17, 0.9972 to 1.0005 PU200); 3 seeds x 3 learning rates per net; choice only on the holdout; LUT and nets never see gun17 or PU200 muons.
- Failures: 197 of 394,875 training tracks (0.05 %), 46 of 98,788 narrow-box, 105 of 185,855 wide-box and 22 of 39,287 PU200 prompt tracks were not featurised (unfittable or module missing from the table) and drop out of all rows alike.
- Leak ablation of d0 (section 7), displaced holdout, direct-d0 target.

Not checked
- No synthesis, no latency or LUT numbers; DSP counts are the formula of `train.py dsp()` and kf-improve's multiply counts, the extra inputs of b and c are my estimates.
- Learning rate 3e-3 (edge of the protocol grid) is chosen for most nets; a larger rate or 300k steps (train.py's original) was not tried.
- Only the prompt-trained z0, phi, pT, eta nets: they carry the flat-pT and flat-eta prior of the muon gun (the test samples have the same); other pT spectra were not tested. The beam-line constraint is part of beam mode by definition.
- PU200: pileup library reuse and the 1 GeV TP cut of kf-pileup apply; no pileup in the training set; no fakes or efficiency study; muon gun only (no ttbar).
- FastFit per-hit offsets use the first 6 stubs in radial order (slot = radial order, not detector layer group as in `hits-signal`); the deck's chosen sizes (16x16 for d0, 8x8 for the rest on ff_cl) were not imposed, the holdout chose among a_cl, a_local, a_local_cl.
- Firmware KF, hit removal, ttbar and the 2-10 GeV no-pileup sample of kf-pileup were not repeated; region tables (barrel, transition, endcap) are in `results.json` but not shown here.

## 9. Commands (cluster `claude_autorun/outerML/hls4ml/kalman/kf-nn`, `bash run.sh script.py ...` sets the environment)

```
bash sync.sh                                   # code up;  bash pull.sh   # results down
nohup bash launch_gen.sh 80 &                  # prompt (trA, trB) and narrow-box (dA, dB) samples, resumable
nohup bash launch_wide.sh 80 &                 # wide-box d0 sample (wA, wB)
bash prep_all.sh                               # dump trees -> npz -> fit products (data/f_tr.npz, f_d.npz)
bash run.sh run_feat.py gun17 data/f_gun17.npz colls=0,1
bash run.sh run_feat.py prep data/f_pu.npz kf-pileup/data/puA.npz,puB.npz colls=0,1 genuine=0
bash run.sh build_nn.py test nn_g17_c0.npz data/f_gun17.npz 0   # c1, and nn_pu_c0/1 likewise
bash train_all.sh                              # nets on the narrow-box d0 sample (ablation), beam nets on the prompt sample
bash wide_all.sh                               # wide d0 sample -> nets -> evaluate.py g17 / pu -> ablation_d0.py -> make_report.py
bash run.sh evaluate.py g17 res_g17.json 400 ; bash run.sh evaluate.py pu res_pu.json 400
bash run.sh d0_hold.py ; bash run.sh make_report.py res ; python3 build_md.py
```

Evidence: `results.json`, `res_g17.json`, `res_pu.json`, `fragments.md`, `ablation_d0.json`, `d0_hold.json`, `sample_stats.json`, `kf_nn.png`, `logs/`; per-net files `runs_beam/`, `runs_d0/` (narrow box), `runs_d0w/` (wide box), `runs_d0leak/` stay on the cluster. Nothing in the existing study folders was modified.
