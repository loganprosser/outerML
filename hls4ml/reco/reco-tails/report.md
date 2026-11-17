# reco-tails: where the fat tails of the best model come from

Best model = cls+fpga R2 fit + one 16x16 net per parameter (reco-nn). 12,126 test rows (10,959 distinct truth pT; 1,167 mirror pairs). z0 on prompt copies, others on displaced copies.
Limit = per-track Cramer-Rao sigma with Gaussian scattering (`crlb_cls+fpga_test_disp.npz`, column ms). Gaussian beyond 4 sigma: 0.0063 %.

## Result in four lines
- Most of the quoted low-pT tail (3 to 8 % beyond 4 x pT-group sigma) is the spread of per-track sigma (97 to 100 % of those tracks are endcap, eta >= 0.9, vs 80 % of all). Per own sigma the tail is 0.5 to 1.1 % at pT 0-30 GeV, still 80 to 170 times Gaussian.
- At pT 0-30 GeV that remaining tail is real multiple scattering, which is not Gaussian (3.4 % of dip-plane kinks beyond 3 theta0 vs 0.27 %). Truth sim hits + Gaussian hit noise through the same fit give 75 to 98 % of the observed tail rate.
- At pT >= 65 GeV scattering gives under 0.3 %; the tail (0.8 to 1.4 %) is hit selection: a kept hit with residual > 4 sigma in 93 to 100 % of tail tracks vs 2 % of core (pT >= 135 GeV).
- The nets and the lookup table do not create tails; the worst-hit drop turns scattering kinks into z0 and eta tails.

## 1. Tail rates (best model; % of tracks; A = |error| > 4 x own sigma, |eta| < 2.4; B = > 4 x pT-group sigma, as best_dist.png)
| param | def | 0-30 | 30-65 | 65-100 | 100-135 | >=135 GeV |
|---|---|---|---|---|---|---|
| d0 | A | 0.50 | 0.54 | 0.76 | 1.07 | 1.03 |
| d0 | B | 3.12 | 3.86 | 1.32 | 1.65 | 1.13 |
| z0 | A | 1.10 | 0.38 | 0.56 | 0.41 | 0.75 |
| z0 | B | 5.26 | 3.51 | 0.86 | 0.41 | 0.84 |
| phi | A | 0.57 | 0.65 | 0.86 | 1.15 | 1.22 |
| phi | B | 5.29 | 5.68 | 2.08 | 2.06 | 1.13 |
| pT | A | 0.65 | 0.68 | 0.86 | 1.15 | 1.41 |
| pT | B | 7.94 | 6.53 | 2.13 | 1.98 | 1.31 |
| eta | A | 1.07 | 0.33 | 0.56 | 0.25 | 0.75 |
| eta | B | 2.25 | 0.51 | 0.66 | 0.33 | 0.75 |

- B reproduces the numbers quoted in the task (3.1, 5.3, 5.3, 7.9, 2.2 %).
- 358 tracks with |eta| > 2.4 are excluded from A: the limit sigma collapses there (z0 median 12 um above |eta| 2.45 vs 4 mm below).
- Per-track pull s68 at pT 0-30: d0 0.95, z0 1.11, phi 1.14, pT 1.02, eta 1.14.
- Tail track counts at pT 0-30 (A): d0 19, z0 42, phi 22, pT 25, eta 41. Counts are small; rates carry about 20 to 30 % statistical error.

## 2a. Non-Gaussian multiple scattering (truth sim hits, lower sensor, 4 interior hits per track, normalised by Highland theta0 of limits.py)
Bend plane: per-track curvature scale removed (fit alpha, absorbs energy loss and field scale). Dip plane needs no correction.
| kinks | n | rms | MAD sigma | beyond 3 theta0 | beyond 5 theta0 | beyond 10 theta0 |
|---|---|---|---|---|---|---|
| Gaussian | | 1 | 1 | 0.27 % | 6e-5 % | 1e-21 % |
| dip, all pT | 38,844 | 1.42 | 1.01 | 3.44 % | 0.68 % | 0.13 % |
| dip, pT 0-30 | 10,957 | 1.54 | 1.07 | 4.69 % | 1.02 % | 0.14 % |
| bend, all pT | 38,844 | 1.19 | 0.90 | 1.87 % | 0.32 % | 0.05 % |
| bend, pT 0-30 | 10,957 | 1.21 | 0.87 | 2.03 % | 0.26 % | 0.04 % |

- Core width equals theta0 (MAD sigma 0.9 to 1.07); the tails are 7 to 13 times (3 theta0) and 10^4 times (5 theta0) the Gaussian.
- Prompt and displaced copies give the same numbers (to 0.01 %).

Tail fraction (A, pT 0-30) vs the track's largest normalised kink (theta0):
| param | 0-1 | 1-2 | 2-3 | 3-5 | 5-7 | >7 | share of tails with kink > 5 | share of core with kink > 5 |
|---|---|---|---|---|---|---|---|---|
| d0 | 0.31 % | 0.48 % | 0.32 % | 0.65 % | 0 % (n=75) | 7.5 % (n=40) | 16 % | 2.9 % |
| z0 | 0.15 % | 0.48 % | 1.71 % | 2.16 % | 3.9 % | 10.5 % | 17 % | 2.8 % |
| phi | 0.31 % | 0.42 % | 0.43 % | 1.08 % | 0 % | 10 % | 18 % | 2.9 % |
| pT | 0.15 % | 0.18 % | 0.64 % | 0.86 % | 1.33 % | 25 % | 44 % | 2.7 % |
| eta | 0 % | 0.78 % | 1.28 % | 1.94 % | 4.0 % | 10 % | 17 % | 2.8 % |

A large kink raises the tail probability 10 to 80 times but explains only 16 to 44 % of tails by itself; moderate kinks plus the hit drop (below) make up the rest.

## Counterfactual fits (decisive test; tail rate A in %, per track, 8 noise draws)
"Scat + Gauss hits": truth sim hits + Gaussian noise from each hit's class-error matrix, same R2 fit, same LUT shift. Real scattering, no readout effects.
| param | pT 0-30 best | pT 0-30 scat + Gauss hits | share reproduced | pT >= 135 best | pT >= 135 scat + Gauss hits |
|---|---|---|---|---|---|
| d0 | 0.50 | 0.41 | 82 % | 1.03 | 0.01 |
| z0 | 1.10 | 1.08 | 98 % | 0.75 | 0.21 |
| phi | 0.57 | 0.53 | 93 % | 1.22 | 0.05 |
| pT | 0.65 | 0.49 | 75 % | 1.41 | 0.06 |
| eta | 1.07 | 1.02 | 95 % | 0.75 | 0.26 |

Mechanism checks (raw fit, no LUT, pT 0-30; d0 / z0 / phi / pT / eta):
- Fit without the worst-hit drop (W): 0.78 / 0.50 / 1.17 / 3.68 / 0.57 vs with drop 0.63 / 1.04 / 1.10 / 3.55 / 1.07. The drop raises z0 and eta tails (scattering + Gaussian hits: eta 0.32 to 1.03, z0 0.32 to 1.05) and lowers them at high pT (d0 2.44 to 1.03 at >= 135 GeV).
- Oracle cluster choice: 0.52 / 1.02 / 0.99 / 3.39 / 1.04, so cluster choice is not the low-pT cause.
- Probability of being a tail in the scat + Gauss draws: tails of the real fit 40 to 60 %, other tracks 0.2 to 1.3 %.

## 2b. Wrong or missing hits (flags from sim hits; % of tail tracks vs % of core tracks)
| flag | d0 0-30 | pT 0-30 | eta 0-30 | d0 >=135 | phi >=135 | pT >=135 |
|---|---|---|---|---|---|---|
| tail tracks (n) | 19 | 25 | 41 | 11 | 13 | 15 |
| wrong cluster (chosen != nearest) | 26 vs 3.0 | 20 vs 3.0 | 2.4 vs 3.1 | 45 vs 2.7 | 38 vs 2.7 | 33 vs 2.7 |
| kept hit with residual > 4 sigma | 32 vs 2.3 | 36 vs 2.2 | 9.8 vs 2.4 | 100 vs 1.8 | 100 vs 1.6 | 93 vs 1.5 |
| good hit dropped (residual < 2 sigma) | 10 vs 6.4 | 52 vs 6.1 | 71 vs 5.7 | 18 vs 0.9 | 23 vs 0.8 | 27 vs 0.7 |
| bad hit dropped (residual > 4 sigma) | 32 vs 4.7 | 20 vs 4.7 | 4.9 vs 4.8 | 82 vs 8.3 | 77 vs 8.3 | 73 vs 8.2 |
| merged cluster chosen | 0 vs 0.1 | 0 vs 0.1 | 0 vs 0.1 | 0 vs 0.4 | 0 vs 0.4 | 0 vs 0.4 |
| missing hit (sim hit, no reco hit) | 0 | 0 | 0 | 0 | 0 | 0 |
| kink > 5 theta0 | 16 vs 2.9 | 44 vs 2.7 | 17 vs 2.8 | 9 vs 3.0 | 8 vs 3.0 | 7 vs 3.0 |
All five parameters in `results.json` ("hit_flags").

## 2c. Energy loss
Truth momentum along the track is not in the extracted data (the ntuple is only on lnx4555); not tested directly. Proxy: per-track curvature scale alpha from the sim hits, median alpha - 1: -1.7 % (pT 0-30), -1.2 % (30-65), -0.25 % (65-100), +0.04 % (100-135), +0.25 % (>= 135). It does not scale as 1/pT, so it is mostly field-map or convention, not ionisation loss. It is removed by the LUT: the raw-fit pT tail 3.55 % drops to 0.63 % with the LUT. Tail tracks vs core |alpha - 1|: 2.0 to 4.4 % vs 1.6 %.

## 2d. Our own processing (pT 0-30, A, %)
| param | fit, no LUT | fit + LUT | best (LUT + net) | tails in best and in no-LUT | only in best | only in no-LUT |
|---|---|---|---|---|---|---|
| d0 | 0.63 | 0.55 | 0.50 | 17 | 2 | 7 |
| z0 | 1.04 | 1.12 | 1.10 | 37 | 5 | 3 |
| phi | 1.10 | 0.73 | 0.57 | 20 | 2 | 22 |
| pT | 3.55 | 0.63 | 0.65 | 21 | 4 | 115 |
| eta | 1.07 | 1.10 | 1.07 | 41 | 0 | 0 |
Net and LUT never add more than 5 tail tracks; they remove tails in phi and pT. The only processing step that creates tails is the worst-hit drop (z0, eta; see counterfactuals).

## 2e. Displaced-copy convention
Raw-fit tail sets are identical between the displaced and prompt copies of every test track (disp only 0, prompt only 0 for all five parameters; rates equal to 0.01 %; errors differ by at most 63 um in d0 and 1.6 mm in z0). The convention is not a cause.

## 3. What it means (best model, pT 0-30, A; median over tail vs core tracks)
| param | tail median abs error | core median abs error | limit sigma (median) | tail median abs pull |
|---|---|---|---|---|
| d0 | 1.05 mm | 0.11 mm | 0.18 mm | 5.2 |
| z0 | 13.2 mm | 1.29 mm | 1.89 mm | 4.9 |
| phi | 3.5 mrad | 0.56 mrad | 0.78 mrad | 4.6 |
| pT | 8.7 % (1.3 GeV, tail median pT 16.5 GeV) | 1.1 % (0.15 GeV) | 1.5 % | 6.1 |
| eta | 130e-4 | 14e-4 | 20e-4 | 4.8 |
- 90th percentile of tail |errors|: d0 2.4 mm, z0 20 mm, phi 10 mrad, pT 49 %.
- Tail = 10 times the core error, not just beyond the Gaussian; z0 tails of 13 mm exceed typical beam-spot vertex spacing.

Fit chi2/ndf as a flag (pT 0-30; final fit after the drop; caught = % of tail tracks above the cut; flagged = % of all tracks above the cut):
| cut chi2/ndf | flagged (all) | d0 | z0 | phi | pT | eta | any parameter (n=90) |
|---|---|---|---|---|---|---|---|
| > 1.5 | 12.6 % | 42 % | 64 % | 32 % | 64 % | 51 % | 48 % |
| > 2 | 4.4 % | 37 % | 62 % | 27 % | 52 % | 46 % | 41 % |
| > 3 | 1.8 % | 37 % | 40 % | 27 % | 44 % | 34 % | 28 % |
| > 5 | 0.8 % | 32 % | 17 % | 27 % | 44 % | 10 % | 16 % |
Median chi2/ndf tail vs core: 1.2 to 2.3 vs 0.99. Before the drop (what a trigger sees if it flags before removing a hit): cut 2 flags 9.8 % and catches 32 to 76 %; cut 3 flags 4.7 % and catches 32 to 60 %. A cut flagging 4 % of tracks catches about half of the tails; most phi and d0 tails look like good fits.

L1 trigger: about 1 % of low-pT tracks carry a z0 error of order 10 mm (wrong vertex association) and a pT error of order 9 % (1.3 GeV; threshold turn-on leakage), and chi2/ndf only catches about half of them at a 4 % flag rate.

## Figure
`tails_cause.png`: left, measured truth scattering angle / theta0 (both planes) vs Gaussian, log scale; right, tail rate vs pT for the best model (solid) and truth scattering + Gaussian hit noise (dashed), Gaussian line 0.006 %.

## Checked / not checked
- Checked: recomputed fit reproduces `fit_nolut` of test_errors.npz (max diff d0 7e-4 um, phi 1e-6 mrad, pT 3e-4 %, eta 6e-5, z0 2e-3 um); B tail rates reproduce the quoted ones.
- Not checked: energy loss directly (see 2c); the first-hit kink (unobservable from hits, so only 4 of 5 per-plane kinks of the lower sensor are measured; the counterfactuals use all real kinks); delta rays separately (no truth flag; they would appear as kept hits with large residual, which are 2 to 10 % of tail tracks at pT 0-30); the nets were not retrained with Gaussianised inputs.
- The limit sigma used for z0 is from the displaced rows; tails 4 sigma is 100 to 170 times Gaussian even after this.
- Small tail counts (8 to 42 tracks per cell); mirror copies are 10 % of rows. The share-reproduced numbers rely on the additive-LUT-shift approximation.
- Kink bend plane uses a per-track fitted curvature scale (reduces degrees of freedom: MAD sigma 0.87 to 0.90 instead of 1).
- Counterfactual fits use the first-cluster class-error matrix (same as the limit); sim-hit fits use both sensors.

## Commands (lnx7188, from claude_autorun/outerML, `run.sh` in this folder sets the env)
```
reco-tails/run.sh hls4ml/reco/reco-tails/tails.py test_disp 40;  ... test_prompt 40      # per-track diagnostics, 2 min each
reco-tails/run.sh hls4ml/reco/reco-tails/tails2.py test_disp 40; ... test_prompt 40      # counterfactual fits, 7 min each
venv/bin/python hls4ml/reco/reco-tails/analysis.py                                      # results.json, tails_cause.png
```
Files: `tails.py`, `tails2.py`, `analysis.py`, `run.sh`, `results.json`, `tails_cause.png`, `tails*_test_*.npz`, logs.
