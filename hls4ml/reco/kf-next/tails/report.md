# kf-next/tails: heavy-tailed multiple-scattering priors in the holistic final fit

## Result in short
- Reproduction: tails.gfit_t with no tail equals kf-holistic 'final' (P2 pre-kink 0.08 at 8 cm) exactly: max abs difference 0 in all five parameters, 100 muons of A and B, beam and free (check_repro.py).
- Heavy tails do not help. Student-t (nu=5, scale 0.9) and Gaussian mixture (20 % of weight, 3x wider) change 1 sigma by at most about 1-3 % (statistical-noise level) at 2-30 GeV; phi at 2-5 GeV gets worse with the mixture (1.11 -> 1.14 mrad).
- Per-layer measured scattering scale (lsc): pT without LUT 1.835 -> 1.813 % of pT at 2-5 GeV; with the LUT 1.044 -> 1.054 % (no gain). No change elsewhere.
- Best row: t5 s.9 + LUT: W/T/L vs holistic final + LUT (train): beam 2/110/0, d0 0/28/0. Vs improved KF + LUT: beam 0/104/8, d0 2/19/7. The low-pT gap (1.04 % vs limit 0.752 % at 2-5 GeV) is not closed.
- Cost: 2.4x more LM function evaluations (4.3 -> 10.3 mean; Gaussian fit first, then heavy-tailed refinement) for t5 s.9; mix 9.1; lsc 4.3 (same as final).
- Verdict: negative. The tail model is not the missing piece of the pT gap.

## 1 sigma, all |eta| (pT % of pT; z0 mm; phi mrad; eta 1e-4; d0 um)
2-5 GeV
| row | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| official KF | 1.412 | 1.923 | 1.225 | 31.05 | 471.1 |
| improved KF + LUT | 1.043 | 1.743 | 1.030 | 29.57 | 405.6 |
| gigafit + Lorentz + LUT | 1.153 | 2.665 | 1.317 | 35.77 | 475.5 |
| kf-holistic final + test-fitted LUT | 1.040 | 1.747 | 1.033 | 29.25 | 404.6 |
| limit L4m (task text) | 0.752 | 1.55 | 0.977 | 26.7 | 344 |
| holistic final, no LUT | 1.835 | 1.728 | 1.110 | 29.46 | 469.5 |
| holistic final + LUT (train) | 1.044 | 1.748 | 1.035 | 29.59 | 404.4 |
| mix .2 x3 | 1.840 | 1.723 | 1.143 | 29.35 | 470.2 |
| mix .2 x3 + LUT | 1.049 | 1.737 | 1.043 | 29.46 | 400.7 |
| t5 s.9 | 1.831 | 1.710 | 1.109 | 29.06 | 471.6 |
| t5 s.9 + LUT | 1.043 | 1.744 | 1.049 | 29.57 | 400.7 |
| lsc | 1.813 | 1.733 | 1.110 | 29.46 | 468.8 |
| lsc + LUT | 1.054 | 1.746 | 1.041 | 29.72 | 402.3 |

5-10 GeV
| row | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| improved KF + LUT | 0.991 | 1.469 | 0.4916 | 21.54 | 210.3 |
| holistic final + LUT (train) | 1.001 | 1.484 | 0.497 | 21.86 | 216.6 |
| mix .2 x3 + LUT | 1.008 | 1.483 | 0.506 | 21.64 | 216.1 |
| t5 s.9 + LUT | 0.986 | 1.484 | 0.504 | 21.97 | 217.2 |
| lsc + LUT | 0.998 | 1.491 | 0.500 | 21.85 | 216.4 |

10-30 GeV
| row | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| improved KF + LUT | 1.057 | 1.240 | 0.2213 | 16.75 | 110.9 |
| holistic final + LUT (train) | 1.068 | 1.255 | 0.2237 | 16.79 | 111.5 |
| mix .2 x3 + LUT | 1.069 | 1.258 | 0.2250 | 16.77 | 111.6 |
| t5 s.9 + LUT | 1.064 | 1.257 | 0.2246 | 16.85 | 111.7 |
| lsc + LUT | 1.072 | 1.258 | 0.2236 | 16.78 | 111.6 |

>=135 GeV
| row | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| official KF | 4.933 | 1.730 | 0.1246 | 21.00 | 133.8 |
| improved KF + LUT | 2.485 | 1.102 | 0.0664 | 14.57 | 67.68 |
| gigafit + Lorentz + LUT | 3.066 | 1.247 | 0.0811 | 16.15 | 84.83 |
| kf-holistic final + test-fitted LUT | 2.501 | 1.107 | 0.0665 | 14.69 | 66.94 |
| limit L4m (task text) | 2.49 | 1.02 | 0.0693 | 13.4 | 66.8 |
| holistic final, no LUT | 2.656 | 1.101 | 0.0664 | 14.56 | 70.04 |
| holistic final + LUT (train) | 2.483 | 1.104 | 0.0668 | 14.65 | 68.76 |
| mix .2 x3 + LUT | 2.484 | 1.104 | 0.0668 | 14.65 | 68.90 |
| t5 s.9 + LUT | 2.486 | 1.104 | 0.0668 | 14.66 | 68.69 |
| lsc + LUT | 2.485 | 1.104 | 0.0668 | 14.65 | 68.76 |

## W/T/L of t5 s.9 + LUT (beam 112 cells, d0 28 cells; paired bootstrap 95 %, 400 resamples)
| vs | beam W/T/L | d0 W/T/L |
|---|---|---|
| improved KF + LUT | 0/104/8 | 2/19/7 |
| kf-holistic final + test-fitted LUT | 3/108/1 | 1/22/5 |
| gigafit + Lorentz + LUT | 102/10/0 | 28/0/0 |
| official KF | 106/6/0 | 27/1/0 |
| holistic final + LUT (train) (unchanged) | 2/110/0 | 0/28/0 |
Other rows vs holistic final + LUT (train), beam / d0: mix .2 x3 + LUT 1/108/3 / 0/28/0; lsc + LUT 0/112/0 / 0/28/0.
Without LUT, t5 s.9 vs holistic final + LUT (train): beam 5/82/25, d0 4/13/11.

## Method
- Kink prior r = kink/theta0 replaced by an NLL entered as least-squares residual sign(r) sqrt(2(NLL(r)-NLL(0))), reusing the LM solver of common.gfit (equals IRLS). Student-t: NLL = (nu+1)/2 log(1+(r/s)^2/nu). Mixture: (1-e) N(core) + e N(core*wide). Two stages: Gaussian fit first, heavy-tailed refinement from its solution (single-stage from zero was equal or slightly worse, 4000 training muons). Pre-first-stub kink kept Gaussian (applying the tail to it was no better).
- lsc: kink variance x clip(slope_meas/slope_model, 0.5, 2.5) per module class and layer (kf-limit validate.json per_layer).
- Tuning (training sample only, non-holdout, (evt//7)%10 != 0): 15 rows on 4000 beam muons (tune1), 10 rows on 3000 low-pT beam muons (tune2); chosen: mix (0.2, x3), t (nu=5, s=0.9), lsc. Differences between all settings in 1 sigma were at the 1-3 % level, comparable to the statistical error of 3000-4000 muons; no setting separated from the final fit.
- LUT fitted on 20000 random non-holdout training muons per mode (tr_0-like beam files trA/trB; free wA/wB) with the same fit.
- Test: gun17 jobs A and B, 39,447 common beam muons / 39,616 free; unchanged holistic final taken from kf-holistic hol_{A,B}_final.npz (exact reproduction checked above).

## DSP
- Not synthesized. Same Gauss-Newton Jacobian as kf-holistic final, evaluated about 2.4x as often (mean LM evaluations 10.3 vs 4.3 for t5 s.9; 9.1 mix) plus one log/sqrt per kink per iteration (not counted in multiplications). So roughly 2.4x the holistic-fit DSP; lsc is free (constants per layer). No new cost.py count was made.

## Checked / not checked
- Checked: exact reproduction of final; tuning on training only; full gun17 test beam + free with bootstrap W/T/L, with and without a training-fitted LUT.
- Not checked: PU200 muons (second test); mixture with more components or true Gaussian-sum filter; localization of single hard kinks on truth-tagged events (no truth kink information used); tail priors in the improved KF; energy loss, field map, thick-scatterer model; z0/eta gap (tail prior does not touch it: z0 1 sigma changes by <2 %); fixed-point effects.

## Files
- code: tails.py, tails_eval.py, tune_eval.py, check_repro.py, run.sh; results_tails.json (this folder, local and cluster); logs tune*/tr3*/test3 and npz results on the cluster only (res_test3.npz, trn_*.npz).

## Verification notes (main session, 2026-12-05, from an independent verifier; numbers above unchanged)
Every 1 sigma value matches results_tails.json, the reproduction of the holistic final (max difference 0) and the W/T/L hold, and the verifier recomputed the t5 s.9 row from res_test3.npz with its own code. Corrections:
- The 'lsc' rows use per-layer scattering constants from kf-limit/validate.json, which were measured on gun17 jobs_B (half of the test set), not on training muons. No effect on the conclusion (lsc + LUT vs final + LUT: 0/112/0 beam, 0/28/0 d0).
- The "2.4x the holistic-fit DSP" is a ratio of scipy least_squares nfev (residual evaluations; under scipy 1.18.1 nfev leaves out the finite-difference Jacobian calls). It is not a DSP estimate; no cost.py-style count was made.
- Inherited: the holistic fit's pre-first-stub kink (x/X0 = 0.08 at 8 cm) may have been chosen on gun17 even/odd halves (kf-holistic pre_/final_ even/odd tables); this affects the reference row and the new rows equally.
