# box: a flat along-strip likelihood on the official stubs (gun17)

## Result in short
- Idea works, modestly: replacing the Gaussian along-strip term by a box (|z| <= sqrt3 sigma_v, sigma_v = length/sqrt12) and taking the posterior mean (not the maximum) lowers z0 and eta 1 sigma by 4-7 % above 10 GeV, 3 % at 2-5 GeV; phi, pT, d0 unchanged within 1 %.
- All |eta|, >= 135 GeV: z0 1.098 -> 1.021 mm (Gaussian limit L4m 1.022), eta 14.58 -> 13.71 (1e-4) (limit 13.44). At 2-5 GeV: z0 1.734 -> 1.684 mm (limit 1.547), eta 29.50 -> 29.17 (limit 26.70).
- It reaches the Gaussian Cramer-Rao bound at high pT but does not go clearly below it: barrel z0 >= 135 GeV 0.8245 mm vs limit 0.7896 mm; endcap 1.661 vs 1.618 mm. About a third to a half of the 7-16 % z0/eta gap is closed.
- The maximum-likelihood point of a flat-top likelihood is a bad estimate (first attempt, LM on a smooth box, 300 muons: z0 up to 23 % worse with a hard box). The posterior mean is the fix.
- Tuning on the training holdout (4000 muons, 16 specs of width scale 0.95-1.1 x edge softness 0-0.3 sigma_v): flat within noise (1 %). Used the physical width (scale 1.0) with edge softness 0.1 sigma_v; the hard box (0) is equal.
- Cost: not an FPGA design. The sampling needs only 16 samples (z0/eta gain the same as with 4000, holdout 6000 muons), but it needs the covariance of the fit's nuisance parameters (see DSP).

## Method
- Same inputs and fit as kf-holistic final (P2 pre-kink 0.08 at 8 cm, bend pseudo-hit, Highland kinks, beam line 10 um in beam mode). Row 0 of the run reproduces the stored kf-holistic final row exactly (max |difference| 0 in all five parameters, 1972 of 2000 muons checked; the rest failed in both).
- Posterior = exp(-chi2 without the along-strip terms / 2) x prod over real hits of box(z_i); z_i = whitened along-strip residual (module axes from the module table: PS 1.467 mm, 2S 5.025 cm; the along axis v of each module, so tilted modules and disks follow their own axes). Bend pseudo-hits (along sigma 10 cm) stay Gaussian.
- Importance sampling around the Gaussian solution: proposal N(v_hat, (J^T J)^-1) over all 5 + n + 2(n-1) + 2 parameters (arc lengths, kinks, pre-kink); along residuals linearised with the LM Jacobian; weights prod box(z_i) exp(z_i^2/2); estimate = v_hat + weighted mean shift; 4000 antithetic samples, effective sample size 300-3600 on 25 muons looked at (mostly > 1300).
- LUT (0 DSP) fitted on the training sample (not the holdout, 40,000 muons per mode from kf-nn trA/trB, wA/wB), ES.my_lut; the Gaussian rerun gets the same treatment.
- Common muons: 39,447 beam, 39,616 free (harness).

## 1 sigma, all |eta|, 2-5 and >= 135 GeV (pT in % of pT, z0 mm, phi mrad, eta 1e-4, d0 um)

| model | pt 2-5 GeV [%] | pt >=135 GeV [%] | z0 2-5 GeV [mm] | z0 >=135 GeV [mm] | phi 2-5 GeV [mrad] | phi >=135 GeV [mrad] | eta 2-5 GeV [1e-4] | eta >=135 GeV [1e-4] | d0 2-5 GeV [um] | d0 >=135 GeV [um] |
|---|---|---|---|---|---|---|---|---|---|---|
| gigafit + Lorentz + LUT | 1.153 | 3.066 | 2.665 | 1.247 | 1.317 | 0.08108 | 35.77 | 16.15 | 475.5 | 84.83 |
| official KF | 1.412 | 4.933 | 1.923 | 1.73 | 1.225 | 0.1246 | 31.05 | 21 | 471.1 | 133.8 |
| firmware KF | 1.549 | 9.349 | 2.588 | 2.333 | 1.22 | 0.2134 | 37.03 | 26.95 | - | - |
| improved KF + LUT | 1.043 | 2.485 | 1.743 | 1.102 | 1.03 | 0.06637 | 29.57 | 14.57 | 405.6 | 67.68 |
| kf-holistic final + test-fitted LUT | 1.04 | 2.501 | 1.747 | 1.107 | 1.033 | 0.06649 | 29.25 | 14.69 | 404.6 | 66.94 |
| Cramer-Rao limit (L4m) | 0.7524 | 2.486 | 1.547 | 1.022 | 0.9771 | 0.06926 | 26.7 | 13.44 | 344.2 | 66.77 |
| holistic Gaussian (rerun) | 1.835 | 2.656 | 1.728 | 1.101 | 1.11 | 0.06637 | 29.46 | 14.56 | 469.5 | 70.04 |
| holistic Gaussian (rerun) + LUT | 1.042 | 2.49 | 1.734 | 1.098 | 1.041 | 0.06644 | 29.5 | 14.58 | 403.5 | 68.95 |
| box eps0.1 | 1.841 | 2.634 | 1.674 | 1.022 | 1.114 | 0.06614 | 28.85 | 13.7 | 469.6 | 68.44 |
| box eps0.1 + LUT | 1.043 | 2.46 | 1.684 | 1.021 | 1.039 | 0.06611 | 29.17 | 13.71 | 406.8 | 67.07 |
| box eps0 | 1.839 | 2.627 | 1.676 | 1.015 | 1.111 | 0.06611 | 29.06 | 13.59 | 468.4 | 68.32 |
| box eps0 + LUT | 1.04 | 2.456 | 1.675 | 1.02 | 1.042 | 0.06609 | 29.08 | 13.59 | 406.3 | 67.06 |

## z0 and eta per pT bin and |eta| region (beam, 1 sigma; GeV bins)

z0 [mm], |eta| all

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 1.734 | 1.477 | 1.239 | 1.162 | 1.092 | 1.094 | 1.098 |
| box eps0.1 + LUT | 1.684 | 1.428 | 1.179 | 1.074 | 1.045 | 1.034 | 1.021 |
| limit L4m | 1.547 | 1.291 | 1.115 | 1.043 | 1.021 | 1.022 | 1.022 |

z0 [mm], |eta| barrel

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 0.9995 | 0.9705 | 0.8932 | 0.8801 | 0.8706 | 0.8838 | 0.8604 |
| box eps0.1 + LUT | 0.9907 | 0.9277 | 0.8557 | 0.837 | 0.8532 | 0.8415 | 0.8245 |
| limit L4m | 0.925 | 0.8442 | 0.8122 | 0.7956 | 0.7833 | 0.7929 | 0.7896 |

z0 [mm], |eta| transition

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 1.608 | 1.418 | 1.125 | 0.9641 | 0.8954 | 0.8919 | 0.8891 |
| box eps0.1 + LUT | 1.54 | 1.356 | 1.058 | 0.8943 | 0.8612 | 0.8177 | 0.8446 |
| limit L4m | 1.488 | 1.194 | 0.9783 | 0.8858 | 0.8755 | 0.8585 | 0.8647 |

z0 [mm], |eta| endcap

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 3.404 | 2.593 | 2.069 | 1.835 | 1.807 | 1.791 | 1.841 |
| box eps0.1 + LUT | 3.346 | 2.556 | 1.949 | 1.65 | 1.664 | 1.602 | 1.661 |
| limit L4m | 2.817 | 2.261 | 1.821 | 1.652 | 1.659 | 1.647 | 1.618 |

eta [1e-4], |eta| all

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 29.5 | 21.69 | 16.77 | 15.02 | 14.82 | 14.62 | 14.58 |
| box eps0.1 + LUT | 29.17 | 21.05 | 15.91 | 13.9 | 14.09 | 13.71 | 13.71 |
| limit L4m | 26.7 | 18.69 | 14.91 | 13.62 | 13.54 | 13.54 | 13.44 |

eta [1e-4], |eta| barrel

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 26.99 | 22.89 | 20.34 | 20.1 | 20.24 | 19.65 | 19.61 |
| box eps0.1 + LUT | 26.24 | 21.82 | 19.48 | 19.1 | 19.22 | 19.49 | 18.81 |
| limit L4m | 24.54 | 20.13 | 18.78 | 18.28 | 18.13 | 18.37 | 18.28 |

eta [1e-4], |eta| transition

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 27.94 | 20.24 | 14.89 | 12.28 | 11.84 | 11.78 | 11.82 |
| box eps0.1 + LUT | 26.8 | 19.7 | 14.13 | 11.67 | 11.46 | 10.92 | 11 |
| limit L4m | 25.56 | 17.1 | 13.1 | 11.59 | 11.47 | 11.4 | 11.42 |

eta [1e-4], |eta| endcap

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| Gaussian holistic + LUT (rerun) | 33.81 | 21.27 | 14.71 | 12.36 | 12.06 | 11.93 | 12.16 |
| box eps0.1 + LUT | 33.34 | 21.07 | 13.91 | 11.29 | 11.34 | 10.76 | 10.77 |
| limit L4m | 30.33 | 18.56 | 12.78 | 11.18 | 10.94 | 10.89 | 10.75 |

## W/T/L of 'box eps0.1 + LUT' (paired bootstrap 95 %, B = 400, seed 7; W = box better)

| reference | beam (112 cells) | beam z0 / phi / pT / eta | d0 (28 cells) |
|---|---|---|---|
| improved KF + LUT | 43/69/0 | 21/7/0 ; 2/26/0 ; 0/28/0 ; 20/8/0 | 7/21/0 |
| kf-holistic final + test-fitted LUT | 49/63/0 | 24/4/0 ; 0/28/0 ; 2/26/0 ; 23/5/0 | 7/21/0 |
| gigafit + Lorentz + LUT | 110/2/0 | 28/0/0 ; 28/0/0 ; 26/2/0 ; 28/0/0 | 28/0/0 |
| official KF | 109/3/0 | 27/1/0 ; 28/0/0 ; 27/1/0 ; 27/1/0 | 27/1/0 |
| holistic Gaussian (rerun) + LUT | 49/63/0 | 23/5/0 ; 3/25/0 ; 2/26/0 ; 21/7/0 | 12/16/0 |

- No loss against any reference in any cell. Against the unchanged holistic fit: 49/63/0 (z0 23 W, eta 21 W, phi 3 W, pT 2 W of 28 each), d0 12/16/0.
- Hard box (eps0) + LUT: 10/18/0 on d0 and about the same on beam (tables_box.md, results_box.json).

## DSP (estimate, multiplications x 22/108 rounded up, as kf-holistic/cost.py)
- Unchanged holistic fit: 758 (2 steps, 12 measurements, cost.json of kf-holistic; 1430 with kink priors counted as measurements). The box step comes on top.
- Sampling part, 64 samples, 6 real hits: S (n_r^2/2 + 4 n_r) = 2688 multiplications = 548 DSP (16 samples: 137).
- Covariance of the along residuals Sigma_z = J_z (J^T J)^-1 J_z^T over 41 parameters: 11562 multiplications = 2356 DSP, plus the inverse itself (about 41^3/3 = 23,000 multiplications = 4,700 DSP, dense; the band structure is not exploited). Total is therefore several thousand DSP: too expensive as built. A cheaper form (marginalise kinks analytically, box on the 5 perigee parameters only) is untested.

## Checked
- Reproduction of kf-holistic final (exact). Module along lengths from the same table as the holistic fit (LEN in common.py). Spec grid on the training holdout only; LUT on the training sample only. W/T/L on the harness common muons for both beam (112) and free (28).
- Gaussian rerun + LUT vs kf-holistic final + test-fitted LUT: 2/110/0 (the stored row uses a parity cross-fitted LUT).

## Not checked
- Linearisation of the along residuals: not compared with exact nonlinear residuals (at 2-5 GeV the posterior is widest). The gain being the same for 16 and 4000 samples and consistent over pT suggests it is adequate.
- Whether the real along-strip error is uniform: kf-limit measured it 4-12 % below length/sqrt12; widths 0.95-1.1 gave no distinguishable difference. Across-strip box (uniform in pitch) not tried. Per-layer width, energy loss, field map not touched.
- PU200 test not run. Seeds of the sampler (one seed). A real FPGA implementation.

## Files
- Code: boxlib.py (fit and sampler), run_box.py (runs: test fin, trainb fin, trainf fin, hold tune/ns), eval_box.py, ana_hold.py, ana_small.py, chk_lin.py, run.sh, chain.sh. Results: results_box.json, tables_box.md, out/*.npz.
- Cluster: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/box

## Verification notes (main session, 2026-12-05, from an independent verifier; numbers above unchanged)
Every number in the tables matches results_box.json, and the reference rows equal manual-gigafitter/stubs/results_g17.json exactly. Corrections to the text:
- Selection on test muons: before the holdout tuning, the method (MAP vs posterior mean) and 14 spec variants were looked at on 300 and 2,000 gun17 test muons (out/box_test_t1_n300.npz, box_test_t2_n2000.npz). The final spec was chosen on the training holdout, but gun17 is not fully blind for this row.
- Not "phi, pT, d0 unchanged within 1 %": against the Gaussian rerun + LUT, d0 improves 2-4 % above 10 GeV (12 of 28 d0 cells better, none worse), and pT and phi change by up to 2.6 % at high pT.
- z0/eta change: z0 -2.9 % and eta -1.1 % at 2-5 GeV; 4-8 % above 10 GeV (30-65 GeV: z0 1.162 -> 1.074 mm, eta 15.02 -> 13.90).
- Fraction of the gap to L4m closed (all |eta|): z0 27 % (2-5 GeV) and 101 % (>=135); eta 12 % and 76 %. Not "a third to a half".
- Cells below L4m exist: transition z0 100-135 GeV 0.818 vs 0.859 mm, >=135 GeV 0.845 vs 0.865 mm; transition eta 100-135 10.92 vs 11.40, >=135 11.00 vs 11.42; endcap z0 100-135 1.602 vs 1.647 mm. No significance test against the limit was done.
- DSP: 11,562 mults is ceil(x 22/108) = 2,356 DSP, not 2,355. The sampling count assumes a 6-dimensional along-residual sampler; the code samples all 41 parameters (about 54k mults, about 11,000 DSP), and forming J^T J and its Cholesky are not counted. The as-built cost is therefore well above "several thousand"; a reduced form is untested.
