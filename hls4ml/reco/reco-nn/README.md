# reco-nn: small nets on top of the robust class-error fit, with per-hit characteristics

Question: do per-hit characteristics (width parity, class sigma, module type, number of candidate clusters, incidence angle, normalised residuals, chi2 contributions) let a small net beat the best reco fit, and by how much?

Result: no practical gain. Best case about 2 to 4 % in 1 sigma for d0, phi, pT (z0 about 1 to 2 %), which is 2 to 3 bootstrap standard deviations (0.5 to 1.2 %) and comes from replacing the LUT by a net on the fit outputs alone, not from the hit characteristics. Per-hit inputs raise the hold-out loss (overfitting: 43.7k distinct training tracks). The hit characteristics help only pT (about 2 % vs nets with residuals only) and z0 (about 1.5 %). The fit stays within 1.02 to 1.10 of the Cramer-Rao limit; the nets recover a small part of that gap.

## Setup
- Base fit: hit-model refit `cls+fpga`, R2 chosen (reproduced exactly, max diff 0 on 300 tracks and checked for all test rows through the same code). Refit also stores per hit: whitened residuals (3 axes), dropped flag, chosen cluster (`fitfeat.py`, 12 slots).
- Train: 300,000 rows of train_disp (0 failed fits; 43,658 distinct tracks, so each cluster set appears about 7 times), hold: hold_disp 4,850, test: the 12,126 muon tracks (assert: truth identical to best_vs_sim_reco.npz, same order; 0 failed fits on test; z0 on prompt copies, others displaced).
- Target: the error of the fit (evaluate.py units); net predicts it, Gaussian NLL, AdamW, one-cycle, 3 lr x 3 seeds, 40k steps, batch 512, best hold step; lr chosen by hold NLL; report mean of the 3 per-seed 1 sigma. z0 trains on un-mirrored rows. Inputs robust-scaled, clipped.
- Input sets: `fit` (14: fit params, predicted sigmas, log chi2, ndf, nhit, dropped), `fit+sum` (+15 per-track summaries of hit classes/parity/ambiguity/chi2), `fit+res` (+ per-hit residuals, ablation without new features, 74), `fit+feat` (+ per-hit characteristics, 170), `all` (230). Upper-sensor parity only where the stub bend is exact (FPGA view).
- Sizes 8x8, 16x16, 32x32, 256x128 (ceiling). DSP = MACs x 22 / 108 (inputs counted as all columns of the set).
- Fixed point: ap_fixed 18/18/20 as fpga-config/train.py forward_fx, integer bits calibrated on hold-out, for 8x8, 16x16, 32x32.

## Main table (all tracks; 1 sigma; d0, z0 um; phi mrad; pT %, pT_est/pT_true - 1; eta 1e-4; ratio to fit + LUT in brackets)
| | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|
| fit + LUT (class errors, FPGA view) | 94.85 | 1435 | 0.430 | 2.298 | 19.19 |
| fit, no LUT | 102.1 | 1425 | 0.476 | 2.826 | 19.11 |
| Cramer-Rao new (class errors + scattering) | 92.98 | 1306 | 0.375 | 2.216 | 17.35 |
| 16x16 fit-only, 105 DSP | 92.42 (0.974) | 1422 (0.991) | 0.417 (0.969) | 2.240 (0.974) | 19.16 (0.998) |
| 16x16 all inputs, 809 DSP | 96.21 (1.014) | 1404 (0.978) | 0.432 (1.005) | 2.268 (0.987) | 19.10 (0.995) |
| 8x8 fit-only, 40 DSP | 93.35 (0.984) | 1424 (0.992) | 0.425 (0.989) | 2.318 (1.009) | 19.13 (0.997) |
| 256x128 all, ceiling | 96.25 (1.015) | 1416 (0.986) | 0.435 (1.011) | 2.273 (0.989) | 19.09 (0.995) |

Fixed point equals float within 0.5 % for every net checked. Full tables (all sizes and sets, groups, bootstrap, NLL, cost): `tables.md`, `results.json`, `analysis.json`.

## Not verified / caveats
- Bootstrap sd of a ratio is 0.4 to 1.2 % per target, so gains below about 2 % are not resolved; test tracks were not used for any choice except the table reading (lr and step chosen on hold).
- Displaced training copies re-propagate hits but keep the original cluster's parity/class; test uses the same convention.
- No synthesis; DSP is the fpga-config formula. `size_scan.png` DSP labels are those of the full-input net.
- Prompt-beam variant and ttbar were not retrained.
- The alignment printout "max |stated fit+LUT - best_vs_sim_reco|" in eval_nn.py is dominated by LUT table size (48k vs 200k rows, one pT outlier); truth arrays are identical.

## Files
Code: `fitfeat.py` (refit + per-hit quantities), `build.py` (datasets), `train_nn.py`, `eval_nn.py`, `analysis.py`, `plots.py`, `run.sh`, `go.sh`, `train_all.sh`. Results: `results.json`, `analysis.json`, `tables.md`, `test_errors.npz` (per-track test errors of every net as 3-seed ensemble, fit, fit+LUT, stated+LUT, truth; fixed-point variants with `|fixed`), `figs/gain_vs_pt.png`, `figs/size_scan.png`, `figs/res_vs_pt.png`, `cols.json`, logs. Cluster only (large): `feat/`, `ds/`, `runs/` (weights, per-net predictions), `runs_v1/`.
