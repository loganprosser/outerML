# Kalman filters on the gigafitter's reco hits (kf-reco)

Study C, 2026-12-02. Same tracks, hits and cell definition as `../evaluate_seeds.py`; per-track errors on the cluster in `$O/hls4ml/manual-gigafitter/kf-reco/out/` (`test_prompt.npz`, `test_disp.npz`, `train_disp.npz`, `lut.json`).
Files: `kfr.py` (filters), `rows.py`, `run_kf.py`, `evaluate_kf.py` (-> `kf_reco.json`), `theorem.py` (-> `theorem_*.json`), `checks.py` (-> `checks.json`), `cost_kf.py` (-> `cost_kf.json`), `make_tables.py`; revision files `shift_check.py`, `evaluate_prompt.py`, `theorem_prior.py` (-> `shift_check.json`, `evaluate_prompt.json`, `theorem_prior.json`); `run.sh`, `sync.sh`, `pull.sh`, `rssh.sh` as in `../`.

## Verifier problems and what was done (revision 2026-12-02)

| # | severity | problem | what I did | result |
|---|---|---|---|---|
| 1 | high | DSP of KF (sparse stub form) set against the gigafit's 392 (lin.py form); report said the gigafit's helix evaluation was not counted | Recounted: filters as run in cost.py's 3D-hit form (179 mults per hit, dense H and R); gigafit by cost.py's GN counting and by lin.py's counting; `cost_kf.py`, `cost_kf.json`, DSP section, headline column | Verifier right. I2 381 DSP, I1 191, O5 351, O4 275 vs gigafit 243 (cost.py), 343 (lin.py, 5.203 hits), 392 (lin.py, 6 hits). The KF is not cheaper. The old 237 / 119 / 199 / 141 are withdrawn except as labelled stub-form numbers |
| 2 | medium | 'up to 10 % worse' understated | Recomputed from `kf_reco.json` | Verifier right: largest cell 1.190 (d0, endcap, 65-100 GeV); per region all pT: barrel 0.0 to 2.4 %, transition 5.0 to 10.0 %, endcap 3.5 to 12.6 %. Text fixed |
| 3 | medium | 'same weights' for I2 | Reworded | Verifier right: process noise changes the weights; with it the per-track estimates differ by 3.3 to 4.1 fit sigma (p99, d0, phi, pT); only the per-cell 1 sigma is tied (6/94/0) |
| 4 | medium | 2S-disk shift added after looking at test tracks, not validated on hold | Ran O5 with and without the shift on hold_disp (4,850 tracks) and test_disp (`shift_check.py`) | Shift helps on tracks not used before: hold_disp phi 1.143 to 0.733 mrad, pT 6.68 to 3.88 % of pT. Rows are labelled test-informed in that one choice |
| 5 | medium | 4-parameter mode only on test_disp; prompt table had no cells or W/T/L; d0 mislabelled | Ran O4, O4s (and O5) on test_prompt, 80 cells (z0, phi, pT, eta), bootstrap B = 2000 vs plain, z0 also vs NN2 and deck (`evaluate_prompt.py`); d0 excluded and labelled as the true-d0 spread; test_disp O4 row removed from the headline | O4 vs plain 32 W / 27 T / 21 L of 80 cells (phi 17/3/0, pT 15/5/0, z0 0/8/12, eta 0/11/9); the phi and pT gain is the d0 = 0 constraint. Not done: a d0-constrained plain fit, NN references for phi, pT, eta (no per-track NN errors on prompt tracks), LUT for O4 |
| 6 | medium | theorem agreement only at prior x100 | Ran prior x1, x10, x100, x1000 (30, 50, 100 steps) on all 12,097 ok tracks (`theorem_prior.py`) | Verifier right: best at x100; x1 differs by the prior's information (0.3 to 0.5 %), x1000 by 6.5e-4 to 2.8e-3 (p99) and does not improve with more steps. Condition stated next to the result. Cause (float64 conditioning) not isolated |

## What was done

- Test tracks: 12,126 on `test_disp` (d0, phi, pT, eta cells) and 12,126 on `test_prompt` (z0 cells), exactly as `evaluate_seeds.py` (z0 on prompt, the others displaced). 100 cells = 5 parameters x 4 |eta| regions (all, barrel, transition, endcap) x 5 pT groups. Every compared row is on these tracks; all rows have 0 non-finite errors.
- 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth). Units: d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4. W/T/L = better / tie / worse from the paired bootstrap (95 % interval of the 1 sigma difference, 2000 resamples, `evaluate.boot`, same code as `evaluate_seeds.wtl`). W = the Kalman row is better than the reference.
- Hits: `data/*.npz` of manual-gigafitter (lower sensor, CMSSW error matrix, Lorentz-corrected, no bend), 5.20 hits per track. Float64 torch, state = perigee (kappa, phi0, d, z0, tanl) as `gf.py`, same error / sigma conversions (`gf.errors`, `gf.sigmas`).
- Seed: `gf.seed` (FastFit-type: Kasa circle + z line, lin.py seed), NOT the inner-hit / tracklet seed of TMTT (not done). A weak prior (sd: kappa 0.1 cm^-1, phi0 0.1 rad, d 1 cm, z0 10 cm, tanl 1) is centred on the seed. Both are linearisation points; the second pass is linearised at the first pass's output.
- Rows (each with and without LUT):

| row | model | process noise | order | d0 | linearisations |
|---|---|---|---|---|---|
| O5 | official: residuals r dphi and dz at the hit's radius, variances v_rphi = e_phi^T C e_phi and v_z = C_zz - 2 s C_rz + s^2 C_rr (s = dz/dr of the helix) from the hit covariance, no phi-z correlation, no coupling of the radial error to phi(r); 2S-disk hits (|z| > 120 cm, long-axis sd > 0.5 cm): phi row = across-strip residual against the helix at the hit's own z (the official's radius shift) | none | inside-out | free (5 par) | 2 |
| O5s | O5 + official uncorrelated scattering term r^2 (0.00075 / pT)^2 added to v_rphi, pT from the seed | none | inside-out | free | 2 |
| O4, O4s | as O5, O5s | none | inside-out | d = 0 (pinned, sd 1e-9 cm, reference helix d = 0) | 2 |
| I1 | improved: full 3x3 hit error matrix (arc length of the hit eliminated, 2 components, covariance Q^T C Q) | Highland theta0^2 G G^T of the hit's radl after every hit (both angles, x/X0 = radl x path, pT from the reference helix) | outside-in, state at the innermost segment | free | 1 |
| I2 | as I1 | as I1 | as I1 | free | 2 |
| P (control, not asked) | the plain gigafit (fit 2) with the same LUT | | | | |

- Improved filter = K4c ingredients that need no stubs: exact error matrix, process noise, outside-in order (equal to a smoother). Not used: Lorentz and bend (not in this data), pre-kink and beam row (the pre-kink changes no estimate without the beam row; d0 is free and the test tracks are displaced up to 2 mm), RTS smoother (the outside-in pass ends on the innermost segment).
- LUT (kf-holistic recipe): median error per (sign of c) x (|eta| bins of 0.2, capped at 13) x (|c| octile), c and eta from the filter's own output; pT corrected multiplicatively. Fitted per row and parameter on all 1,397,056 `train_disp` tracks only (octile edges from them too), frozen, applied to the test tracks. Mirrored training copies are included (as the recipe; |eta| in the key).
- References on the same tracks: plain gigafit = `runs/0_*_16x16_lr0.003_s1` (my `gf.plain` reproduces them: max |diff| 2e-4 in the worst parameter, 1 sigma equal to 9 digits, `checks.json`); NN2 16x16 = `runs/2_*_16x16_lr0.003_s1..5` (one net = per-seed W/T/L averaged; also the mean prediction of the 5); deck Step 5 = `learn_vars._deck_errors()` (10 single nets, W/T/L averaged) and `evaluate.deck_step5()` (mean prediction of the 10), as `evaluate_seeds.py`.
- No neural network was trained, no job list is needed (0 jobs).

## Headline (1 sigma, all tracks, all |eta|, all pT)

| row | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] | DSP (cost.py counting, see DSP section) | W/T/L of 100 vs plain gigafit | vs NN2 (mean of 5 nets) |
|---|---|---|---|---|---|---|---|---|
| plain gigafit (fit 2) | 147.1 | 1.650 | 0.671 | 3.722 | 21.85 | 243 (392 by lin.py counting at 6 hits) | - | - |
| gigafit + NN2 16x16 (mean of 5 nets) | 124.2 | 1.586 | 0.5486 | 3.137 | 21.15 | 243 + nets (392 + nets by lin.py) | 54.8 of 100 better (README) | - |
| O5 official model, 5 par | 156.1 | 1.758 | 0.7124 | 3.914 | 22.78 | 351 | 0/54/46 | 0.0/22.8/77.2 |
| O5 + LUT | 147.6 | 1.757 | 0.6483 | 3.478 | 22.78 | 351 | 4/69/27 | 0.0/29.2/70.8 |
| I2 improved, 2 linearisations | 145.7 | 1.637 | 0.6642 | 3.736 | 21.81 | 381 | 6/94/0 | 0.0/46.6/53.4 |
| I2 + LUT | 137.0 | 1.639 | 0.6134 | 3.295 | 21.82 | 381 | 20/80/0 | 1.0/58.2/40.8 |
| plain gigafit + LUT (control) | 138.2 | 1.648 | 0.6174 | 3.290 | 21.85 | 243 | 13/87/0 | 0.8/56.0/43.2 |

- The improved filter ties the plain gigafit in 1 sigma per cell (6 W / 94 T / 0 L without LUT). This is an empirical result, not a property of the method: the process noise makes its weights differ from the plain fit's, and per track the estimates differ (theorem section, row with process noise: at the 99th percentile the estimate differs by 4.1 (d0), 3.3 (phi), 3.4 (pT) of the fit's predicted sigma, the predicted sigma by 2.4 to 3.2 relative for d0, phi, pT). Process noise gives no visible gain in 1 sigma per cell. The LUT alone gives the control row (13 W / 87 T / 0 L) and the improved filter + LUT gives 20 / 80 / 0 vs the plain fit, i.e. the filter's own gain over the control is small and was not tested directly (no I2+LUT vs plain+LUT bootstrap run).
- The official model O5 is worse than the plain fit in 1 sigma by up to 19 % per cell (largest: d0, endcap, 65-100 GeV, 1.190 times) and per region, all pT, by 0.0 to 2.4 % (barrel), 5.0 to 10.0 % (transition), 3.5 to 12.6 % (endcap) over the five parameters (46 cells L, 54 ties); the LUT removes part of the pT and phi bias (O5 + LUT 4 / 69 / 27).
- Neither Kalman row reaches gigafit + NN2 (best: I2 + LUT, 1.0 / 58.2 / 40.8 vs the mean NN2 net, i.e. 40.8 cells worse on average, 1.0 better).
- The 4-parameter official mode (d0 = 0) on `test_disp` is not a fair test (tracks displaced up to 2 mm, d0 pinned to 0; its d0 1 sigma 1375 um is the spread of the true d0, not a resolution; 76 L cells). The fair test is `test_prompt` (next section): d0 is excluded there for the same reason.
- DSP (multiply counts, no synthesis), ONE counting for all rows (revised after the verifier): improved filters as run (dense 2x5 H, correlated 2x2 R) in cost.py's 3D-hit form, 179 mults per hit per pass: I2 381 DSP, I1 191 DSP. Plain gigafit by cost.py's GN counting (88 + 11 per hit, 80 per solve) at the same 5.203 hits: 243 DSP; by lin.py's counting (150 per hit, 60 per solve): 343 DSP at 5.203 hits, 392 DSP at the 6 hits lin.json assumed. On every consistent counting the improved KF with 2 linearisations costs more than the gigafit (381 vs 243 or 343), not less. The earlier 237 / 119 DSP (sparse stub form, 111 mults per update) and the 199 / 141 DSP of the official rows were in a different form from the gigafit's 392 and must not be set side by side with it.

## 1 sigma tables


**1 sigma, all tracks (all |eta|, all pT)**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain gigafit (fit 2) | 147.1 | 1.65 | 0.671 | 3.722 | 21.85 |
| gigafit + NN2 16x16 (mean of 5 nets) | 124.2 | 1.586 | 0.5486 | 3.137 | 21.15 |
| gigafit + NN2 16x16, mean prediction of the 5 | 124.2 | 1.57 | 0.5424 | 3.102 | 21.08 |
| deck Step 5 (mean prediction of 10 nets) | 133.2 | 1.579 | 0.5771 | 3.177 | 21.12 |
| O5 official model, 5 par | 156.1 | 1.758 | 0.7124 | 3.914 | 22.78 |
| O5 official model, 5 par + LUT | 147.6 | 1.757 | 0.6483 | 3.478 | 22.78 |
| O5s = O5 + official scattering term | 154.7 | 1.76 | 0.7019 | 3.898 | 22.84 |
| O5s = O5 + official scattering term + LUT | 146.5 | 1.761 | 0.6404 | 3.494 | 22.84 |
| O4 official model, 4 par (d0 = 0) | 1375 | 1.77 | 5.06 | 39.91 | 32.69 |
| O4 official model, 4 par (d0 = 0) + LUT | 1009 | 1.765 | 3.768 | 27.34 | 32.75 |
| O4s = O4 + official scattering term | 1375 | 1.745 | 5.186 | 40.32 | 30.79 |
| O4s = O4 + official scattering term + LUT | 1007 | 1.739 | 3.877 | 27.71 | 30.85 |
| I1 improved, 1 linearisation | 149.1 | 1.682 | 0.6999 | 3.914 | 22.26 |
| I1 improved, 1 linearisation + LUT | 141.6 | 1.681 | 0.6342 | 3.461 | 22.26 |
| I2 improved, 2 linearisations | 145.7 | 1.637 | 0.6642 | 3.736 | 21.81 |
| I2 improved, 2 linearisations + LUT | 137 | 1.639 | 0.6134 | 3.295 | 21.82 |
| plain gigafit (fit 2) + LUT | 138.2 | 1.648 | 0.6174 | 3.29 | 21.85 |


**1 sigma, pT 0-30 GeV, all |eta|**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain gigafit (fit 2) | 308.3 | 2.616 | 1.675 | 3.7 | 24.73 |
| gigafit + NN2 16x16 (mean of 5 nets) | 253 | 2.561 | 1.376 | 2.951 | 24.22 |
| gigafit + NN2 16x16, mean prediction of the 5 | 250 | 2.559 | 1.361 | 2.899 | 23.95 |
| deck Step 5 (mean prediction of 10 nets) | 251 | 2.478 | 1.336 | 2.898 | 23.75 |
| O5 official model, 5 par | 321.4 | 2.712 | 1.796 | 3.909 | 25.23 |
| O5 official model, 5 par + LUT | 289.2 | 2.712 | 1.55 | 3.199 | 25.22 |
| O5s = O5 + official scattering term | 312.3 | 2.656 | 1.738 | 3.928 | 25.25 |
| O5s = O5 + official scattering term + LUT | 281.7 | 2.659 | 1.529 | 3.269 | 25.24 |
| O4 official model, 4 par (d0 = 0) | 1375 | 2.859 | 5.614 | 14.32 | 37.18 |
| O4 official model, 4 par (d0 = 0) + LUT | 1295 | 2.861 | 5.465 | 15.41 | 37.13 |
| O4s = O4 + official scattering term | 1375 | 2.723 | 5.924 | 15.07 | 32.47 |
| O4s = O4 + official scattering term + LUT | 1298 | 2.728 | 5.75 | 16.33 | 32.47 |
| I1 improved, 1 linearisation | 305.7 | 2.672 | 1.714 | 3.877 | 25.3 |
| I1 improved, 1 linearisation + LUT | 274.2 | 2.673 | 1.494 | 3.223 | 25.3 |
| I2 improved, 2 linearisations | 297.6 | 2.579 | 1.653 | 3.713 | 24.57 |
| I2 improved, 2 linearisations + LUT | 272 | 2.578 | 1.46 | 3.097 | 24.59 |
| plain gigafit (fit 2) + LUT | 277.2 | 2.614 | 1.484 | 3.112 | 24.75 |

**1 sigma, pT 30-65 GeV, all |eta|**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain gigafit (fit 2) | 131.9 | 1.851 | 0.5669 | 4.083 | 19.94 |
| gigafit + NN2 16x16 (mean of 5 nets) | 122 | 1.78 | 0.5107 | 3.578 | 19.61 |
| gigafit + NN2 16x16, mean prediction of the 5 | 121.6 | 1.766 | 0.5018 | 3.522 | 19.49 |
| deck Step 5 (mean prediction of 10 nets) | 125.4 | 1.791 | 0.5134 | 3.578 | 19.49 |
| O5 official model, 5 par | 144.4 | 2.01 | 0.6149 | 4.463 | 21.61 |
| O5 official model, 5 par + LUT | 138.1 | 2.01 | 0.5738 | 4.073 | 21.6 |
| O5s = O5 + official scattering term | 144.4 | 2.021 | 0.6127 | 4.461 | 21.65 |
| O5s = O5 + official scattering term + LUT | 138.6 | 2.024 | 0.5737 | 4.08 | 21.68 |
| O4 official model, 4 par (d0 = 0) | 1372 | 1.982 | 5.168 | 37.64 | 35.84 |
| O4 official model, 4 par (d0 = 0) + LUT | 1042 | 1.982 | 3.931 | 29.07 | 35.96 |
| O4s = O4 + official scattering term | 1372 | 1.972 | 5.237 | 38.43 | 34.61 |
| O4s = O4 + official scattering term + LUT | 1039 | 1.977 | 3.975 | 29.8 | 34.68 |
| I1 improved, 1 linearisation | 136.4 | 1.901 | 0.6024 | 4.41 | 20.81 |
| I1 improved, 1 linearisation + LUT | 133.2 | 1.901 | 0.5661 | 4.175 | 20.79 |
| I2 improved, 2 linearisations | 130.9 | 1.856 | 0.5643 | 4.13 | 20.02 |
| I2 improved, 2 linearisations + LUT | 127.9 | 1.857 | 0.5363 | 3.859 | 20.01 |
| plain gigafit (fit 2) + LUT | 128.9 | 1.849 | 0.5396 | 3.824 | 19.94 |

**1 sigma, pT 65-100 GeV, all |eta|**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain gigafit (fit 2) | 79.44 | 1.189 | 0.2965 | 3.248 | 19.54 |
| gigafit + NN2 16x16 (mean of 5 nets) | 73.43 | 1.17 | 0.2743 | 2.898 | 18.69 |
| gigafit + NN2 16x16, mean prediction of the 5 | 73.15 | 1.158 | 0.2675 | 2.865 | 18.45 |
| deck Step 5 (mean prediction of 10 nets) | 79.54 | 1.156 | 0.2863 | 2.92 | 18.52 |
| O5 official model, 5 par | 84.49 | 1.292 | 0.311 | 3.408 | 20.88 |
| O5 official model, 5 par + LUT | 85.36 | 1.291 | 0.3141 | 3.219 | 20.87 |
| O5s = O5 + official scattering term | 84.26 | 1.292 | 0.3119 | 3.417 | 20.85 |
| O5s = O5 + official scattering term + LUT | 84.82 | 1.291 | 0.3141 | 3.222 | 20.89 |
| O4 official model, 4 par (d0 = 0) | 1354 | 1.259 | 4.614 | 60.41 | 32.59 |
| O4 official model, 4 par (d0 = 0) + LUT | 802.2 | 1.249 | 2.639 | 31.26 | 32.83 |
| O4s = O4 + official scattering term | 1354 | 1.258 | 4.637 | 60.86 | 32.11 |
| O4s = O4 + official scattering term + LUT | 800.3 | 1.251 | 2.641 | 31.1 | 32.23 |
| I1 improved, 1 linearisation | 78.35 | 1.226 | 0.3014 | 3.426 | 19.77 |
| I1 improved, 1 linearisation + LUT | 79.23 | 1.226 | 0.3017 | 3.116 | 19.77 |
| I2 improved, 2 linearisations | 79.63 | 1.193 | 0.2938 | 3.23 | 19.58 |
| I2 improved, 2 linearisations + LUT | 78.14 | 1.193 | 0.2907 | 3.014 | 19.58 |
| plain gigafit (fit 2) + LUT | 77.71 | 1.189 | 0.2922 | 2.998 | 19.55 |

**1 sigma, pT 100-135 GeV, all |eta|**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain gigafit (fit 2) | 64.28 | 1.038 | 0.2235 | 3.375 | 21.71 |
| gigafit + NN2 16x16 (mean of 5 nets) | 57.07 | 0.997 | 0.1961 | 2.969 | 20.67 |
| gigafit + NN2 16x16, mean prediction of the 5 | 57.17 | 0.9979 | 0.1916 | 2.999 | 20.79 |
| deck Step 5 (mean prediction of 10 nets) | 62.94 | 1.013 | 0.2117 | 3.227 | 20.89 |
| O5 official model, 5 par | 68.57 | 1.087 | 0.2389 | 3.438 | 22.87 |
| O5 official model, 5 par + LUT | 67.16 | 1.084 | 0.2319 | 3.31 | 22.82 |
| O5s = O5 + official scattering term | 68.57 | 1.09 | 0.2396 | 3.461 | 22.87 |
| O5s = O5 + official scattering term + LUT | 67.4 | 1.088 | 0.2335 | 3.294 | 22.88 |
| O4 official model, 4 par (d0 = 0) | 1359 | 1.079 | 4.441 | 103.2 | 25.64 |
| O4 official model, 4 par (d0 = 0) + LUT | 652.3 | 1.08 | 2.034 | 32.24 | 25.69 |
| O4s = O4 + official scattering term | 1359 | 1.079 | 4.465 | 103.7 | 25.6 |
| O4s = O4 + official scattering term + LUT | 650.8 | 1.081 | 2.032 | 32.4 | 25.69 |
| I1 improved, 1 linearisation | 64.02 | 1.057 | 0.2261 | 3.408 | 21.77 |
| I1 improved, 1 linearisation + LUT | 63.76 | 1.057 | 0.225 | 3.406 | 21.78 |
| I2 improved, 2 linearisations | 64.16 | 1.04 | 0.223 | 3.369 | 21.64 |
| I2 improved, 2 linearisations + LUT | 63.8 | 1.039 | 0.2243 | 3.327 | 21.69 |
| plain gigafit (fit 2) + LUT | 64.15 | 1.038 | 0.2242 | 3.335 | 21.71 |

**1 sigma, pT >=135 GeV, all |eta|**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain gigafit (fit 2) | 52.2 | 0.9157 | 0.1701 | 3.378 | 21.7 |
| gigafit + NN2 16x16 (mean of 5 nets) | 47.77 | 0.8866 | 0.1566 | 3.178 | 21.45 |
| gigafit + NN2 16x16, mean prediction of the 5 | 47.41 | 0.8848 | 0.1586 | 3.149 | 21.39 |
| deck Step 5 (mean prediction of 10 nets) | 52.31 | 0.911 | 0.1654 | 3.257 | 21.51 |
| O5 official model, 5 par | 52.87 | 0.9416 | 0.172 | 3.39 | 22.44 |
| O5 official model, 5 par + LUT | 52.93 | 0.9416 | 0.1704 | 3.351 | 22.43 |
| O5s = O5 + official scattering term | 52.98 | 0.9416 | 0.173 | 3.399 | 22.39 |
| O5s = O5 + official scattering term + LUT | 53.48 | 0.9397 | 0.171 | 3.363 | 22.39 |
| O4 official model, 4 par (d0 = 0) | 1425 | 0.9414 | 4.628 | 192.8 | 22.4 |
| O4 official model, 4 par (d0 = 0) + LUT | 839.2 | 0.9425 | 2.671 | 71.07 | 22.4 |
| O4s = O4 + official scattering term | 1425 | 0.9414 | 4.665 | 192.9 | 22.4 |
| O4s = O4 + official scattering term + LUT | 831 | 0.9421 | 2.68 | 71.15 | 22.39 |
| I1 improved, 1 linearisation | 52.37 | 0.9211 | 0.1697 | 3.353 | 21.99 |
| I1 improved, 1 linearisation + LUT | 52.84 | 0.9213 | 0.1709 | 3.383 | 22 |
| I2 improved, 2 linearisations | 52.33 | 0.9139 | 0.1701 | 3.372 | 21.74 |
| I2 improved, 2 linearisations + LUT | 52.83 | 0.9139 | 0.1696 | 3.388 | 21.74 |
| plain gigafit (fit 2) + LUT | 52.74 | 0.9157 | 0.1695 | 3.39 | 21.7 |



## W/T/L

**W/T/L of 100 cells (better / tie / worse), paired bootstrap B = 2000; nets: mean over the net's seeds**

| filter row | vs plain gigafit | vs NN2 16x16 (5 nets, mean) | vs NN2 mean prediction | vs deck Step 5 (10 nets, mean) | vs deck mean prediction |
|---|---|---|---|---|---|
| O5 official model, 5 par | 0/54/46 | 0.0/22.8/77.2 | 0/23/77 | 0.1/40.9/59.0 | 0/37/63 |
| O5 official model, 5 par + LUT | 4/69/27 | 0.0/29.2/70.8 | 0/29/71 | 0.0/48.4/51.6 | 0/44/56 |
| O5s = O5 + official scattering term | 0/59/41 | 0.0/24.0/76.0 | 0/23/77 | 0.1/41.7/58.2 | 0/37/63 |
| O5s = O5 + official scattering term + LUT | 3/71/26 | 0.0/30.2/69.8 | 0/28/72 | 0.1/48.9/51.0 | 0/44/56 |
| O4 official model, 4 par (d0 = 0) | 0/24/76 | 0.0/18.4/81.6 | 0/18/82 | 0.0/19.2/80.8 | 0/19/81 |
| O4 official model, 4 par (d0 = 0) + LUT | 0/24/76 | 0.0/18.2/81.8 | 0/18/82 | 0.0/19.8/80.2 | 0/19/81 |
| O4s = O4 + official scattering term | 0/25/75 | 0.0/18.4/81.6 | 0/18/82 | 0.0/20.0/80.0 | 0/19/81 |
| O4s = O4 + official scattering term + LUT | 0/25/75 | 0.0/18.4/81.6 | 0/18/82 | 0.0/19.6/80.4 | 0/19/81 |
| I1 improved, 1 linearisation | 0/77/23 | 0.0/32.6/67.4 | 0/27/73 | 0.4/54.0/45.6 | 0/47/53 |
| I1 improved, 1 linearisation + LUT | 7/86/7 | 0.0/43.6/56.4 | 0/34/66 | 0.4/61.2/38.4 | 0/54/46 |
| I2 improved, 2 linearisations | 6/94/0 | 0.0/46.6/53.4 | 0/40/60 | 0.5/67.1/32.4 | 0/55/45 |
| I2 improved, 2 linearisations + LUT | 20/80/0 | 1.0/58.2/40.8 | 1/50/49 | 1.2/77.6/21.2 | 0/67/33 |
| plain gigafit (fit 2) + LUT | 13/87/0 | 0.8/56.0/43.2 | 1/46/53 | 1.2/74.2/24.6 | 0/63/37 |

**W/T/L per parameter (20 cells each) vs the plain gigafit; vs gigafit + NN2 (mean over 5 nets)**

| filter row | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| O5 official model, 5 par vs plain | 0/11/9 | 0/10/10 | 0/11/9 | 0/12/8 | 0/10/10 |
| O5 official model, 5 par vs NN2 | 0.0/4.2/15.8 | 0.0/5.0/15.0 | 0.0/4.0/16.0 | 0.0/4.4/15.6 | 0.0/5.2/14.8 |
| O5 official model, 5 par + LUT vs plain | 1/15/4 | 0/10/10 | 1/18/1 | 2/16/2 | 0/10/10 |
| O5 official model, 5 par + LUT vs NN2 | 0.0/5.2/14.8 | 0.0/5.0/15.0 | 0.0/6.2/13.8 | 0.0/7.6/12.4 | 0.0/5.2/14.8 |
| O5s = O5 + official scattering term vs plain | 0/13/7 | 0/10/10 | 0/12/8 | 0/12/8 | 0/12/8 |
| O5s = O5 + official scattering term vs NN2 | 0.0/4.0/16.0 | 0.0/5.4/14.6 | 0.0/4.0/16.0 | 0.0/4.2/15.8 | 0.0/6.4/13.6 |
| O5s = O5 + official scattering term + LUT vs plain | 1/14/5 | 0/11/9 | 1/18/1 | 1/17/2 | 0/11/9 |
| O5s = O5 + official scattering term + LUT vs NN2 | 0.0/5.2/14.8 | 0.0/5.4/14.6 | 0.0/6.2/13.8 | 0.0/7.0/13.0 | 0.0/6.4/13.6 |
| O4 official model, 4 par (d0 = 0) vs plain | 0/3/17 | 0/8/12 | 0/3/17 | 0/3/17 | 0/7/13 |
| O4 official model, 4 par (d0 = 0) vs NN2 | 0.0/3.0/17.0 | 0.0/5.2/14.8 | 0.0/3.0/17.0 | 0.0/3.0/17.0 | 0.0/4.2/15.8 |
| O4 official model, 4 par (d0 = 0) + LUT vs plain | 0/3/17 | 0/8/12 | 0/3/17 | 0/3/17 | 0/7/13 |
| O4 official model, 4 par (d0 = 0) + LUT vs NN2 | 0.0/3.0/17.0 | 0.0/5.2/14.8 | 0.0/3.0/17.0 | 0.0/3.0/17.0 | 0.0/4.0/16.0 |
| O4s = O4 + official scattering term vs plain | 0/3/17 | 0/9/11 | 0/3/17 | 0/3/17 | 0/7/13 |
| O4s = O4 + official scattering term vs NN2 | 0.0/3.0/17.0 | 0.0/5.2/14.8 | 0.0/3.0/17.0 | 0.0/3.0/17.0 | 0.0/4.2/15.8 |
| O4s = O4 + official scattering term + LUT vs plain | 0/3/17 | 0/9/11 | 0/3/17 | 0/3/17 | 0/7/13 |
| O4s = O4 + official scattering term + LUT vs NN2 | 0.0/3.0/17.0 | 0.0/5.2/14.8 | 0.0/3.0/17.0 | 0.0/3.0/17.0 | 0.0/4.2/15.8 |
| I1 improved, 1 linearisation vs plain | 0/15/5 | 0/17/3 | 0/15/5 | 0/13/7 | 0/17/3 |
| I1 improved, 1 linearisation vs NN2 | 0.0/5.0/15.0 | 0.0/10.4/9.6 | 0.0/4.4/15.6 | 0.0/4.2/15.8 | 0.0/8.6/11.4 |
| I1 improved, 1 linearisation + LUT vs plain | 3/16/1 | 0/17/3 | 2/18/0 | 2/18/0 | 0/17/3 |
| I1 improved, 1 linearisation + LUT vs NN2 | 0.0/7.6/12.4 | 0.0/10.6/9.4 | 0.0/9.0/11.0 | 0.0/8.0/12.0 | 0.0/8.4/11.6 |
| I2 improved, 2 linearisations vs plain | 1/19/0 | 2/18/0 | 2/18/0 | 0/20/0 | 1/19/0 |
| I2 improved, 2 linearisations vs NN2 | 0.0/5.8/14.2 | 0.0/14.4/5.6 | 0.0/6.0/14.0 | 0.0/8.0/12.0 | 0.0/12.4/7.6 |
| I2 improved, 2 linearisations + LUT vs plain | 5/15/0 | 2/18/0 | 7/13/0 | 5/15/0 | 1/19/0 |
| I2 improved, 2 linearisations + LUT vs NN2 | 1.0/7.6/11.4 | 0.0/14.8/5.2 | 0.0/10.8/9.2 | 0.0/12.4/7.6 | 0.0/12.6/7.4 |
| plain gigafit (fit 2) + LUT vs plain | 3/17/0 | 0/20/0 | 5/15/0 | 5/15/0 | 0/20/0 |
| plain gigafit (fit 2) + LUT vs NN2 | 0.8/7.8/11.4 | 0.0/13.2/6.8 | 0.0/10.2/9.8 | 0.0/12.4/7.6 | 0.0/12.4/7.6 |


**non-finite KF errors per row (tracks, of 12,126 per set)**: O5: d0 0,z0 0,phi 0,pt 0,eta 0; P+LUT: d0 0,z0 0,phi 0,pt 0,eta 0



## DSP

Multiply counts (no synthesis), DSP = ceil(mults x 22 / 108), 5.203 hits per track (test sets), 2 linearisations counted as 2 full passes, +5 per track.

| filter or fit | counting | mults per track | DSP |
|---|---|---|---|
| O5 (official model, 5 par, 2 lin.) | cost.py 3D-hit form, 165 per hit | 1722.1 | 351 |
| O4 (official model, 4 par, 2 lin.) | cost.py 3D-hit form, 129 per hit | 1347.5 | 275 |
| I1 (improved, 1 lin.) | cost.py 3D-hit form, 179 per hit | 936.4 | 191 |
| I2 (improved, 2 lin.) | cost.py 3D-hit form, 179 per hit | 1867.8 | 381 |
| I2 at 6 hits | cost.py 3D-hit form | 2153 | 439 |
| gigafit fit 2 (2 GN steps) | cost.py GN counting (88 + 11 per hit, 80 per solve) | 1190.3 | 243 |
| gigafit, 1 GN step | cost.py GN counting | 595.1 | 122 |
| gigafit fit 2 (2 GN steps) | lin.py counting (150 per hit, 60 per solve) | 1681.0 | 343 |
| gigafit fit 2 (2 GN steps) at 6 hits | lin.py counting (lin.json, the 392 in the paper tables) | 1920 | 392 |
| gigafit, 1 GN step | lin.py counting | 840.5 | 172 |
| O5, sparse stub form (official firmware's form) | cost.py stub form, 93 per update; not comparable with the rows above | 972.8 | 199 |
| O4, sparse stub form | cost.py stub form, 66 per update; not comparable with the rows above | 691.8 | 141 |

- Why revised: the first version counted I1 / I2 in cost.py's sparse stub form (111 mults per update: H with 2 non-unit entries, diagonal R) although `kfr.lin_improved` builds a dense 2x5 H and a correlated 2x2 R, and set the result (237 DSP) against the 392 of lin.py's counting. Both are now in the dense form and the gigafit is counted by both of its countings.
- Like for like: I2 381 DSP against the gigafit's 243 (cost.py) or 343 (lin.py), same 5.203 hits; at 6 hits I2 439 against 392. I1 (one pass, 191) is about one GN step (122 or 172). The KF is not the cheaper of the two.
- Not counted for any row: FastFit seed (shared), helix / arc-length evaluation per hit and per linearisation (the cost.py and lin.py counts both leave it out, so the gigafit's is also missing), fixed-point width, latency. 2S-disk fraction 0.143 for the stub-form rows is from gun17 stubs, not measured on these hits.

## Theorem check: improved filter with process noise off = converged weighted fit

`theorem.py`, `test_disp` (12,126 tracks; 'ok' = the 12,097 tracks whose plain fit passes the `gf.cache` criteria, as the training: FastFit radius > 1 m, |d| < 3 cm, |z0| < 50 cm) and `test_prompt` (`theorem_test_prompt.json`). Converged fit = `gf.plain` with 30 Gauss-Newton steps. The KF with process noise off needs repeated linearisation (30 here) and a weak prior to match. The agreement holds only in a window of prior scale (x100 of the rows' prior sd): below it the prior still adds information (0.5 % at the 99th percentile at x1), above it the agreement gets worse (see 'Prior scale' below).


**test_disp, ok tracks (12097): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00466 / 0.000615 | 9.34e-06 / 3.32e-06 | 2.59e-05 / 3.76e-06 | 2.15e+03 / 0.000103 | 0.000124 / 4.82e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.72 | 0.0523 / 0.0203 | 0.251 / 0.0203 | 86 / 0.109 | 0.19 / 0.0849 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 45.5 / 4 | 0.256 / 0.0239 | 0.251 / 0.0216 | 4.97e+03 / 0.142 | 4.47 / 0.145 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 9.43 / 0.0176 | 0.0673 / 0.000166 | 0.0441 / 8.26e-05 | 8.56e+04 / 0.0165 | 0.522 / 0.000984 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.43 / 0.0176 | 0.0673 / 0.000166 | 0.0441 / 8.23e-05 | 8.35e+04 / 0.0152 | 0.522 / 0.000985 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 575 / 279 | 2.01 / 0.587 | 2.5 / 1.27 | 86.6 / 0.663 | 20.2 / 8.68 |

**test_disp, ok tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.4e-05 / 6.1e-06 | 8.3e-06 / 2.7e-06 | 2.3e-05 / 1.3e-05 | 0.022 / 2.7e-05 | 9.9e-06 / 4.1e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0045 | 0.008 / 0.0028 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 0.21 / 0.0073 | 0.21 / 0.0059 | 0.24 / 0.0078 | 25 / 0.0099 | 0.2 / 0.0062 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00013 | 27 / 0.0038 | 0.025 / 5.6e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00014 | 27 / 0.0038 | 0.025 / 5.5e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 6.4 / 2.4 | 1.8 / 0.33 | 8.1 / 3.1 | 8.4 / 3.2 | 5.4 / 0.58 |

**test_disp, ok tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0072 / 0.00015 | 0.0006 / 2.6e-05 | 0.009 / 0.00021 | 0.48 / 0.00022 | 0.00059 / 2.8e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2e-06 | 2.5e-05 / 1.1e-06 | 3.8e-05 / 2.2e-06 | 0.02 / 1.7e-06 | 2.2e-05 / 1.2e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 63 / 0.064 | 9.8 / 0.032 | 31 / 0.057 | 1.1e+03 / 0.073 | 5.1 / 0.032 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 52 / 0.08 | 12 / 0.042 | 13 / 0.076 | 1.3e+03 / 0.08 | 14 / 0.043 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 52 / 0.08 | 12 / 0.042 | 13 / 0.075 | 1.3e+03 / 0.08 | 14 / 0.043 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.2e+02 / 4.1 | 26 / 1.2 | 1.1e+02 / 3.3 | 73 / 3.4 | 28 / 1.3 |

**test_prompt, ok tracks (12097): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00462 / 0.000603 | 8.48e-06 / 3.17e-06 | 2.57e-05 / 3.8e-06 | 2.99e+03 / 0.000105 | 0.000126 / 4.4e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.73 | 0.0537 / 0.0203 | 0.251 / 0.0202 | 108 / 0.109 | 0.19 / 0.0851 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 45.5 / 4 | 0.256 / 0.0239 | 0.251 / 0.0216 | 5.49e+03 / 0.142 | 4.47 / 0.145 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 9.43 / 0.0174 | 0.0674 / 0.000166 | 0.0441 / 8.29e-05 | 9.86e+04 / 0.0152 | 0.521 / 0.000999 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.43 / 0.0175 | 0.0674 / 0.000166 | 0.0441 / 8.23e-05 | 9.56e+04 / 0.0152 | 0.521 / 0.000999 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 575 / 279 | 2.01 / 0.587 | 2.5 / 1.27 | 109 / 0.663 | 20.2 / 8.68 |

**test_prompt, ok tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.1e-05 / 6.1e-06 | 7.2e-06 / 2.5e-06 | 2.4e-05 / 1.3e-05 | 0.027 / 2.8e-05 | 1.1e-05 / 3.8e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0046 | 0.008 / 0.0029 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 0.21 / 0.0073 | 0.21 / 0.0059 | 0.24 / 0.0078 | 25 / 0.0099 | 0.2 / 0.0062 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00014 | 27 / 0.0038 | 0.025 / 5.4e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00014 | 27 / 0.0038 | 0.025 / 5.5e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 6.4 / 2.4 | 1.8 / 0.33 | 8.2 / 3.1 | 8.4 / 3.2 | 5.4 / 0.58 |

**test_prompt, ok tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0044 / 0.00018 | 0.00052 / 2.9e-05 | 0.0057 / 0.00023 | 0.59 / 0.00025 | 0.00052 / 3e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2e-06 | 2.5e-05 / 1.1e-06 | 3.9e-05 / 2.2e-06 | 0.022 / 1.7e-06 | 2.2e-05 / 1.2e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 63 / 0.064 | 9.9 / 0.032 | 31 / 0.057 | 1.1e+03 / 0.073 | 5 / 0.032 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 52 / 0.079 | 12 / 0.042 | 13 / 0.075 | 1.3e+03 / 0.08 | 14 / 0.043 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 52 / 0.079 | 12 / 0.042 | 13 / 0.075 | 1.3e+03 / 0.08 | 14 / 0.043 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.2e+02 / 4.1 | 26 / 1.2 | 1.1e+02 / 3.3 | 73 / 3.4 | 28 / 1.3 |

**test_disp, all tracks (12126): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00466 / 0.000615 | 9.34e-06 / 3.31e-06 | 2.59e-05 / 3.75e-06 | 2.15e+03 / 0.000106 | 0.000124 / 4.83e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.72 | 0.0523 / 0.0203 | 0.251 / 0.0205 | 86 / 0.109 | 0.19 / 0.0852 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 778 / 4.33 | 7.03 / 0.0247 | 7.71 / 0.0228 | 4.97e+03 / 0.159 | 27.4 / 0.162 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 956 / 0.0281 | 9.93e+03 / 0.000246 | 7.92 / 0.000127 | 8.56e+04 / 0.0245 | 109 / 0.00156 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 97.5 / 0.0251 | 0.794 / 0.000237 | 0.562 / 0.000122 | 8.35e+04 / 0.0234 | 7.39 / 0.00146 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 7.16e+03 / 288 | 1.61e+04 / 0.599 | 7.9 / 1.28 | 86.6 / 0.668 | 1.99e+05 / 8.78 |

**test_disp, all tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.4e-05 / 6.1e-06 | 8.3e-06 / 2.7e-06 | 2.3e-05 / 1.3e-05 | 0.022 / 2.7e-05 | 9.9e-06 / 4.1e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0046 | 0.008 / 0.0028 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 1.1 / 0.0082 | 0.95 / 0.0065 | 1.2 / 0.0088 | 25 / 0.012 | 2 / 0.0067 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 5.4 / 0.00018 | 2.4e+03 / 0.00014 | 14 / 0.00021 | 3.3e+02 / 0.0049 | 9.1 / 8e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.51 / 0.00017 | 0.54 / 0.00013 | 0.62 / 0.00018 | 3.3e+02 / 0.0048 | 1.8 / 7.7e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.1e+02 / 2.5 | 2e+04 / 0.33 | 28 / 3.1 | 8.4 / 3.2 | 1e+04 / 0.58 |

**test_disp, all tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0072 / 0.00017 | 0.00067 / 2.9e-05 | 0.009 / 0.00024 | 0.48 / 0.00025 | 0.00085 / 3.1e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2.2e-06 | 2.5e-05 / 1.2e-06 | 3.8e-05 / 2.4e-06 | 0.02 / 1.9e-06 | 2.2e-05 / 1.3e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 2.1e+04 / 0.11 | 2.5e+03 / 0.052 | 3.2e+04 / 0.098 | 1.4e+03 / 0.11 | 4.8e+03 / 0.042 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 7.7e+03 / 0.13 | 8.4e+05 / 0.06 | 6.2e+03 / 0.11 | 1.2e+04 / 0.11 | 9.3e+03 / 0.066 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.7e+02 / 0.12 | 4.4e+02 / 0.059 | 8.3e+02 / 0.11 | 1.2e+04 / 0.11 | 3.2e+02 / 0.061 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.2e+04 / 4.3 | 5.2e+03 / 1.3 | 8.9e+03 / 3.5 | 3.7e+02 / 3.6 | 6.3e+02 / 1.4 |

**test_prompt, all tracks (12126): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00462 / 0.000602 | 8.48e-06 / 3.18e-06 | 2.57e-05 / 3.8e-06 | 2.99e+03 / 0.000107 | 0.000126 / 4.41e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.73 | 0.0537 / 0.0203 | 0.251 / 0.0205 | 108 / 0.108 | 0.19 / 0.0854 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 777 / 4.33 | 7.03 / 0.0247 | 7.7 / 0.0229 | 5.49e+03 / 0.159 | 27.4 / 0.162 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 933 / 0.028 | 6.26e+03 / 0.000246 | 7.91 / 0.000126 | 9.86e+04 / 0.0242 | 46.4 / 0.00156 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 97.6 / 0.0251 | 0.803 / 0.000237 | 0.561 / 0.000122 | 9.56e+04 / 0.0234 | 7.36 / 0.00148 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 3.89e+04 / 288 | 6.95e+07 / 0.599 | 41.5 / 1.28 | 109 / 0.668 | 5.03e+05 / 8.78 |

**test_prompt, all tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.1e-05 / 6.1e-06 | 7.2e-06 / 2.5e-06 | 2.4e-05 / 1.3e-05 | 0.027 / 2.8e-05 | 1.1e-05 / 3.8e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0046 | 0.008 / 0.0029 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 1.1 / 0.0082 | 0.94 / 0.0065 | 1.7 / 0.0088 | 25 / 0.012 | 2 / 0.0067 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 3.8 / 0.00018 | 1.6e+03 / 0.00014 | 12 / 0.00021 | 3.3e+02 / 0.0049 | 4 / 8e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.52 / 0.00017 | 0.54 / 0.00013 | 0.62 / 0.00018 | 3.3e+02 / 0.0048 | 1.8 / 7.7e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 6.2e+02 / 2.5 | 7.9e+07 / 0.33 | 2e+02 / 3.1 | 8.4 / 3.2 | 2.2e+04 / 0.58 |

**test_prompt, all tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0044 / 0.00021 | 0.00052 / 3e-05 | 0.0057 / 0.00026 | 0.59 / 0.00027 | 0.00056 / 3.3e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2.3e-06 | 2.5e-05 / 1.2e-06 | 3.9e-05 / 2.4e-06 | 0.022 / 1.9e-06 | 2.2e-05 / 1.3e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 1.9e+04 / 0.11 | 2.6e+03 / 0.052 | 3.5e+04 / 0.098 | 1.3e+03 / 0.11 | 4.8e+03 / 0.042 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 8e+03 / 0.13 | 2.8e+05 / 0.061 | 6.9e+03 / 0.11 | 1.2e+04 / 0.12 | 1e+04 / 0.065 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.7e+02 / 0.12 | 4.4e+02 / 0.059 | 8.3e+02 / 0.11 | 1.2e+04 / 0.11 | 3.2e+02 / 0.063 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.5e+04 / 4.3 | 1.4e+06 / 1.3 | 3.1e+03 / 3.5 | 3.7e+02 / 3.6 | 4.2e+03 / 1.4 |

- Result (valid for prior scale x100 only; see 'Prior scale' below): with prior x100 and 30 linearisations the KF equals the converged fit per track: the predicted sigma differs by at most 1.4e-5 (d0), 8e-6 (z0), 2e-5 (phi), 1e-5 (eta) of itself and by 0.022 for pT (one track with a near-straight fit, sigma_pT 2e3 %), 99th percentile 3e-5 or smaller; the estimate differs by 0.009 sigma at most (0.48 sigma for the same pT track), 99th percentile 3e-4 sigma or smaller. Not exactly zero: the prior and the tracks that have not converged after 30 steps.
- With the rows' prior (x1) the sigma differs by 0.3 to 0.5 % at the 99th percentile (the prior's information on d, kappa), max up to 2.4 %; the estimates agree to about 2e-6 sigma at the 99th percentile.
- The converged fit differs from fit 2 (2 GN steps) in predicted sigma by at most 1.4e-4 (d0, z0, phi, eta) and 3.8e-3 (pT) of itself at the 99th percentile, in the estimate by 0.08 sigma at the 99th percentile and up to 12 to 52 sigma (1300 for one pT track) for a few tracks (fit 2 not converged there). The KF with 2 linearisations (prior x1) vs fit 2: estimate 0.03 to 0.07 sigma at the 99th percentile, sigma 0.6 to 1 % relative.
- With process noise the KF is a different estimator (last row), as intended.

## Other checks

- `gf.plain` vs the saved plain-gigafit errors (`runs/0_*_s1`): max |diff| 4e-5 um (d0), 3e-7 mrad (phi), 2e-4 % (pT), 2e-6 (eta, 1e-4), z0 at 1e-12 level; 1 sigma identical.
- Exact projection (development check, `exact=True` in `lin_official`, test_disp first 3000 tracks): official model with full 2x2 covariance incl. the coupling term equals the plain fit within 2 % in every parameter (`t_exact.py`, `t_reg.py`; output not saved to a log); so the measurement code is right and the official-model loss comes from its simplifications.
- Calibration (observed 1 sigma over the median predicted sigma, all tracks): the predicted sigmas are 1.1 to 2.0 times smaller than the observed 1 sigma for the free rows (O4: not meaningful for d0, phi, pT on displaced tracks); not computed for the plain fit; not used by anything here.

**observed 1 sigma / median predicted sigma (all tracks)**

| row | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| O5 | 1.55 | 1.28 | 2 | 1.28 | 1.12 |
| O5s | 1.39 | 1.26 | 1.72 | 1.21 | 1.12 |
| O4 | 1.37e+08 | 1.33 | 56.5 | 37 | 1.63 |
| O4s | 1.37e+08 | 1.28 | 51.8 | 35.1 | 1.52 |
| I1 | 1.38 | 1.33 | 1.73 | 1.27 | 1.14 |
| I2 | 1.38 | 1.31 | 1.7 | 1.23 | 1.12 |




**test_prompt (12,126 tracks), 1 sigma, all tracks, all five parameters (extra: the 4-parameter mode is the right model here)**

| row | d0 [um] | z0 [mm] | phi [mrad] | pt [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| plain | 147.1 | 1.65 | 0.6709 | 3.723 | 21.86 |
| O5 | 155.8 | 1.758 | 0.7124 | 3.914 | 22.77 |
| O5s | 154.9 | 1.76 | 0.7026 | 3.901 | 22.84 |
| O4 | 8.758 | 1.77 | 0.214 | 2.042 | 22.8 |
| O4s | 8.758 | 1.745 | 0.2109 | 2.036 | 22.65 |
| I1 | 149.1 | 1.682 | 0.6999 | 3.914 | 22.26 |
| I2 | 145.7 | 1.637 | 0.6642 | 3.736 | 21.81 |

## Prior scale of the theorem check

`theorem_prior.py` (`theorem_prior.json`), test_disp, 12,097 ok tracks, improved KF with process noise off and n linearisations vs the converged fit with n GN steps. Predicted sigma relative difference |KF - fit| / fit and estimate difference in units of the fit's predicted sigma.

| prior sd scale, n | d0 sigma rel. max / p99 | phi sigma rel. max / p99 | pT sigma rel. max / p99 | tracks with pT sigma rel. > 1e-3 | phi estimate max / p99 [fit sigma] | pT estimate max / p99 [fit sigma] |
|---|---|---|---|---|---|---|
| x1, 30 lin. vs 30 GN steps | 0.024 / 0.0047 | 0.024 / 0.0046 | 0.024 / 0.0045 | 1150 | 3.8e-05 / 2.2e-06 | 0.02 / 1.7e-06 |
| x10, 30 lin. vs 30 GN steps | 0.00025 / 4.7e-05 | 0.00025 / 4.7e-05 | 0.0047 / 4.6e-05 | 1 | 4e-05 / 3.5e-06 | 0.1 / 3.7e-06 |
| x100, 30 lin. vs 30 GN steps | 1.4e-05 / 6.1e-06 | 2.3e-05 / 1.3e-05 | 0.022 / 2.7e-05 | 3 | 0.009 / 0.00021 | 0.48 / 0.00022 |
| x1000, 30 lin. vs 30 GN steps | 0.0014 / 0.00065 | 0.0023 / 0.0013 | 5.6 / 0.0028 | 2312 | 1.2 / 0.021 | 4.1e+02 / 0.024 |
| x1000, 50 lin. vs 50 GN steps | 0.0012 / 0.00064 | 0.0022 / 0.0013 | 0.95 / 0.0028 | 2242 | 0.36 / 0.02 | 21 / 0.022 |
| x1000, 100 lin. vs 100 GN steps | 0.0014 / 0.00065 | 0.0025 / 0.0013 | 0.97 / 0.0028 | 2375 | 0.51 / 0.022 | 21 / 0.023 |

- The best agreement is at x100 (the setting of the headline theorem result). x1 differs by the prior's information (0.3 to 0.5 % at the 99th percentile); x1000 differs again, by 6.5e-4 (d0), 1.3e-3 (phi), 2.8e-3 (pT) at the 99th percentile, with about 2,300 tracks above 1e-3 in pT.
- The x1000 disagreement does not shrink with more steps (30, 50, 100 linearisations vs the same number of GN steps), so it is not a convergence effect. The verifier's re-run on 4,083 ok tracks agrees (x1000, 50 steps). Float64 conditioning of the weak-prior covariance recursion is the likely cause (the verifier's attribution); I did not isolate it.
- 'The improved KF with process noise off equals the converged fit' is therefore stated for prior scale x100 only: predicted sigma within 1.4e-5 (d0) and 2.3e-5 (phi) of itself at most.

## 2S-disk shift of the official model: check on hold_disp

`shift_check.py` (`shift_check.json`): O5 with and without the 2S-disk phi-row shift, on `hold_disp` (4850 tracks, never used for the LUT or the test) and `test_disp` (12126), 1 sigma, all pT. Plain gigafit (fit 2) on the same tracks.

| set | region | row | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|---|---|
| hold_disp | all | plain gigafit | 148.6 | 1.741 | 0.6913 | 3.654 | 22.66 |
| hold_disp | all | O5 with shift (reported rows) | 162.7 | 1.829 | 0.7334 | 3.885 | 23.54 |
| hold_disp | all | O5 without shift (first version) | 230.8 | 1.926 | 1.143 | 6.679 | 24.45 |
| hold_disp | barrel | plain gigafit | 62.5 | 0.9931 | 0.2324 | 2.075 | 22.79 |
| hold_disp | barrel | O5 with shift (reported rows) | 63.85 | 1.001 | 0.2337 | 2.032 | 23.09 |
| hold_disp | barrel | O5 without shift (first version) | 63.85 | 1.001 | 0.2337 | 2.032 | 23.09 |
| hold_disp | transition | plain gigafit | 125.5 | 1.513 | 0.5168 | 3.014 | 18.74 |
| hold_disp | transition | O5 with shift (reported rows) | 135.5 | 1.628 | 0.5572 | 3.282 | 20.49 |
| hold_disp | transition | O5 without shift (first version) | 209.4 | 1.758 | 0.942 | 7.159 | 22.71 |
| hold_disp | endcap | plain gigafit | 301.9 | 3.742 | 1.603 | 5.758 | 25.43 |
| hold_disp | endcap | O5 with shift (reported rows) | 339.5 | 3.879 | 1.834 | 6.796 | 26.22 |
| hold_disp | endcap | O5 without shift (first version) | 474.4 | 3.949 | 2.642 | 12.48 | 27.5 |
| test_disp | all | plain gigafit | 147.1 | 1.649 | 0.671 | 3.722 | 21.85 |
| test_disp | all | O5 with shift (reported rows) | 156.1 | 1.759 | 0.7124 | 3.914 | 22.78 |
| test_disp | all | O5 without shift (first version) | 219.4 | 1.847 | 1.093 | 6.431 | 23.96 |
| test_disp | barrel | plain gigafit | 63.36 | 0.9641 | 0.2345 | 2.088 | 22 |
| test_disp | barrel | O5 with shift (reported rows) | 63.51 | 0.9864 | 0.2376 | 2.088 | 22.45 |
| test_disp | barrel | O5 without shift (first version) | 63.51 | 0.9864 | 0.2376 | 2.088 | 22.45 |
| test_disp | transition | plain gigafit | 124.6 | 1.468 | 0.5149 | 3.083 | 18.8 |
| test_disp | transition | O5 with shift (reported rows) | 134.3 | 1.618 | 0.5407 | 3.266 | 20.69 |
| test_disp | transition | O5 without shift (first version) | 193.9 | 1.781 | 0.9128 | 6.886 | 23.36 |
| test_disp | endcap | plain gigafit | 319.3 | 3.585 | 1.761 | 6.174 | 24.43 |
| test_disp | endcap | O5 with shift (reported rows) | 352.6 | 3.715 | 1.983 | 6.832 | 25.33 |
| test_disp | endcap | O5 without shift (first version) | 474.9 | 3.807 | 2.632 | 12.45 | 26.42 |

- hold_disp, all |eta|: phi 1.143 mrad without the shift, 0.733 with it (plain 0.691); pT 6.68 % of pT without, 3.88 with (plain 3.65). The barrel is unchanged (the shift acts on 2S-disk hits only); transition and endcap improve as on test_disp. The shift is not a test-only artifact. It was still chosen after looking at the first 3000 test_disp tracks, so the official rows are test-informed in that one choice, now confirmed on hold_disp. No parameter was tuned.
- With the shift the official model is still worse than the plain fit on hold_disp (all |eta|: d0 162.7 vs 148.6 um, phi 0.733 vs 0.691 mrad, pT 3.88 vs 3.65 % of pT), as on test_disp.

## Official 4-parameter mode on test_prompt (fair test)

`evaluate_prompt.py` (`evaluate_prompt.json`): O4 and O4s (d0 = 0, 2 linearisations) on `test_prompt` (12126 tracks; prompt, true d0 = 0), cells as `evaluate_seeds.py` on this one set: z0, phi, pT, eta x 4 |eta| regions x 5 pT groups = 80 cells, paired bootstrap B = 2000, W/T/L = O4 better / tie / worse. d0 is excluded: d is pinned to 0, so its 'error' (8.76 um, 1 sigma) is the spread of the true d0 of these tracks, not a resolution. No LUT (fitted on displaced train_disp, where d0 = 0 is wrong). The plain gigafit is the 5-parameter fit (d0 free) on the same tracks.

**1 sigma on test_prompt by pT group [GeV] (all |eta|)**

| parameter | row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 | all |
|---|---|---|---|---|---|---|---|
| z0 [mm] | plain gigafit (fit 2, 5 par) | 2.616 | 1.851 | 1.189 | 1.038 | 0.9157 | 1.65 |
| z0 [mm] | O5 (official, 5 par) | 2.712 | 2.01 | 1.292 | 1.087 | 0.9416 | 1.758 |
| z0 [mm] | O4 (official, d0 = 0) | 2.859 | 1.982 | 1.259 | 1.079 | 0.9414 | 1.77 |
| z0 [mm] | O4s (O4 + scattering term) | 2.723 | 1.972 | 1.258 | 1.079 | 0.9414 | 1.745 |
| phi [mrad] | plain gigafit (fit 2, 5 par) | 1.675 | 0.5669 | 0.2965 | 0.2235 | 0.1702 | 0.6709 |
| phi [mrad] | O5 (official, 5 par) | 1.796 | 0.6127 | 0.3122 | 0.2379 | 0.1721 | 0.7124 |
| phi [mrad] | O4 (official, d0 = 0) | 0.4886 | 0.1751 | 0.1019 | 0.0803 | 0.06286 | 0.214 |
| phi [mrad] | O4s (O4 + scattering term) | 0.4664 | 0.1729 | 0.1022 | 0.08045 | 0.06313 | 0.2109 |
| pT [% of pT] | plain gigafit (fit 2, 5 par) | 3.707 | 4.083 | 3.249 | 3.375 | 3.378 | 3.723 |
| pT [% of pT] | O5 (official, 5 par) | 3.913 | 4.455 | 3.418 | 3.439 | 3.399 | 3.914 |
| pT [% of pT] | O4 (official, d0 = 0) | 2.12 | 2.126 | 1.764 | 1.765 | 1.749 | 2.042 |
| pT [% of pT] | O4s (O4 + scattering term) | 2.13 | 2.129 | 1.765 | 1.766 | 1.76 | 2.036 |
| eta [1e-4] | plain gigafit (fit 2, 5 par) | 24.73 | 19.94 | 19.54 | 21.71 | 21.7 | 21.86 |
| eta [1e-4] | O5 (official, 5 par) | 25.23 | 21.63 | 20.87 | 22.84 | 22.44 | 22.77 |
| eta [1e-4] | O4 (official, d0 = 0) | 26.22 | 21.05 | 20.59 | 22.55 | 22.4 | 22.8 |
| eta [1e-4] | O4s (O4 + scattering term) | 25.51 | 21.09 | 20.65 | 22.55 | 22.4 | 22.65 |

**W/T/L of cells vs the plain gigafit (better / tie / worse)**

| row | z0 (20 cells) | phi (20) | pT (20) | eta (20) | all 80 |
|---|---|---|---|---|---|
| O5 | 0/10/10 | 0/11/9 | 0/12/8 | 0/10/10 | 0/43/37 |
| O4 | 0/8/12 | 17/3/0 | 15/5/0 | 0/11/9 | 32/27/21 |
| O4s | 0/9/11 | 17/3/0 | 15/5/0 | 0/10/10 | 32/27/21 |

**z0 only (20 cells; the only parameter with per-track NN2 / deck errors on test_prompt): W/T/L vs the NN references (nets: per-net W/T/L averaged; mean prediction)**

| row | NN2 16x16, 5 nets (mean) | NN2 mean prediction | deck Step 5, 10 nets (mean) | deck mean prediction |
|---|---|---|---|---|
| O5 | 0.0/5.0/15.0 | 0/5/15 | 0.0/6.0/14.0 | 0/6/14 |
| O4 | 0.0/5.2/14.8 | 0/5/15 | 0.0/5.6/14.4 | 0/6/14 |
| O4s | 0.0/5.2/14.8 | 0/5/15 | 0.0/5.9/14.1 | 0/6/14 |

- The 4-parameter mode gains in phi (17 W / 3 T / 0 L) and pT (15 / 5 / 0) over the 5-parameter plain gigafit and is tied or worse in z0 (0/8/12) and eta (0/11/9). The phi and pT gain comes from the true d0 = 0 of prompt tracks, not from the filter: the plain fit here is unconstrained and a d0-constrained plain fit was not run, so this is not a filter-vs-fit comparison.
- Against NN2 and the deck net (z0 only): 0 better, 5 to 6 tie, 14 to 15 worse of 20 cells.
- Replaces the test_disp O4 row (d0 1375 um, phi 5.06 mrad, pT 39.9 % of pT), which is not a result and is dropped from the headline.

## Not done / caveats

- Seed from the inner hits as TMTT seeds from its tracklet: not done (FastFit seed everywhere).
- The official model's disk handling is my re-implementation from `kfimp.official_kf` (the `rs` shift, 2S disks only, class from |z| > 120 cm and long-axis sd > 0.5 cm), not a port of the firmware; PS-disk and tilted-barrel hits use only the variance model. My first version of the official model had no 2S-disk shift (phi 1.10 mrad on the first 3000 test_disp tracks, 70 % worse than the plain fit); I added the shift after seeing that the loss sat in the transition and endcap regions of those 3000 test tracks. It is a model change made after looking at test tracks (the official rows are test-informed in that one choice); no parameter was tuned. Confirmed on hold_disp (section above): phi 1.143 mrad without, 0.733 with. The rows reported use the shifted model.
- K4c pieces not used: pre-kink, beam row, smoother; improved rows only in free (5-parameter) mode. No beam-mode (d0 constrained) improved filter, and no 4-parameter improved filter.
- No direct W/T/L between the improved filter + LUT and the plain gigafit + LUT.
- DSP counts are multiply counts, not synthesis; the helix / arc-length evaluation per hit and per linearisation is not in them (nor in the gigafit's); fixed-point and latency not studied.
- 4-parameter rows on `test_disp` are shown because the cell definition requires it; they are not a fair test of the official 4-parameter mode (displaced tracks); the test_prompt section is the fair one (cells and bootstrap vs the plain fit; NN references for z0 only, since per-track NN errors on prompt tracks exist for z0 only; no d0; no LUT; no d0-constrained plain fit).
- LUT: single fit on all training tracks (no event-parity cross-fit as kf-holistic); mirrored training copies included.
- Nothing was trained on test tracks; the LUT and the prior were fixed before the test evaluation, except the model change noted above.
- Cluster link dropped repeatedly; no results lost. 40 processes, no GPU, no jobs left running.

## Commands

```
bash sync.sh                         # code up
bash rssh.sh 'bash run.sh run_kf.py' # filters on train/test, LUT -> out/ (9 s each set on 40 processes)
bash rssh.sh 'bash run.sh evaluate_kf.py'   # kf_reco.json (1 min)
bash rssh.sh 'bash run.sh theorem.py test_disp; bash run.sh theorem.py test_prompt; bash run.sh checks.py'
bash pull.sh; python3 cost_kf.py; python3 make_tables.py
```

Revision commands:

```
bash sync.sh; bash rssh.sh 'bash run.sh shift_check.py; bash run.sh evaluate_prompt.py; bash run.sh theorem_prior.py'   # 15 s, 10 s, about 1 min
bash pull.sh; python3 cost_kf.py; python3 make_tables.py
```
