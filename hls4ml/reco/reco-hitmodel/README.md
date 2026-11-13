# reco-hitmodel: more information per reco hit

Question: can the fit get more out of each ph2 reco hit (the hits the ROOT file links to each track, the FPGA's input)? Result in one line: the cluster width parity
is recoverable exactly and the per-class hit errors are very different from the stated ones, but the fit was already near its information limit, so the gain is
about 1 to 3 % per parameter on muons and zero on ttbar PU200. The big gaps to the sim-hit results are binary-readout limits, not modelling losses.

## What was done (steps of the task)

1. **Local frames and strip coordinate.** `geodump/` (own CMSSW_13_0_0_pre4 area, D88) dumps every OT module's position, rotation, nrows/ncols, pitch and thickness to
   `geo_dump.txt`. Hit local z is 1e-5 cm for all 678k candidates, so the geometry matches the 12_2_0_pre2 ntuple. The strip coordinate `mx = (x_local - x0) / pitch`
   lies exactly on the half-strip grid (every module: grid concentration 1.0000). `figs/pos_in_pitch.png`: two spikes (strip centre, strip boundary) per module type.
   **The grid phase is the Lorentz half-drift and is predicted by geometry alone**: shift = 0.07/T x 3.8 T x (local B along the strip axis) x thickness / (2 pitch)
   (barrel 2S 0.428 pitch = 38.6 um, PS 0.386, tilted modules scaled by cos(tilt), endcap 0). Predicted vs measured phase: max difference 0.0074 pitch over all modules
   (muons and ttbar). Careful: with the shift near 0.43 pitch the spike at 0.43 is the strip BOUNDARY (an earlier data-driven guess had the labels swapped in the barrel).
   Parity = width odd (cluster centre on a strip centre, "1 strip") or even ("2 strips"). PS macro-pixel coordinate along the strip: always at the pixel centre, no information.
2. **Classes and residuals** (training tracks, clean hits = one cluster for the simhit, not merged; `class_table.json`, `figs/residual_by_parity.png`, `figs/sigma_by_class.png`).
   Residual = cluster - simhit along the pitch axis. Means are all below 2 um (tilted PS 1.5 to 1.8 um), so no bias correction is worth it. Widths (rms within 100 um, um; stated 26 for 2S, 28.9 PS):

   | module group | even width (boundary) | share | odd width (centre) | share |
   |---|---|---|---|---|
   | 2S barrel flat | 17.9 (s68 18.9) | 59 % | 15.1 (s68 14.6) | 41 % |
   | PS barrel flat | 17.4 to 19.3 | 45 to 55 % | 17.6 to 19.5 | 45 to 55 % |
   | PS barrel tilted | 14 (s68 9.4, core 8.8 um) | 24 % | 23.5 (s68 26.8) | 76 % |
   | 2S endcap | 15.0 (core 4.5 um in 87 % of them, tail to 80 um) | 16 % | 22.8 (flat box +-40 um) | 84 % |
   | PS endcap | 15.4 (core 3.6 um, 85 %) | 12 % | 26.2 (flat box) | 88 % |

   In the barrel the 1-strip cluster is the narrow one (the charge cloud, 77 um, must fit in a 90 um strip); in the endcap (no drift) the 2-strip cluster is the precise one.
   The stated errors are 1.15 to 1.9 times too large, and the width does not depend on pT (checked 0 to 200 GeV). Lower and upper sensor residuals are uncorrelated (|corr| < 0.03).
3. **Refit with per-class errors** (`hmfit.py`, `models.py`; error variance replaced along the local x axis only, rest of the 3x3 matrix untouched; robust weighted fit on
   chi2-chosen clusters, exactly reco-improve's recipe). Control: the "stated" refit reproduces `best_vs_sim_reco.npz` R2 chosen on every one of the 12,126 test tracks
   (truth identical, max error difference 0.0015 in the units below; `final_checks.py`). No fit failed (0 of 12,126 per set and variant).
   1 sigma = (P84.13 - P15.87)/2; d0, z0 in um, phi mrad, pT = pT_est/pT_true - 1 in %, eta 1e-4. "+LUT" = median error per charge x |eta| x |c| octile
   (48k training-row fits here instead of 200k: stated + LUT d0 97.08 vs 97.04 in reco-improve). Displaced test set for d0, phi, pT, eta; prompt for z0.

   | R2 chosen + LUT | d0 [um] | z0 [um] | phi [mrad] | pT [%] | eta [1e-4] |
   |---|---|---|---|---|---|
   | stated errors (current best) | 97.1 | 1454 | 0.436 | 2.340 | 19.6 |
   | class errors, parity of both sensors | 94.97 | 1433 | 0.4286 | 2.293 | 19.22 |
   | class errors, FPGA view (upper parity only where the bend is exact) | 94.85 | 1435 | 0.430 | 2.298 | 19.19 |
   | change, FPGA view | -2.3 % | -1.3 % | -1.4 % | -1.8 % | -2.1 % |
   | Cramer-Rao incl. scattering, stated / class errors | 107.2 / 93.0 | 1373 / 1306 | 0.421 / 0.375 | 2.67 / 2.22 | 18.1 / 17.4 |
   | sim-hit nets (old deck) | 35 | 75 | 0.233 | 1.00 | 2.0 |

   By pT group (FPGA view vs stated, d0 um): 0-30 226 vs 227, 30-65 89.3 vs 91.8, 65-100 52.8 vs 55.1, 100-135 40.0 vs 42.1, >=135 32.8 vs 33.6 (barrel 42.2 vs 43.2).
   Full tables for all groups, prompt + beam line where it fits (`final_all.json`): prompt d0 48.9 vs 48.4, z0 1292 vs 1316, phi 0.244 vs 0.233, pT 1.53 vs 1.54: no gain with the beam line.
   The Cramer-Rao limit with the class errors drops 13 % in d0, but the old "calibrated" limit (94.8) was already where the fit sat; the fit is now 1.02 (d0), 1.10 (phi), 1.04 (pT) times the new limit. Statistical error of a 1 sigma on 12k tracks: about 0.7 %.
4. **Stacking more characteristics** (selected on hold-out 4,850 tracks, confirmed on 48k training-row fits, statistical error 0.3 %; raw R2 chosen, d0 / phi / pT):
   stated 104.1 / 0.4924 / 2.892; class errors 102.2 / 0.4843 / 2.848 (keep); + sensor side, + layer, + |tan x| bin: no change beyond the 1 % hold-out noise (on all muon clean hits
   the |tan x| split lowers the mean log width by 0.006, a 1.5 % weight change); + bias shift: worse (105.1 vs 103.9 on hold); + error x1.5 on slots where the simhit made several clusters: 101.8 / 0.4827 / 2.841 (0.3 % better, not kept,
   and the FPGA cannot be sure of it); robust cut x0.7 / 1.5 / 2: no gain; two-Gaussian mixture IRLS and a full measured-density likelihood (box-like endcap clusters) instead of a Gaussian: no gain (hold: d0 104.2 / 104.5 vs 103.9).
   New errors do not change cluster choice noticeably: the oracle (nearest to the simhit) was only 1 % better than the chi2 choice already. Not adopted: a gradient-boosted post-fit correction on top of the LUT
   (`postfit.py`) improves the displaced test (d0 94.97 to 91.7, phi 0.4286 to 0.4166, pT 2.293 to 2.22) but not the prompt copies (d0 95.2), z0 and eta never; too tied to the displaced training distribution and about 20k LUTs.
5. **FPGA availability** (CMSSW 13_0_0_pre4 sources). The DTC stub row address is in half-pitch units (`TrackerDTC/Stub.cc`, row_ = floor(centred x - nrows/2) / 0.5), so its LSB is the **lower cluster's parity: always available**.
   The upper cluster's parity needs the stub bend (half-strip difference of the two centres minus an offset fixed by the lower row), which is degraded to 3 (PS) or 4 (2S) bits by merging neighbouring values when the window is wide
   (`TTStubAlgorithm_official.cc`, `bend_exact.py` copies the logic). Share of stubs whose bend identifies the half-strip exactly: 2S barrel 83 % (layers 4, 5: 96 %, 94 %; layer 6: 52 %), PS barrel flat 62 % (layer 3 PS: 0 %, layers 1, 2: 94 %, 92 %),
   tilted 59 %, endcap 2S 96 %, endcap PS 55 %; 72 % of all stubs. The model above ("FPGA view") uses upper parity only there and loses nothing against the ideal (94.85 vs 94.97 d0). Parity of the lower cluster only: d0 102.6 vs 101.5 (ideal) vs 104.5 (stated) raw on the test set.
   Width, charge: not sent (stub = centre + bend only; clusters wider than 4 strips dropped). Cost: a 27-entry table (kind x geometry x parity incl. "unknown") of one error each, indexed by bits the stub already has; same weighted fit, 0 extra DSPs, tens of LUT/FF.
   Worth fixing at the same time: the Lorentz half-drift is not removed in the stub position.
6. **ttbar PU200** (37,033 tracks, G fit with kinks, class errors from muon training tracks, LUT from even interactions, scored on 15,694 odd-interaction tracks): **no help**. G + ttbar LUT: d0 724 vs 713 um, z0 3036 vs 2974, phi 4.49 vs 4.48 mrad, pT 1.74 vs 1.73 %, eta 47.5 vs 46.8 (W fit z0 4545 vs 4070). Multiple scattering dominates there; hit errors do not matter. Use the model for the high-pT regime only.
7. **For the next agent** (all on the cluster, `reco/reco-hitmodel`, too large to copy): `hitfeat_tracks.npz` (21 MB; per distinct track [60634, 2 sensors, 6 slots, 4 candidates]: detId, module_kind, geometry, subdet, layer, side, rod, ring, sensor, width_parity_odd,
   parity_known_to_fpga, pos_in_pitch, lx_cm, ly_cm, tan_x, tan_y (from a circle fit on the clusters, no truth), sigma_stated_um, sigma_class_um, ncand, merged; `dx_truth_um` is the simhit residual: training/diagnosis only);
   `index_map.npz` (for test_prompt, test_disp, hold_disp, train_disp: `<name>_track` row -> index into hitfeat_tracks, `<name>_mirror` (z flipped), `<name>_delta` (d0 displacement cm), same row order as fpga-config/data_reco);
   `fits_hm/{stated,cls,cls+fpga}_{test_disp,test_prompt,hold_disp,train_disp}.npz` (`out` [N, 3 variants W2 chosen, R2 chosen, R2 chosen + beam, 18]: params c, eta, phi, d0, z0 (FastFit conventions), offsets from FastFit (5),
   predicted sigma (5), chi2, ndf, dropped hit or chi2 rise from the beam line; `rows` = dataset rows, `kept` = track index; train_disp is a random 48,000 of the 1.4M rows, `rows` says which),
   `fits_hm/errors_<model>.npz` (per-track errors, LUT applied), `fits_hm/tt_*.npz`, `class_table.json`, `bend_exact.json`, `bendflag.npz` (per track and slot: bend exact).
   Suggested NN inputs: per-hit parity (both sensors) and the class sigma, plus the fit outputs above.

## Figures (slide-ready, `figs/`)
`pos_in_pitch.png` (two spikes, drift removed), `residual_by_parity.png` (cluster - simhit by parity, 4 module groups), `sigma_by_class.png` (stated vs measured per class), `gain_vs_pt.png` (ratio per parameter vs pT), `res_vs_pt.png` (resolution vs pT with Cramer-Rao and sim-hit nets).

## Not verified
Whether the fit-level gain survives a retrained NN (not tried here); the stub-bend share used all clusters of the file's first candidates, not the actual stub-matched pairs (96 to 97 % of pairs fall inside the window, as expected); parity of PS macro-pixel along z is always odd so nothing to gain there;
no synthesis; ttbar uses muon-trained errors only; class tables use clean hits (single cluster), so slots with merged clusters are described only by the stated error. 1 sigma values on 12k tracks carry about 0.7 % noise, so differences below 1 % between options are not resolved.

## Files
Code: `hmlib.py` (frames, drift shift, parity), `features.py [mu|tt]`, `extract_geo_tt.py`, `make_idx.py`, `s12_classes.py`, `hmfit.py`, `models.py`, `hmfit_tt.py`, `evalhm.py`, `finaleval.py`, `crlb.py`, `final_checks.py`, `postfit.py`, `bend_exact.py`, `export_features.py`, `plots_hm.py`, `trainscan.py`, `run.sh`, queue/scan scripts, `geodump/` (CMSSW dumper).
Results: `class_table.json`, `final_all.json`, `final_cls_stated.json`, `crlb_summary.json`, `bend_exact.json`, `postfit_cls.json`, `tt_eval.json`, `geo_dump.txt`, `figs/`.
