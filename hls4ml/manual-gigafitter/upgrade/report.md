# Study B: the hit upgrades of the classical fit on the gigafitter, and the nets on U2

Date 2026-12-02. Folder `hls4ml/manual-gigafitter/upgrade` (mirror `$O/hls4ml/manual-gigafitter/upgrade`). Nothing outside this folder was edited; `../gf.py`, `../evaluate.py`, `../data` and `../runs` were only read or imported.
1σ = (P84.13 - P15.87)/2 of (estimate - truth). Units: d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4. W/T/L = cells (of 100) better / tied / worse, paired bootstrap over tracks, 95 % interval, 2000 resamples. 15 of the 100 cells are always empty ({transition, >=135 GeV} and {endcap, 100-135 and >=135 GeV}, x 5 parameters) and always count as ties, so at most 85 cells can be better: a 73 / 27 / 0 row has 12 non-empty ties. Single-row counts move by up to about 2 cells with the bootstrap random stream (`spread.json`, 3 random streams: vs U0 up to 2 cells, U3 71 / 73 / 73; vs U0 + NN2, a mean over 5 seeds, up to 0.6 cells).
All rows on the same 12,126 test tracks (d0, phi, pT, eta on test_disp, z0 on test_prompt), the 100 cells of `evaluate_seeds.py` (5 parameters x 4 |eta| regions x 5 pT groups).

## Short answer

- The earlier studies used manual-gigafitter's test tracks: every compared array (d0, z0, c_t, eta_t, phi_t, pT, |eta|, FastFit parameters) is identical to the element between manual-gigafitter/data and data_reco, data_recor2, reco-allhits (12,126 tracks, both test sets), and pT, |eta| to limits.npz, d0, z0, c_t, pT, |eta| to best_vs_sim_reco.npz (`same_tracks.json`). The plain fit's d0 1σ is 147.08 um in all of them.
- The classical fit with the hit upgrades reaches more than NN2 on the plain fit, for fewer DSP: U2 (both sensors, 2 steps, one chi2 removal, 1 step; 1,137 DSP) d0 112.2 um, phi 0.519 mrad, pT 3.02 % of pT against NN2 on U0 (1,977 DSP) d0 124.2 um, phi 0.549 mrad, pT 3.14 %. U2 vs NN2 on U0: 52.2 / 45.4 / 2.4 cells.
- The second sensor and the chi2 removal act together; neither alone gives most of the gain. d0 vs U0 (147.1 um): second sensor alone (U1) 141.1 um, -6.0 um (36 / 63 / 1); removal alone (U2L) 133.8 um, -13.3 um (56 / 44 / 0); both (U2) 112.2 um, -34.9 um (73 / 27 / 0), against -19.3 um for the two separate gains added. Adding the sensor to the removal (U2L to U2) gives -21.6 um.
- U3 (U2 + 0-DSP LUT fitted on training tracks): d0 104.5 um, z0 1.479 mm, phi 0.466 mrad, pT 2.48 %, eta 20.14e-4 for 1,137 DSP; 59.8 / 40.2 / 0 vs NN2 on U0. The same LUT code on reco-study's R2 gives d0 102.7 um, phi 0.4575 mrad, pT 2.44 %, eta 20.01e-4, z0 1.478 mm: the earlier numbers (R2 + LUT) are reproduced.
- The limit (Cramer-Rao, both sensors, calibrated errors + scattering): d0 95.1 um, z0 1.323 mm, phi 0.384 mrad, pT 2.292 %, eta 17.57e-4. U3 is 9.4 um (d0), 0.082 mrad (phi), 0.184 % of pT, 2.57e-4 (eta) above it; the eta gap is largest in the endcap and present everywhere: barrel U3 21.06e-4 vs limit 18.77e-4 (+2.30e-4), transition 15.86e-4 vs 14.24e-4 (+1.62e-4), endcap 23.07e-4 vs 19.39e-4 (+3.68e-4). The limit is a Gaussian Cramer-Rao bound and not a strict floor for the 1σ of non-Gaussian errors: fits on the same hits fall below it in several cells (Table 7: U2 6, U3 7, R2 9, R2 + LUT 10 of the 85 non-empty cells).
- One hit per layer/disk (reco-allhits' set, lower sensor, U2 recipe, 862 DSP at 9 slots): d0 121.1 um, z0 1.440 mm, eta 18.67e-4; against the same recipe on the kept hits (U2L, 587 DSP) d0 133.8 um, z0 1.595 mm, eta 21.29e-4. With the kept slots' upper hits added (U4b, 1,412 DSP at 15 slots): d0 103.3 um, z0 1.349 mm, phi 0.471 mrad, pT 2.82 %, eta 17.67e-4 (80 / 20 / 0 vs U0).
- Do the nets still add anything once the fit has the hit upgrades? Section "Neural networks on U2" (50 runs, all finished). Against U2 (1,137 DSP: d0 112.2 um, pT 3.02 % of pT) they add some in d0 and phi, and in pT only by removing the bias at all |eta| (within each |eta| region the pT 1σ does not narrow); one NN2 net is worse than U2 in as many cells as it is better. Numbers: one NN2 net 110.0 um / 2.67 % of pT (3,892 DSP, 7/86/7 cells vs U2), one all-three net 106.1 um / 2.65 % of pT (12,402 DSP, 9.8/86.2/4), all-three 5-seed mean prediction 103.6 um / 2.59 % of pT (12/88/0). Against the classical rows with no net they add nothing: vs U3 (U2 + 0-DSP LUT, 1,137 DSP, d0 104.5 um, pT 2.48 % of pT) NN2 one net 0.8/81.4/17.8 cells, all three one net 2/86/12, all three mean prediction 3/88/9; vs U2F (U2 + field correction, 1,185 DSP, d0 105.0 um, pT 2.44 % of pT) 1.4/86.6/12 and 1/91/8. The best net row ties U3 in d0 (103.6 vs 104.5 um) and is worse in pT and phi, at 10.9 times the DSP. Nets were not trained on U3 or U2F. Skipped (non-finite) training steps: 2,079 in 9 of the 50 runs; two all-three runs (phi seed 3: 213, pT seed 4: 1,451) are the worst of their seeds; the conclusion holds without them (section 1).

## Table 1: 1 sigma on the 12,126 test tracks (all |eta|, all pT) and the 100 cells

| row | DSP | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] | W/T/L vs U0 | W/T/L vs U0 + NN2 |
|---|---|---|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 392 | 147.1 | 1.650 | 0.671 | 3.72 | 21.85 | reference | 0/45.4/54.6 |
| U1 both sensors, 2 steps | 758 | 141.1 | 1.633 | 0.678 | 3.50 | 21.62 | 36/63/1 | 7.2/78/14.8 |
| U2 = U1 + one chi2 removal + 1 step | 1137 | 112.2 | 1.486 | 0.519 | 3.02 | 20.13 | 73/27/0 | 52.2/45.4/2.4 |
| U3 = U2 + 0-DSP LUT | 1137 | 104.5 | 1.479 | 0.466 | 2.48 | 20.14 | 71/29/0 | 59.8/40.2/0 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 587 | 133.8 | 1.595 | 0.602 | 3.52 | 21.29 | 56/44/0 | 0/86.6/13.4 |
| U4 one hit per layer/disk (lower), U2 recipe | 862 | 121.1 | 1.440 | 0.542 | 3.17 | 18.67 | 74/26/0 | 30.6/65.8/3.6 |
| U4b = U4 + upper hits of the kept slots | 1412 | 103.3 | 1.349 | 0.471 | 2.82 | 17.67 | 80/20/0 | 62.2/37.8/0 |
| R2 converged robust fit, both sensors (not FPGA) | n/a | 110.5 | 1.481 | 0.510 | 2.99 | 20.03 | 73/27/0 | 53/46/1 |
| R2 + LUT (not FPGA) | n/a | 102.7 | 1.478 | 0.457 | 2.44 | 20.01 | 72/28/0 | 60.4/39.6/0 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | n/a | 97.0 | 1.441 | 0.431 | 2.33 | 19.56 | 80/20/0 | 63.6/36.4/0 |
| limit: Cramer-Rao, both sensors, calibrated errors + scattering | n/a | 95.1 | 1.323 | 0.384 | 2.29 | 17.57 | n/a | n/a |
| manual-gigafitter plain (= U0) | 392 | 147.1 | 1.650 | 0.671 | 3.72 | 21.85 | n/a | n/a |
| manual-gigafitter + NN2 (16x16 on U0), one net | 1977 | 124.2 ± 1.1 | 1.586 ± 0.003 | 0.549 ± 0.003 | 3.14 ± 0.01 | 21.15 ± 0.06 | 54.6/45.4/0 | n/a |
| manual-gigafitter all three (16x16 on U0), one net | 6377 | 123.9 ± 1.1 | 1.568 ± 0.008 | 0.556 ± 0.017 | 3.13 ± 0.02 | 20.95 ± 0.06 | 56.6/43.4/0 | n/a |
| deck Step 5, one net | 977 | 136.1 ± 1.2 | 1.584 ± 0.011 | 0.587 ± 0.007 | 3.24 ± 0.04 | 21.20 ± 0.13 | 35.3/64.5/0.2 | n/a |

Limit row: 1 sigma of the mixture of the per-track Gaussians (no draws), no W/T/L (not an estimate per track). DSP: lin.py counting, ceil((150 x hits + 60) x steps x 22 / 108); the LUT is 0 DSP; nets: 392 + ceil(multiplies x 22 / 108) per net (NN1 per hit).

- U0 = the lower-sensor 2-step fit of manual-gigafitter; "plain" is its own run output, equal to U0 per track (max |difference| d0 2.9e-5 um, z0 6.2e-7 mm, phi 7.3e-7 mrad, pT 1.1e-4 % of pT, eta 2.5e-6e-4).
- "One net" as in the paper: mean over 5 seeds of the 1σ and of the W/T/L counts (± = standard deviation over seeds); "W/T/L vs U0 + NN2" is the mean over NN2's 5 seeds. The paper's 54.8 cells for NN2 is 54.6 here: different bootstrap random streams.
- R2 rows are reco-study's converged fit (dataset data_recor2), not an FPGA recipe; "R2 chosen + LUT" picks the cluster by chi2 among truth-matched candidate lists (reco-improve), NOT FPGA-realistic, and is on test_disp for all five parameters (z0 included).
- Limit z0 comes from reco-limits' test_disp floors (z0 barely depends on the displacement). The limit uses the kept 6 slots with both sensors; U4 and U4b use more hits, so cells below the limit for them are not a contradiction.

## Table 2: W/T/L per parameter vs U0

| row (W/T/L vs U0, 20 cells each) | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| U1 both sensors, 2 steps | 14/6/0 | 2/17/1 | 10/10/0 | 9/11/0 | 1/19/0 |
| U2 = U1 + one chi2 removal + 1 step | 16/4/0 | 12/8/0 | 16/4/0 | 16/4/0 | 13/7/0 |
| U3 = U2 + 0-DSP LUT | 16/4/0 | 11/9/0 | 16/4/0 | 16/4/0 | 12/8/0 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 14/6/0 | 8/12/0 | 13/7/0 | 13/7/0 | 8/12/0 |
| U4 one hit per layer/disk (lower), U2 recipe | 15/5/0 | 16/4/0 | 14/6/0 | 16/4/0 | 13/7/0 |
| U4b = U4 + upper hits of the kept slots | 16/4/0 | 16/4/0 | 16/4/0 | 16/4/0 | 16/4/0 |
| R2 converged robust fit, both sensors (not FPGA) | 16/4/0 | 13/7/0 | 16/4/0 | 16/4/0 | 12/8/0 |
| R2 + LUT (not FPGA) | 16/4/0 | 12/8/0 | 16/4/0 | 16/4/0 | 12/8/0 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | 17/3/0 | 14/6/0 | 16/4/0 | 17/3/0 | 16/4/0 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 14.2/5.8/0 | 6.8/13.2/0 | 14/6/0 | 12/8/0 | 7.6/12.4/0 |
| manual-gigafitter all three (16x16 on U0), one net | 14.2/5.8/0 | 8.8/11.2/0 | 13/7/0 | 11.4/8.6/0 | 9.2/10.8/0 |
| deck Step 5, one net | 5.8/14/0.2 | 8.4/11.6/0 | 6.7/13.3/0 | 6.7/13.3/0 | 7.7/12.3/0 |

## Table 3: W/T/L per parameter vs U0 + NN2 (manual-gigafitter's NN2, mean over its 5 seeds)

| row (W/T/L vs NN2, 20 cells each) | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 0/5.8/14.2 | 0/13.4/6.6 | 0/6/14 | 0/7.8/12.2 | 0/12.4/7.6 |
| U1 both sensors, 2 steps | 2.2/13.8/4 | 0/17.4/2.6 | 2/13.6/4.4 | 3/14.6/2.4 | 0/18.6/1.4 |
| U2 = U1 + one chi2 removal + 1 step | 12/7.4/0.6 | 7.2/12.8/0 | 11.8/7.4/0.8 | 14.4/4.6/1 | 6.8/13.2/0 |
| U3 = U2 + 0-DSP LUT | 14.8/5.2/0 | 6.8/13.2/0 | 14.8/5.2/0 | 16.4/3.6/0 | 7/13/0 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 0/15.8/4.2 | 0/19.2/0.8 | 0/15/5 | 0/17.4/2.6 | 0/19.2/0.8 |
| U4 one hit per layer/disk (lower), U2 recipe | 4.8/14/1.2 | 7.8/12.2/0 | 5/13.8/1.2 | 5/13.8/1.2 | 8/12/0 |
| U4b = U4 + upper hits of the kept slots | 14/6/0 | 10.2/9.8/0 | 13.4/6.6/0 | 15/5/0 | 9.6/10.4/0 |
| R2 converged robust fit, both sensors (not FPGA) | 12/8/0 | 6.8/13.2/0 | 12/8/0 | 15.2/3.8/1 | 7/13/0 |
| R2 + LUT (not FPGA) | 15/5/0 | 6.8/13.2/0 | 15/5/0 | 16.6/3.4/0 | 7/13/0 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | 15.2/4.8/0 | 8.6/11.4/0 | 15/5/0 | 17/3/0 | 7.8/12.2/0 |

## Table 7: the 100 cells against the limit

15 of the 100 cells are empty (no limit, not counted). The limit is a Gaussian Cramer-Rao bound, not a strict floor for the 1σ of non-Gaussian errors; fits on the same hits (U2, U3, R2, R2 + LUT) are below it in 6 to 10 cells.

| row | cells (of 100) with 1 sigma below the limit | cells with 1 sigma within 10 % above the limit |
|---|---|---|
| U0 lower sensor, 2 steps | 1 | 1 |
| U1 both sensors, 2 steps | 1 | 1 |
| U2 = U1 + one chi2 removal + 1 step | 6 | 28 |
| U3 = U2 + 0-DSP LUT | 7 | 36 |
| U2L lower sensor only, 2 steps + removal + 1 step (reference) | 2 | 0 |
| U4 one hit per layer/disk (lower), U2 recipe | 8 | 9 |
| U4b = U4 + upper hits of the kept slots | 22 | 39 |
| R2 converged robust fit, both sensors (not FPGA) | 9 | 26 |
| R2 + LUT (not FPGA) | 10 | 36 |
| R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp) | 22 | 42 |
| manual-gigafitter plain (= U0) | 1 | 1 |
| manual-gigafitter + NN2 (16x16 on U0), one net | 1 | 3 |
| manual-gigafitter all three (16x16 on U0), one net | 1 | 3 |
| deck Step 5, one net | 0 | 2 |

Full 1σ by |eta| region and by pT group for U0, U2, U3, U4b, NN2, limit: `tables.md` (Tables 5 and 6).

## Neural networks on U2

Runs: NN2 (cfg 2) and all three (cfg 123) on U2, 16x16, lr 3e-3, 8,000 steps, seeds 1-5, five targets = 50 runs, GPU (not checked which), evaluation on CPU (`evaluate_nets.py`, `RI_PROCS=24`; `results_nets.json`). Same 12,126 test tracks and 100 cells, 2000 bootstrap resamples, same bootstrap code as the table above. Rows below the nets come from `upgrade/results_upgrade.json` (U0, U2, U3, U0 + NN2) and `recipe/recipe_fits.npz` (U2F, U3F, per-track errors on the cluster, same tracks).
"One net" = 1σ and W/T/L per seed, mean over the 5 seeds (min-max over seeds in brackets); "5-seed mean prediction" = per-track mean of the 5 seeds' test errors (for pT a relative error, so approximately the error of the mean prediction). W/T/L = this row better / tie / worse; for one net each seed is compared with the matching NN2-on-U0 seed.
DSP = 1,137 (U2) + ceil(multiplies x 22 / 108) per net, five targets, NN1 once per hit at 10.38 hits per track (NN1 576, NN2 2,704, NN3 2,368 multiplies): U2 + NN2 = 1,137 + 5 x 551 = 3,892; U2 + all three = 1,137 + 5 x (1,219 + 551 + 483) = 12,402. Multiply counts, no synthesis. U0 + NN2 1,977 = manual-gigafitter's count (392 + nets on the 6-hit fit).

### 1. Did every run finish, skipped steps

- 50 of 50 runs finished: 50 json, 50 per-track error files, 8,000 of 8,000 steps in every run, no non-finite test error in any of the 50 x 12,126 tracks, no job left on the cluster. A skipped step is a training update dropped because the loss or gradient was non-finite.
- 9 runs have skipped steps (all other 41 have 0): NN2 2 (d0 seed 4: 1, z0 seed 5: 1); all three 7: see table. Total skipped: 2 (NN2), 2,077 (all three) of 8,000 x 25 = 200,000 steps per configuration.

| run | skipped steps | test 1σ | other 4 seeds mean ± sd | rank of 5 (1 = best) | hold-out loss | other 4 mean |
|---|---|---|---|---|---|---|
| NN2 d0 s4 | 1 | 109.8 um | 110.0 ± 2.8 | 3 | 0.7521 | 0.7523 |
| NN2 z0 s5 | 1 | 1.489 mm | 1.498 ± 0.008 | 1 | 0.6211 | 0.6318 |
| all three d0 s5 | 274 | 108.4 um | 105.5 ± 1.9 | 5 | 0.7224 | 0.7081 |
| all three z0 s1 | 1 | 1.485 mm | 1.491 ± 0.008 | 2 | 0.6332 | 0.6164 |
| all three phi s1 | 91 | 0.476 mrad | 0.491 ± 0.010 | 1 | 0.8597 | 0.8830 |
| all three phi s3 | 213 | 0.506 mrad | 0.484 ± 0.006 | 5 | 0.9145 | 0.8693 |
| all three pT s2 | 28 | 2.62 % of pT | 2.65 ± 0.06 | 2 | 0.8441 | 0.8625 |
| all three pT s3 | 19 | 2.64 % of pT | 2.65 ± 0.06 | 3 | 0.8361 | 0.8645 |
| all three pT s4 | 1,451 | 2.73 % of pT | 2.63 ± 0.03 | 5 | 0.9243 | 0.8424 |

- Outliers among their seeds: all three phi s3 (213 skipped; 1σ +3.7 standard deviations of the other seeds above their mean, hold-out loss +5.1) and all three pT s4 (1,451 skipped; +3.3 and hold-out loss +13.0) are the worst seed of their five and clearly off; all three d0 s5 (274 skipped) is the worst of its five but within 1.6 standard deviations. All three phi s1 (91 skipped) is the best seed of its five. The runs with 1 to 28 skipped steps are not outliers (rank 1-3, |z| below 1.2 in 1σ). So skipped steps in the order of hundreds or more went with a worse result in 3 of 4 runs, not in all; the sample is 4 runs, no cause isolated (not investigated: where the non-finite step arises).
- Effect on the one-net mean: without all three pT s4, pT 2.625 % of pT (instead of 2.647); without phi s3, phi 0.484 mrad (instead of 0.488). Neither changes a row comparison below: all three pT stays above U3 (2.48) and U2F (2.44). The 5-seed mean predictions include these runs (not recomputed without them). The skipped runs were not re-run.

### 2. Rows, 1σ on the 12,126 tracks (all |eta|, all pT) and DSP

| row | DSP | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] | cells below limit (of 85) |
|---|---|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 392 | 147.1 | 1.650 | 0.671 | 3.72 | 21.85 | 1 |
| U2 (study B) | 1137 | 112.2 | 1.486 | 0.519 | 3.02 | 20.13 | 6 |
| U3 = U2 + 0-DSP LUT | 1137 | 104.5 | 1.479 | 0.466 | 2.48 | 20.14 | 7 |
| U2F = U2 + field correction (study E) | 1185 | 105.0 | 1.472 | 0.471 | 2.44 | 20.02 | 6 |
| U3F = U2F + LUT (study E) | 1185 | 104.1 | 1.471 | 0.461 | 2.45 | 20.00 | 9 |
| U0 + NN2 (16x16), one net | 1977 | 124.2 | 1.586 | 0.549 | 3.14 | 21.15 | 1 |
| U0 + NN2 (16x16), 5-seed mean prediction | 1977 | 124.2 | 1.570 | 0.542 | 3.10 | 21.08 | 1 |
| U2 + NN2, one net | 3892 | 110.0 (106.9-113.0) | 1.496 (1.489-1.510) | 0.492 (0.482-0.518) | 2.67 (2.61-2.72) | 20.10 (20.04-20.18) | 4.8 (min-max 2-8) |
| U2 + NN2, 5-seed mean prediction | 3892 | 108.3 | 1.499 | 0.487 | 2.60 | 20.07 | 7 |
| U2 + all three, one net | 12402 | 106.1 (103.3-108.4) | 1.490 (1.484-1.502) | 0.488 (0.476-0.506) | 2.65 (2.58-2.73) | 20.20 (20.08-20.36) | 5.4 (min-max 3-9) |
| U2 + all three, 5-seed mean prediction | 12402 | 103.6 | 1.477 | 0.491 | 2.59 | 20.12 | 9 |
| limit (Cramer-Rao, reference) | n/a | 95.1 | 1.323 | 0.384 | 2.29 | 17.57 | n/a |

- 15 of the 100 cells are empty (85 counted for "cells below limit"; the limit is a Gaussian Cramer-Rao reference, not a strict bound; one-net entry = mean over seeds, min-max in brackets).
- One-net U0 + NN2 across seeds: d0 124.2 ± 1.1 um (± = standard deviation over seeds, from study B Table 1).

### 3. W/T/L (100 cells) of the net rows, paired bootstrap 95 % interval

| net row | vs U2 | vs U3 | vs U2F | vs U3F | vs U0 + NN2 (same kind) | vs U0 |
|---|---|---|---|---|---|---|
| U2 + NN2, one net | 7/86/7 (W 5-10, L 4-10) | 0.8/81.4/17.8 (W 0-3, L 16-20) | 0.4/81.6/18 (W 0-2, L 15-20) | 0.2/81.8/18 (W 0-1, L 16-20) | 56.2/43.8/0 (W 53-58, L 0-0) | 74/26/0 (W 72-75, L 0-0) |
| U2 + NN2, 5-seed mean prediction | 12/84/4 | 0/90/10 | 0/91/9 | 1/88/11 | 60/40/0 | 73/27/0 |
| U2 + all three, one net | 9.8/86.2/4 (W 8-13, L 0-7) | 2/86/12 (W 0-4, L 9-17) | 1.4/86.6/12 (W 0-3, L 7-17) | 1.2/85.4/13.4 (W 0-3, L 9-18) | 59/41/0 (W 55-63, L 0-0) | 73/27/0 (W 72-75, L 0-0) |
| U2 + all three, 5-seed mean prediction | 12/88/0 | 3/88/9 | 1/91/8 | 3/87/10 | 63/37/0 | 73/27/0 |

W/T/L per parameter (20 cells each), vs U2:

| net row | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|
| U2 + NN2, one net | 2.4/15.6/2 | 0.4/17.2/2.4 | 2.4/17.4/0.2 | 1.8/16.2/2 | 0/19.6/0.4 |
| U2 + NN2, 5-seed mean prediction | 4/16/0 | 1/17/2 | 4/16/0 | 3/16/1 | 0/19/1 |
| U2 + all three, one net | 3.6/15.8/0.6 | 0.6/18.8/0.6 | 4/15.8/0.2 | 1.6/16.2/2.2 | 0/19.6/0.4 |
| U2 + all three, 5-seed mean prediction | 4/16/0 | 2/18/0 | 4/16/0 | 2/18/0 | 0/20/0 |

vs U3 (U2 + 0-DSP LUT):

| net row | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|
| U2 + NN2, one net | 0.6/14.8/4.6 | 0.2/17.8/2 | 0/16.6/3.4 | 0/12.6/7.4 | 0/19.6/0.4 |
| U2 + NN2, 5-seed mean prediction | 0/17/3 | 0/20/0 | 0/18/2 | 0/16/4 | 0/19/1 |
| U2 + all three, one net | 1.2/16.6/2.2 | 0.6/19/0.4 | 0.2/16.8/3 | 0/14/6 | 0/19.6/0.4 |
| U2 + all three, 5-seed mean prediction | 2/17/1 | 1/19/0 | 0/17/3 | 0/15/5 | 0/20/0 |

- All three vs NN2 on the same U2 (same seed): one net 7/90.8/2.2 (W 5-9, L 1-5); 5-seed mean prediction 4/95/1.
- Bootstrap counts of a single comparison move by about 2 cells with the random stream (study B); the one-net rows average over 5 seeds.

### 4. Reading

- pT against U2: the gain at all |eta| (3.02 to 2.67 % of pT, NN2 one net) is bias removal. Per-cell recomputation, U2 vs NN2 5-seed mean prediction, 1σ [% of pT] / median [% of pT]: endcap 0-30 GeV 4.58 / +3.25 vs 4.60 / +0.12; endcap 30-65 GeV 5.81 / +3.19 vs 6.29 / -0.16; transition 0-30 GeV 1.47 / +1.00 vs 1.48 / +0.09; barrel cells within 0.03 % of pT of U2 (0-30 GeV 0.78 vs 0.81). Only the all-|eta| cells narrow (0-30 GeV 3.30 to 2.72 % of pT), because the |eta|-dependent offset is gone. One NN2 net vs U2 over all 100 cells: 7.2 better / 7.0 worse per seed on average (better 8, 6, 6, 10, 6; worse 6, 10, 9, 6, 4), i.e. 7/86/7 is as often worse as better; pT cells 1.8/16.2/2 (better 2, 2, 1, 2, 2; worse 2, 2, 4, 2, 1). The LUT (U3) and field correction (U2F) remove the same bias at 0 to 48 DSP.
- Against U2 the nets help in d0 and phi (one NN2 net 112.2 to 110.0 um, 0.519 to 0.492 mrad; mean prediction of all three 103.6 um) and in pT (3.02 % of pT to 2.67 with NN2, 2.65 with all three, one net), nearly nothing in z0 (1.486 to 1.49 mm) and eta (20.13 to 20.1e-4). Cells vs U2: one net 7/86/7 (NN2) and 9.8/86.2/4 (all three); the NN2 one net is worse than U2 in 7 cells on average (4-10 over seeds).
- Against U3 and U2F (same 1,137 / 1,185 DSP, no net) the nets do not add: no row has more than 3 cells better than U3, U2F or U3F, and the one-net rows are worse in 12 to 18 cells (L 7-20 over seeds); the mean predictions are worse in 8 to 11 cells. The LUT / field correction fixes what the nets learn from U2 (pT bias and the small-d0 and phi shifts) at 0 to 48 DSP.
- Ensembling matters: 5-seed mean prediction improves d0 (NN2 110.0 to 108.3 um, all three 106.1 to 103.6 um), but costs 5 nets.
- All three vs NN2 on U2 (the same two stages): 7/90.8/2.2 per seed, 4/95/1 for the mean predictions; NN1 + NN3 add 8,510 DSP for d0 gains of 3 to 5 um.
- Against the limit (d0 95.1 um): all three 5-seed mean prediction is 8.5 um above, U3 9.4 um, U3F 9.0 um. Cells below the limit (reference only): all three one net 5.4 (3-9), mean prediction 9; U3F 9.
- Against U0 + NN2 (1,977 DSP) every U2 row with a net is 73-74 / 26-27 / 0 vs U0 and 56-63 cells better than NN2 on U0; but so are U2, U3 and U2F without nets (U2 52.2/45.4/2.4, U3 59.8/40.2/0, U2F 61.2/38.8/0 vs U0 + NN2) at 1,137 to 1,185 DSP.
- Not tested: nets on U3 or U2F (the nets were trained on U2 and U2's predicted sigma; no LUT or field on top); a different learning schedule that avoids the non-finite steps; more seeds.

## What was built (all in this folder, copies on the cluster)

| file | does |
|---|---|
| `dump_upper.py` | `data/{train_disp,hold_disp,test_prompt,test_disp}.npz`: same rows, mirrors, displaced copies as manual-gigafitter/data, 12 slots (lower + upper hits sorted by distance from the origin, `sens` flag), lin.py's numpy fits (U1, U2, U2L, removal slot, largest hit chi2) on the test/hold sets; `data/test_{prompt,disp}_oneper.npz`: one hit per layer/disk set (15 slots) + refs for U4, U4b |
| `gfu.py` | copy of gf.py, extended: variants U0 U1 U2 U2L U4 U4b (`SPEC`), removal under no_grad with a constant mask, nets on 12 slots (NN1 gets `sens`), `--check` parity with lin.py, `--variant`, `--limit` (debug) |
| `fits_upgrade.py` | per-track errors of every variant on both test sets (`fits.npz`), U2 on the 1,397,056 training tracks, U3's LUT (`lut.json`) |
| `ref_rows.py` | same-track checks (`same_tracks.json`), R2 and R2 + LUT rows (LUT refit with the same code as U3), R2 chosen + LUT, per-track limit sigmas (`ref.npz`) |
| `parity.py`, `diag_parity.py` | parity with lin.py per track (`parity.json`); the one-off listing of the worst tracks |
| `evaluate_upgrade.py`, `make_tables.py` | table on the 100 cells and bootstrap (`results_upgrade.json`, `tables.md`) |
| `jobs.txt`, `queue_claim.sh`, `launch.sh` | 50 net runs: NN2 (cfg 2) and all three (cfg 123) on U2, 16x16, lr 3e-3, seeds 1-5, five targets; own `claims/`, `runs/` |
| `evaluate_nets.py` | (run; now also loads U2F, U3F from `../recipe/recipe_fits.npz` and adds U0, U2, U3, U2F, U3F, NN2 rows and W/T/L against them) adds the net rows from `runs/` (one net = mean over seeds; 5-seed mean prediction; W/T/L vs U2, U3, U0, NN2 on U0) -> `results_nets.json`; `make_tables.py` then adds them |
| `run.sh`, `sync.sh`, `pull.sh` | cluster environment, code up, small results down |

Definitions as built:
- U0 lower, 2 Gauss-Newton steps (392 DSP). U1 both sensors, 2 steps (758). U2 = U1 + remove the hit with the largest chi2 if above 11 (lin.py rule, at least 5 hits) + 1 step (1,137). U2L = same with lower hits only (587). U3 = U2 + LUT (1,137, the table is 0 DSP). U4 = U2 recipe on the one-per-layer/disk lower hits (max 9 slots, 862). U4b = U4 + upper hits of the kept slots (max 15 slots, 1,412).
- DSP by lin.py counting: ceil((150 x hits + 60) x steps x 22 / 108), steps counting the removal step; nets: 392 + ceil(multiplies x 22 / 108) per net, NN1 once per hit.
- The seed (FastFit's Kasa circle + z line) always comes from the lower hits of the set; start arc lengths = chords through the hits of the fit set (hits outside the set skipped).
- LUT (U3): median error per (charge of c) x (|eta| bin of 0.2, capped at 13) x (octile of |c|), from the 1,397,056 training tracks' U2 fits (z0: the un-mirrored copies, 698,528 tracks), reco-study's `analyze.py lut()`; test tracks and the holdout are not used. pT is corrected multiplicatively.
- One hit per layer/disk: reco-allhits' `+b 1/layer` set (kept lower hits + the first other-layer/disk lower hit per layer/disk id, first reco candidate); 6.078 lower hits per test track against reco-allhits' 6.08, max 9. There is no upper hit for the added hits anywhere in the repo, so U4b has the upper hits of the kept slots only.
- Nets on U2 (run, see the section above): same places as in gf.py: NN1 per hit (all 12 slots, one more input: sensor flag; radl of an upper hit = its slot's lower value), NN2 after the seed fit on all hits (119 inputs, 34 outputs), NN3 after the removal; loss sigma = U2's predicted sigma x scale. Multiplies per net (16x16): NN1 576, NN2 2,704, NN3 2,368.

## Checks and outcomes

| check | outcome |
|---|---|
| same tracks as the earlier studies | passed: all arrays identical (`same_tracks.json`); lin.json plain 147.0814 um = manual-gigafitter plain 147.0814 um |
| dump: lower hits of the 12-slot arrays vs manual-gigafitter's lower arrays, all four sets | passed: max |diff| 0 cm, no track with a different hit count (train 1,397,056; hold 4,850; test 12,126 x 2) |
| dump: lower hits vs reco_hits.npz; one-per-layer kept hits vs reco_hits.npz | passed (asserted per track); lin.py copy (`fit_odr_info`) vs `lin.fit_odr` on every 97th row: identical to 1e-12 |
| U0 vs manual-gigafitter's per-track output (runs/0_*) | passed: max |diff| d0 2.9e-5 um, z0 6.2e-7 mm, phi 7.3e-7 mrad, pT 1.1e-4 % of pT, eta 2.5e-6e-4 |
| parity U0 vs lin.py (perigee, in the track's σ) | median 2.0e-7 σ, 99th percentile 1.7e-5 σ, max 0.22 σ, 19 tracks above 1e-3 σ |
| parity U1 vs lin.py | median 1.0e-6 σ, 99th percentile 4.1e-5 σ, max 0.20 σ, 21 tracks above 1e-3 σ |
| parity U2 vs lin.py | median 3.9e-5 σ, 99th percentile 0.015 σ, max 115 σ; 1,875 tracks above 1e-3 σ (all removal tracks), 210 above 0.01 σ, 8 above 0.1 σ, 2 above 1 σ (hit chi2 about 2e11 and 3e11: a far outlier, the extra step is a long one and finite differences in lin.py differ from the analytic Jacobian) |
| removal decisions U2 / U2L / U4 / U4b vs lin.py | identical on all 12,126 tracks (removed a hit on 1,933 / 914 / 1,196 / 2,081 tracks) |
| parity U2L, U4, U4b (same fields) | medians 4.3e-6, 7.3e-6, 4.4e-5 σ; 99th percentiles 0.016, 0.012, 0.013 σ; max 26, 32, 37 σ (a few outlier tracks) |
| 1σ from lin.py's perigee fits through the same error code vs torch fits | U0 147.081 / 147.081; U1 141.139 / 141.139; U2 112.172 / 112.185; U2L 133.839 / 133.812; U4 121.078 / 121.069; U4b 103.360 / 103.338 um (d0, `parity.json`) |
| torch vs lin.py 1σ, per parameter (same scoring code, `parity.json`) | U0, U1: identical to 1e-4 %. U2 / U2L / U4 / U4b differ by up to 0.1 % of the 1σ (largest: U2 phi -0.096 %, U2L phi +0.075 %, U2L pT +0.059 %, U2 z0 +0.019 %, U2L d0 -0.020 %, U4b d0 -0.022 %); it comes from the post-removal step (cause not isolated further; a few outlier tracks with very large hit chi2 are one candidate). At the digits shown it changes U2 eta 20.13 vs 20.14e-4, U2L phi 0.602 vs 0.601 mrad, U4 eta 18.67 vs 18.66e-4, U4b d0 103.3 vs 103.4 um. lin.json (reco-study's own scoring) agrees with lin.py's perigee fits to the same level, e.g. U2L d0 133.839 um in both |
| analytic helix Jacobian vs autograd | max relative difference 4.5e-14 |
| LUT code | applied to reco-study's R2 (data_recor2, own training set): d0 102.7 um, z0 1.478 mm, phi 0.4575 mrad, pT 2.44 %, eta 20.01e-4 against the earlier 103, 1.48, 0.457, 2.44, 20.0 |
| R2 without LUT | d0 110.5 um, phi 0.510 mrad, pT 2.99 %, eta 20.03e-4, z0 1.481 mm (earlier: 111, 0.51, 3.0) |
| U2 hit removal rate | 15.9 % of test tracks (1,933 of 12,126); on training tracks 16.0 %; no non-finite fit in 1,397,056 training tracks |
| smoke test, cfg 123 on U2, d0, 300 steps, GPU 1 (L4) | passed: no NaN, 0 skipped updates; loss 0.957 (step 100) to 0.816 (step 300), hold loss 0.792, test d0 1σ 109.7 um (U2 alone 112.2 um); 75 s per 1000 steps (steps 100-300, includes a holdout evaluation every 100); peak GPU memory 3,802 MiB allocated by torch (nvidia-smi samples every 10 s showed up to 3,197 MiB); 26.1 s for the run after loading |
| queue_claim.sh | one throwaway claim run on the CPU with 4 steps: claim made, run written, then deleted; `launch.sh` only syntax-checked (running it starts GPU jobs) |
| evaluate_nets.py | run on manual-gigafitter's own runs (NN2 and all three on U0, label TEST): reproduced the NN2 row exactly (d0 124.219 um); the output was deleted so that it cannot be mistaken for U2 nets |
| evaluate_nets.py on the 50 U2 runs | 50 / 50 runs, 8,000 steps each, no non-finite test error; results_nets.json written (2000 resamples, 24 processes); U0, U2, U3 1σ in it equal results_upgrade.json (d0 147.081, 112.185, 104.531 um); U2F, U3F equal recipe.json (d0 105.0, 104.1 um) |
| W/T/L of NN2 vs U0 against the paper | 54.6 here, 54.8 in the paper (bootstrap random streams differ) |

## Not done, and why

- Nets on U3 / U2F (nets were trained on U2 only). The three all-three runs with hundreds or more skipped steps were not re-run or excluded from the rows; the 5-seed mean predictions include them. No synthesis. Table 1 and `tables.md` (`make_tables.py`) do not yet contain the net rows: they are in the section "Neural networks on U2" and `results_nets.json`.
- The cause of the non-finite training steps (all three, 2,077 of 200,000; NN2 2 of 200,000) was not isolated.
- reco-improve's chi2 cluster choice was not re-implemented (needs truth-matched candidate lists per hit for the training sets); only its stored per-track errors appear, labelled not FPGA-realistic, on test_disp.
- No upper hits for the one-per-layer added hits (no extraction exists); U4 and U4b were built for the test sets only because no LUT or net was asked on them.
- No LUT or nets on U4, U4b, U2L. No fixed-point study; DSP numbers are multiply counts (lin.py counting), not synthesis. U4 / U4b DSP use the maximum slot count (9 / 15); truncating to fewer slots was not fitted.
- The limit is not recomputed for the extra hits of U4 / U4b (reco-allhits has a stated-error limit for them, lower sensor only, not on these rows).
- U3's LUT is one table per target from one training sample; no holdout check of the LUT (the holdout was not used).
- Torch vs lin.py differ by up to 0.1 % of the 1σ for U2 / U2L / U4 / U4b (post-removal step, outlier tracks); not removed, since lin.py's finite-difference step is not the reference for the FPGA recipe either.
- Bootstrap counts carry Monte Carlo noise of about 2 cells for a single row vs U0 (3 random streams, `spread.json`, `spread.py`; the main table uses the first stream; salt runs: `RI_SALT`/`RI_OUT` in `evaluate_upgrade.py`).

## Issues

- The link to lnx4555 dropped repeatedly (ssh timeouts, scp "Connection closed"); every command was retried, no result was affected.
- Bug found and fixed on the way: chord start arc lengths chained through hits outside the fit set (lower-only fits on the interleaved 12 slots gave d0 1σ 6,953 um); fixed in `chords()`, all parity numbers above are after the fix.
- In 2 of 12,126 test tracks U2's result differs from lin.py's by more than 1 σ (outlier hit, see checks). Over all removal tracks the torch and lin.py 1σ differ by up to 0.1 % of the 1σ, which changes the last shown digit of U2 eta, U2L phi, U4 eta and U4b d0 (see checks).
- The verifier's from-source run of lin.one on a ~1,560-row sample per test set (extra removal tracks added) found per-track differences of up to 1.3e6 um in d0 and 2 pi in phi (lin.py scores phi without wrapping) on a few tracks and 1σ differences up to 0.6 % on that small sample (U2L d0 test_prompt 155.98 vs 156.98 um). Not re-run here; the full-sample difference is the 0.1 % above.

## Reproduce

```
bash sync.sh                                   # code up
RS_PROCS=28 bash run.sh dump_upper.py          # ~3 min
bash run.sh ref_rows.py; bash run.sh fits_upgrade.py --procs 24      # ~1 min each
OMP_NUM_THREADS=4 bash run.sh gfu.py data --check; OMP_NUM_THREADS=4 bash run.sh parity.py
RI_PROCS=24 bash run.sh evaluate_upgrade.py; bash pull.sh; python3 make_tables.py
bash launch.sh 6 3                              # the 50 net runs, then: RI_PROCS=24 bash run.sh evaluate_nets.py (~ 10 min); bash pull.sh
```
