# Study E: the best gigafitter without neural networks (field correction inside the both-sensor fit)

Date 2026-12-02. Folder `hls4ml/manual-gigafitter/recipe` (cluster mirror `$O/hls4ml/manual-gigafitter/recipe`, `$O` = `/nfs/cms/tracktrigger/logan/claude_autorun/outerML`). Nothing outside this folder was edited; `upgrade/gfu.py`, `upgrade/fits_upgrade.py`, `upgrade/evaluate_upgrade.py`, `bias/field.py`, `bias/field_table.json`, `../evaluate.py` and `../runs` were imported or read.
1 sigma = (P84.13 - P15.87)/2 of (estimate - truth). Units: d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4. Same 12,126 test tracks in every row (d0, phi, pT, eta on test_disp, z0 on test_prompt). W/T/L = cells (of 100) better / tied / worse, paired bootstrap 95 % interval, 2000 resamples, `evaluate_seeds.py`'s 100 cells (5 parameters x 4 |eta| regions x 5 pT groups); 15 of them are always empty and count as ties, so at most 85 cells can be better. One bootstrap random stream per comparison (study B measured up to about 2 cells of movement for a single row vs U0; not re-measured here). The limit row is a reference, not a bound: stated errors + scattering, 1 sigma of a Gaussian mixture; fits on the same hits fall below it in several cells (Table 7: U2 6, U3 7, U2F 6, U3F 9 of the 85 non-empty cells, up to 11.5 % below: U3F z0 endcap 65-100 GeV 1.282 vs 1.448 mm). Nothing is fitted on a test track: field table = study D's (3 coefficients, training sim hits), LUT = training tracks' U2F fits (1,397,056 tracks; z0: 698,528 un-mirrored).

## Short answer

- U2F (U2 with the field displacement in every Gauss-Newton step, both sensors, recomputed after the removal), 1,185 DSP: d0 105.0 um, z0 1.472 mm, phi 0.471 mrad, pT 2.44 % of pT, eta 20.02e-4. Against U2 (1,137 DSP): 16 / 84 / 0 cells. Against U3 (U2 + LUT, 1,137 DSP): 3 / 95 / 2. U2F ties U3 at +48 DSP and needs no table. It is not a full replacement in the endcap: U2F loses d0 and phi at 30-65 GeV (endcap 1 sigma, U2F vs U3: d0 243.2 vs 240.6 um, phi 1.326 vs 1.292 mrad, pT 4.84 vs 4.76 % of pT).
- U3F (U2F + LUT refitted on U2F's own output), 1,185 DSP: d0 104.1 um, z0 1.471 mm, phi 0.461 mrad, pT 2.45 % of pT, eta 20.00e-4. Against U3: 0 / 100 / 0 (1 sigma differences d0 -0.4 um, phi -0.005 mrad, pT -0.03 % of pT, eta -0.14e-4). Against U2F: 5 / 95 / 0. Against U0 + NN2: 62.2 / 37.8 / 0. U3F is statistically identical to U3 and costs 48 more DSP (1,185 vs 1,137), so it is not ranked above U3; U2F, U3F and U3 form one group of classical rows. Gap of U3F to the limit row: d0 +9.0 um, z0 +0.148 mm, phi +0.077 mrad, pT +0.16 % of pT, eta +2.43e-4 (the limit row is a reference, not a bound: see Table 7).
- The LUT does not help pT any more after the field: U3F pT 2.45 %, U3F without the pT part 2.44 %, U2F 2.44 %; pT cells vs U2F 1 / 19 / 0 (with the pT LUT) and 0 / 20 / 0 (without). What the LUT still adds on U2F is small: d0 and phi 2 / 18 / 0 cells each vs U2F (z0, eta 0 / 20 / 0). All 5 winning cells (d0 and phi, all |eta| and endcap; pT endcap) are at 30-65 GeV (d0 97.6 vs 100.0 um, phi 0.415 vs 0.427 mrad, all |eta|). At 0-30 GeV the difference is a tie in every cell (point estimates d0 238.7 vs 234.7 um, phi 1.268 vs 1.245 mrad, inside the 95 % interval); no sign change is claimed.
- The field removes the pT bias of the plain fit by physics: median pT error at |eta| 2.0-2.4 is 3.70 % of pT for U2, -0.17 for U2F, 0.16 for U3F; in every bin U2F lies between -0.22 and -0.10 % of pT beyond |eta| 0.3 (Table 6).
- Cross-check with study D on the lower sensor: U0F reproduces D's `fix` per track (max |difference| 1e-4 um in d0 and 1e-4 % in pT; 1 sigma d0 140.54 um, pT 3.299 % of pT); U2LFd (D's `fixrm` rule, 3rd step only after a removal) reproduces D's `fixrm` per track (d0 128.38 um, pT 3.082 %). With B's rule (3rd step always) U2LF gives d0 128.17 um, pT 3.084 %. The task text quoted "about 126 um" for the lower-sensor removal row: I get 128.2 to 128.4 um on all 12,126 tracks (D's report: 128.4 um all tracks, 125.3 um on half B).
- Large |z| (Table 9): 4.40 % of all fit hits (4.39 % upper sensor, 4.40 % lower) and 2,789 of 12,126 test tracks (23.0 %, true |eta| from 1.51, median 2.08) have a hit beyond |z| = 225 cm, where study D had no calibration hits, so the field table is extrapolated (the polynomial is held constant beyond 270 cm). On those tracks the field still helps: d0 1 sigma 269.8 -> 233.0 um (U2F - U2 95 % interval [-48.5, -23.6] um), phi 1.459 -> 1.272 mrad ([-0.271, -0.118]), pT 4.47 -> 4.24 % of pT ([-0.335, -0.087]); z0 and eta are ties. Freezing the table at its 225 cm value (U2Fc) is a tie with U2F in all five parameters (d0 235.3 vs 233.0 um, interval [-6.4, 1.4] um), so the extrapolation neither helps nor hurts the 1 sigma. The median pT error on these tracks differs: -0.25 % of pT (U2F) vs -0.12 (U2Fc) vs +3.48 (U2). The endcap gap to U3 is therefore not explained by the extrapolation; its cause was not found. The extrapolated shape beyond 225 cm is not validated against sim hits, only against this tie. (The verifier's 4.3 % of upper-sensor hits is the same quantity; mine is 4.39 % on the fit mask.)
- Field + removal on the lower sensor alone (U2LF, 613 DSP) is a tie with U0 + NN2 (1,977 DSP) in most cells (4 / 90.8 / 5.2). The second sensor is what the 1,185-DSP rows add.

## Table 1: 1 sigma on the 12,126 test tracks (all |eta|, all pT), DSP and W/T/L of the 100 cells

| row | DSP | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] | vs U0 | vs U2 | vs U3 | vs U0 + NN2 |
|---|---|---|---|---|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 392 | 147.1 | 1.650 | 0.671 | 3.72 | 21.85 | reference | 0/28/72 | 0/27/73 | 0/45.4/54.6 |
| U2 both sensors, 2 steps + removal + 1 step | 1137 | 112.2 | 1.486 | 0.519 | 3.02 | 20.13 | 73/27/0 | reference | 0/84/16 | 52.2/45.4/2.4 |
| U3 = U2 + LUT | 1137 | 104.5 | 1.479 | 0.466 | 2.48 | 20.14 | 71/29/0 | 16/84/0 | reference | 59.8/40.2/0 |
| U2F = U2 + field correction | 1185 | 105.0 | 1.472 | 0.471 | 2.44 | 20.02 | 73/27/0 | 16/84/0 | 3/95/2 | 61.2/38.8/0 |
| U3F = U2F + LUT | 1185 | 104.1 | 1.471 | 0.461 | 2.45 | 20.00 | 73/27/0 | 16/84/0 | 0/100/0 | 62.2/37.8/0 |
| U3F without the pT part of the LUT | 1185 | 104.1 | 1.471 | 0.461 | 2.44 | 20.00 | 73/27/0 | 17/83/0 | 1/99/0 | 61.4/38.6/0 |
| U0F = U0 + field (D 'fix') | 410 | 140.5 | 1.647 | 0.623 | 3.30 | 21.83 | 14/86/0 | 1/35/64 | 0/30/70 | 0/59/41 |
| U2LF lower sensor, removal, 3rd step always, + field | 613 | 128.2 | 1.589 | 0.563 | 3.08 | 21.25 | 61/39/0 | 1/47/52 | 0/38/62 | 4/90.8/5.2 |
| U2LFd = D 'fixrm' (3rd step only after a removal) | 613 | 128.4 | 1.589 | 0.563 | 3.08 | 21.25 | 61/39/0 | 1/46/53 | 0/39/61 | 4/91.4/4.6 |
| limit (Cramer-Rao reference, not a strict bound) | n/a | 95.1 | 1.323 | 0.384 | 2.29 | 17.57 | n/a | n/a | n/a | n/a |
| U0 + NN2 (16x16), one net | 1977 | 124.2 ± 1.1 | 1.586 ± 0.003 | 0.549 ± 0.003 | 3.14 ± 0.01 | 21.15 ± 0.06 | 54.6/45.4/0 | 2.4/45.2/52.4 | 0/40.6/59.4 | reference |
| deck Step 5, one net | 977 | 136.1 ± 1.2 | 1.584 ± 0.011 | 0.587 ± 0.007 | 3.24 ± 0.04 | 21.20 ± 0.13 | 35.3/64.5/0.2 | 3.3/42.9/53.8 | 0/38.8/61.2 | 2.0/75.3/22.7 |

W/T/L = cells better / tied / worse (paired bootstrap, 95 % interval, 2000 resamples). 15 of the 100 cells are always empty and count as ties (at most 85 can be better). One-net rows: mean of 1 sigma over the seeds ± standard deviation over seeds; their W/T/L are means over seeds.

## Table 2: W/T/L vs U2F and the pT cells (does the LUT still help after the field?)

| row | all 100 cells vs U2F | pT, 20 cells vs U2F | d0 | z0 | phi | eta |
|---|---|---|---|---|---|---|
| U3F = U2F + LUT | 5/95/0 | 1/19/0 | 2/18/0 | 0/20/0 | 2/18/0 | 0/20/0 |
| U3F without the pT part of the LUT | 4/96/0 | 0/20/0 | 2/18/0 | 0/20/0 | 2/18/0 | 0/20/0 |
| U3 = U2 + LUT | 2/95/3 | 0/19/1 | 1/19/0 | 0/20/0 | 1/18/1 | 0/19/1 |
| U2 both sensors, 2 steps + removal + 1 step | 0/84/16 | 0/14/6 | 0/16/4 | 0/20/0 | 0/15/5 | 0/19/1 |

## Table 3: W/T/L per parameter (20 cells each) vs U3 and vs U0 + NN2

| row | ref | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| U2 both sensors, 2 steps + removal + 1 step | U3 | 0/16/4 | 0/20/0 | 0/14/6 | 0/14/6 | 0/20/0 |
| U2F = U2 + field correction | U3 | 0/19/1 | 0/20/0 | 1/18/1 | 1/19/0 | 1/19/0 |
| U3F = U2F + LUT | U3 | 0/20/0 | 0/20/0 | 0/20/0 | 0/20/0 | 0/20/0 |
| U3F without the pT part of the LUT | U3 | 0/20/0 | 0/20/0 | 0/20/0 | 1/19/0 | 0/20/0 |
| U0F = U0 + field (D 'fix') | U3 | 0/4/16 | 0/10/10 | 0/4/16 | 0/4/16 | 0/8/12 |
| U2LF lower sensor, removal, 3rd step always, + field | U3 | 0/5/15 | 0/12/8 | 0/6/14 | 0/4/16 | 0/11/9 |
| U2 both sensors, 2 steps + removal + 1 step | U0 + NN2 | 12/7.4/0.6 | 7.2/12.8/0 | 11.8/7.4/0.8 | 14.4/4.6/1 | 6.8/13.2/0 |
| U3 = U2 + LUT | U0 + NN2 | 14.8/5.2/0 | 6.8/13.2/0 | 14.8/5.2/0 | 16.4/3.6/0 | 7/13/0 |
| U2F = U2 + field correction | U0 + NN2 | 15/5/0 | 7.2/12.8/0 | 15/5/0 | 16/4/0 | 8/12/0 |
| U3F = U2F + LUT | U0 + NN2 | 15/5/0 | 7.6/12.4/0 | 15/5/0 | 16.6/3.4/0 | 8/12/0 |
| U3F without the pT part of the LUT | U0 + NN2 | 15/5/0 | 7.4/12.6/0 | 15/5/0 | 16/4/0 | 8/12/0 |
| U0F = U0 + field (D 'fix') | U0 + NN2 | 0/8.4/11.6 | 0/14/6 | 0/10/10 | 0/13/7 | 0/13.6/6.4 |
| U2LF lower sensor, removal, 3rd step always, + field | U0 + NN2 | 0.2/17.8/2 | 0/19.2/0.8 | 1.8/16.6/1.6 | 2/18/0 | 0/19.2/0.8 |

## Table 4: 1 sigma per pT group [GeV] (all |eta|)

**d0 [um]**

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 308.3 | 131.9 | 79.4 | 64.3 | 52.2 |
| U2 both sensors, 2 steps + removal + 1 step | 265.7 | 104.3 | 58.2 | 44.6 | 33.8 |
| U3 = U2 + LUT | 238.0 | 98.7 | 59.3 | 44.9 | 33.9 |
| U2F = U2 + field correction | 234.7 | 100.0 | 59.4 | 44.7 | 34.0 |
| U3F = U2F + LUT | 238.7 | 97.6 | 59.3 | 44.5 | 34.0 |
| U0F = U0 + field (D 'fix') | 278.1 | 130.9 | 79.0 | 63.4 | 52.4 |
| U2LF lower sensor, removal, 3rd step always, + field | 269.1 | 121.9 | 73.0 | 57.9 | 49.5 |
| limit (Cramer-Rao reference, not a strict bound) | 214.3 | 90.8 | 53.5 | 41.8 | 33.6 |
| U0 + NN2 (16x16), one net | 253.0 | 122.0 | 73.4 | 57.1 | 47.8 |
| deck Step 5, one net | 261.3 | 128.0 | 79.6 | 64.9 | 53.2 |

**z0 [mm]**

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 2.616 | 1.851 | 1.189 | 1.038 | 0.916 |
| U2 both sensors, 2 steps + removal + 1 step | 2.407 | 1.624 | 1.050 | 0.960 | 0.893 |
| U3 = U2 + LUT | 2.411 | 1.625 | 1.062 | 0.968 | 0.877 |
| U2F = U2 + field correction | 2.397 | 1.613 | 1.056 | 0.963 | 0.893 |
| U3F = U2F + LUT | 2.364 | 1.612 | 1.064 | 0.959 | 0.872 |
| U0F = U0 + field (D 'fix') | 2.606 | 1.852 | 1.195 | 1.040 | 0.916 |
| U2LF lower sensor, removal, 3rd step always, + field | 2.548 | 1.778 | 1.148 | 1.023 | 0.907 |
| limit (Cramer-Rao reference, not a strict bound) | 2.081 | 1.449 | 0.948 | 0.852 | 0.806 |
| U0 + NN2 (16x16), one net | 2.561 | 1.780 | 1.170 | 0.997 | 0.887 |
| deck Step 5, one net | 2.490 | 1.789 | 1.160 | 1.014 | 0.903 |

**phi [mrad]**

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 1.675 | 0.567 | 0.296 | 0.224 | 0.170 |
| U2 both sensors, 2 steps + removal + 1 step | 1.436 | 0.462 | 0.221 | 0.150 | 0.117 |
| U3 = U2 + LUT | 1.270 | 0.416 | 0.219 | 0.150 | 0.120 |
| U2F = U2 + field correction | 1.245 | 0.427 | 0.219 | 0.150 | 0.119 |
| U3F = U2F + LUT | 1.268 | 0.415 | 0.217 | 0.150 | 0.119 |
| U0F = U0 + field (D 'fix') | 1.505 | 0.551 | 0.292 | 0.225 | 0.170 |
| U2LF lower sensor, removal, 3rd step always, + field | 1.447 | 0.512 | 0.269 | 0.204 | 0.162 |
| limit (Cramer-Rao reference, not a strict bound) | 0.998 | 0.362 | 0.190 | 0.141 | 0.113 |
| U0 + NN2 (16x16), one net | 1.376 | 0.511 | 0.274 | 0.196 | 0.157 |
| deck Step 5, one net | 1.370 | 0.527 | 0.288 | 0.219 | 0.168 |

**pT [% of pT]**

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 3.70 | 4.08 | 3.25 | 3.37 | 3.38 |
| U2 both sensors, 2 steps + removal + 1 step | 3.30 | 3.40 | 2.45 | 2.23 | 2.28 |
| U3 = U2 + LUT | 2.54 | 2.87 | 2.25 | 2.21 | 2.31 |
| U2F = U2 + field correction | 2.48 | 2.77 | 2.25 | 2.22 | 2.28 |
| U3F = U2F + LUT | 2.50 | 2.81 | 2.24 | 2.21 | 2.32 |
| U0F = U0 + field (D 'fix') | 2.96 | 3.74 | 3.04 | 3.33 | 3.35 |
| U2LF lower sensor, removal, 3rd step always, + field | 2.87 | 3.47 | 2.76 | 3.03 | 3.20 |
| limit (Cramer-Rao reference, not a strict bound) | 2.16 | 2.58 | 2.15 | 2.17 | 2.32 |
| U0 + NN2 (16x16), one net | 2.95 | 3.58 | 2.90 | 2.97 | 3.18 |
| deck Step 5, one net | 3.00 | 3.63 | 3.00 | 3.29 | 3.31 |

**eta [1e-4]**

| row | 0-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|
| U0 lower sensor, 2 steps | 24.73 | 19.94 | 19.54 | 21.71 | 21.70 |
| U2 both sensors, 2 steps + removal + 1 step | 23.30 | 18.38 | 17.15 | 20.28 | 21.01 |
| U3 = U2 + LUT | 23.26 | 18.39 | 17.15 | 20.28 | 21.01 |
| U2F = U2 + field correction | 22.78 | 18.33 | 17.23 | 20.28 | 21.01 |
| U3F = U2F + LUT | 22.81 | 18.33 | 17.19 | 20.27 | 20.99 |
| U0F = U0 + field (D 'fix') | 24.52 | 20.12 | 19.63 | 21.73 | 21.67 |
| U2LF lower sensor, removal, 3rd step always, + field | 24.26 | 19.63 | 18.83 | 21.33 | 21.59 |
| limit (Cramer-Rao reference, not a strict bound) | 19.57 | 16.27 | 15.49 | 17.45 | 19.10 |
| U0 + NN2 (16x16), one net | 24.22 | 19.61 | 18.69 | 20.67 | 21.45 |
| deck Step 5, one net | 24.08 | 19.63 | 18.62 | 20.98 | 21.53 |

## Table 5: 1 sigma per |eta| region (all pT)

**d0 [um]**

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 63.4 | 124.6 | 319.3 |
| U2 both sensors, 2 steps + removal + 1 step | 45.3 | 98.1 | 277.2 |
| U3 = U2 + LUT | 45.7 | 96.1 | 240.6 |
| U2F = U2 + field correction | 45.1 | 95.3 | 243.2 |
| U3F = U2F + LUT | 45.8 | 95.0 | 239.3 |
| U0F = U0 + field (D 'fix') | 63.1 | 122.5 | 293.4 |
| U2LF lower sensor, removal, 3rd step always, + field | 57.7 | 115.7 | 291.1 |
| limit (Cramer-Rao reference, not a strict bound) | 43.1 | 88.0 | 230.3 |
| U0 + NN2 (16x16), one net | 56.2 | 116.4 | 279.3 |
| deck Step 5, one net | 64.2 | 117.0 | 273.9 |

**z0 [mm]**

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 0.964 | 1.469 | 3.589 |
| U2 both sensors, 2 steps + removal + 1 step | 0.928 | 1.260 | 3.367 |
| U3 = U2 + LUT | 0.930 | 1.271 | 3.389 |
| U2F = U2 + field correction | 0.925 | 1.247 | 3.295 |
| U3F = U2F + LUT | 0.929 | 1.242 | 3.345 |
| U0F = U0 + field (D 'fix') | 0.962 | 1.453 | 3.532 |
| U2LF lower sensor, removal, 3rd step always, + field | 0.945 | 1.399 | 3.470 |
| limit (Cramer-Rao reference, not a strict bound) | 0.824 | 1.128 | 2.884 |
| U0 + NN2 (16x16), one net | 0.933 | 1.419 | 3.501 |
| deck Step 5, one net | 0.945 | 1.404 | 3.471 |

**phi [mrad]**

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 0.234 | 0.515 | 1.761 |
| U2 both sensors, 2 steps + removal + 1 step | 0.174 | 0.404 | 1.502 |
| U3 = U2 + LUT | 0.173 | 0.394 | 1.292 |
| U2F = U2 + field correction | 0.171 | 0.394 | 1.326 |
| U3F = U2F + LUT | 0.173 | 0.395 | 1.296 |
| U0F = U0 + field (D 'fix') | 0.237 | 0.493 | 1.615 |
| U2LF lower sensor, removal, 3rd step always, + field | 0.214 | 0.469 | 1.597 |
| limit (Cramer-Rao reference, not a strict bound) | 0.152 | 0.339 | 1.111 |
| U0 + NN2 (16x16), one net | 0.206 | 0.483 | 1.518 |
| deck Step 5, one net | 0.227 | 0.486 | 1.481 |

**pT [% of pT]**

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 2.09 | 3.08 | 6.17 |
| U2 both sensors, 2 steps + removal + 1 step | 1.49 | 2.49 | 4.99 |
| U3 = U2 + LUT | 1.49 | 2.33 | 4.76 |
| U2F = U2 + field correction | 1.48 | 2.32 | 4.84 |
| U3F = U2F + LUT | 1.49 | 2.30 | 4.74 |
| U0F = U0 + field (D 'fix') | 2.07 | 3.00 | 5.87 |
| U2LF lower sensor, removal, 3rd step always, + field | 1.91 | 2.79 | 5.80 |
| limit (Cramer-Rao reference, not a strict bound) | 1.45 | 2.26 | 4.28 |
| U0 + NN2 (16x16), one net | 1.91 | 2.96 | 5.85 |
| deck Step 5, one net | 2.08 | 2.94 | 5.56 |

**eta [1e-4]**

| row | barrel | transition | endcap |
|---|---|---|---|
| U0 lower sensor, 2 steps | 22.00 | 18.80 | 24.43 |
| U2 both sensors, 2 steps + removal + 1 step | 21.07 | 15.83 | 23.06 |
| U3 = U2 + LUT | 21.06 | 15.86 | 23.07 |
| U2F = U2 + field correction | 21.07 | 15.59 | 22.77 |
| U3F = U2F + LUT | 21.07 | 15.59 | 22.77 |
| U0F = U0 + field (D 'fix') | 21.97 | 18.65 | 24.59 |
| U2LF lower sensor, removal, 3rd step always, + field | 21.55 | 17.97 | 24.37 |
| limit (Cramer-Rao reference, not a strict bound) | 18.77 | 14.24 | 19.39 |
| U0 + NN2 (16x16), one net | 21.19 | 18.19 | 24.29 |
| deck Step 5, one net | 21.48 | 18.05 | 24.14 |

## Table 6: median pT error [% of pT] per true |eta| bin (test_disp, all pT)

| row | 0-0.3 | 0.3-0.6 | 0.6-0.9 | 0.9-1.2 | 1.2-1.6 | 1.6-2 | 2-2.4 |
|---|---|---|---|---|---|---|---|
| n tracks | 1536 | 1547 | 1449 | 1443 | 2024 | 1889 | 1880 |
| U0 lower sensor, 2 steps | -0.20 | -0.05 | 0.14 | 0.63 | 1.53 | 2.95 | 3.41 |
| U2 both sensors, 2 steps + removal + 1 step | -0.15 | 0.02 | 0.21 | 0.57 | 1.44 | 3.00 | 3.70 |
| U2F = U2 + field correction | -0.18 | -0.12 | -0.20 | -0.13 | -0.10 | -0.22 | -0.17 |
| U3F = U2F + LUT | -0.02 | -0.00 | -0.03 | 0.01 | 0.03 | 0.03 | 0.16 |

## Table 7: the 100 cells against the limit row (15 empty cells have no limit)

The limit row is a model-dependent reference (stated errors + scattering, 1 sigma of a Gaussian mixture), not a strict bound: fits fall below it in the cells counted in column 2. Largest: U3F z0 endcap 65-100 GeV 1.282 vs 1.448 mm (-11.5 %), pT transition 0-30 GeV 1.334 vs 1.433 % of pT (-6.9 %).

| row | cells with 1 sigma below the limit | cells within 10 % above the limit |
|---|---|---|
| U0 lower sensor, 2 steps | 1 | 1 |
| U2 both sensors, 2 steps + removal + 1 step | 6 | 28 |
| U3 = U2 + LUT | 7 | 36 |
| U2F = U2 + field correction | 6 | 36 |
| U3F = U2F + LUT | 9 | 35 |
| U0F = U0 + field (D 'fix') | 1 | 1 |
| U2LF lower sensor, removal, 3rd step always, + field | 2 | 3 |
| U0 + NN2 (16x16), one net | 1 | 3 |

## Table 8: DSP (lin.py counting + study D's field count)

| row | fit DSP | field correction DSP | total |
|---|---|---|---|
| U0 lower sensor, 2 steps | 392 | 0 | 392 |
| U2 both sensors, 2 steps + removal + 1 step | 1137 | 0 | 1137 |
| U3 = U2 + LUT | 1137 | 0 | 1137 |
| U0F = U0 + field (D 'fix') | 392 | 18 | 410 |
| U2LF lower sensor, removal, 3rd step always, + field | 587 | 26 | 613 |
| U2F = U2 + field correction | 1137 | 48 | 1185 |
| U3F = U2F + LUT | 1137 | 48 | 1185 |

## Table 9: hits beyond |z| = 225 cm and the field correction on those tracks (U2F vs U2, test_disp; z0 from test_prompt)

Fit hits beyond 225 cm: 4.40 % of all (upper sensor 4.39 %, lower 4.40 %); 2789 of 12126 tracks (23.0 %) have at least one; true |eta| of those tracks: min 1.51, median 2.08.

| tracks | parameter | U2 | U2F (as built) | U2Fc (table frozen beyond 225 cm) | U2F - U2, 95 % interval | U2F - U2Fc, 95 % interval |
|---|---|---|---|---|---|---|
| with a hit beyond 225 cm | d0 [um] | 269.8 | 233.0 | 235.3 | [-48.5, -23.6] | [-6.4, 1.44] |
| with a hit beyond 225 cm | z0 [mm] | 3.443 | 3.370 | 3.362 | [-0.161, 0.0237] | [-0.0246, 0.0549] |
| with a hit beyond 225 cm | phi [mrad] | 1.459 | 1.272 | 1.270 | [-0.271, -0.118] | [-0.0285, 0.0198] |
| with a hit beyond 225 cm | pT [% of pT] | 4.47 | 4.24 | 4.25 | [-0.335, -0.0865] | [-0.051, 0.0439] |
| with a hit beyond 225 cm | eta [1e-4] | 23.03 | 22.57 | 22.51 | [-1.05, 0.0875] | [-0.201, 0.206] |
| none beyond 225 cm | d0 [um] | 80.8 | 77.7 | 77.7 | [-4.66, -0.956] | [-1.46e-06, 0.000116] |
| none beyond 225 cm | z0 [mm] | 1.184 | 1.175 | 1.175 | [-0.0177, 0.00032] | [-1.25e-08, 4.17e-10] |
| none beyond 225 cm | phi [mrad] | 0.342 | 0.326 | 0.326 | [-0.0237, -0.00757] | [-8.02e-08, 1.81e-07] |
| none beyond 225 cm | pT [% of pT] | 2.33 | 2.10 | 2.10 | [-0.272, -0.186] | [-2.12e-07, 7.26e-08] |
| none beyond 225 cm | eta [1e-4] | 19.40 | 19.28 | 19.28 | [-0.239, 0.0108] | [-1.12e-08, 3.03e-08] |

U2Fc = the same fit with beta(min(|z|, 225 cm)). Intervals: paired bootstrap of the 1 sigma difference over the tracks of the group, 1000 resamples. `zlarge.py` -> `zlarge.json`.

## What was built

| file | does |
|---|---|
| `rfit.py` | the field fit (`fit_field`, uses `gfu.py`'s seed, chords, `gn`, `chi_hits`, `normal`, and `bias/field.py`'s `delta_closed`, `tables`) for U0F, U2LF, U2LFd, U2F; per-track errors, c, eta, removal flag, predicted sigmas of every variant on test_prompt and test_disp; U2F on 1,397,056 train_disp tracks; U3F's LUT (`fits_upgrade.fit_lut` / `apply_lut`, same code as U3) -> `lut_f.json`, `recipe_fits.npz` (cluster only); `--check` -> `check.json` |
| `rev.py` | the 100-cell table and bootstrap through `evaluate_upgrade.py`'s `cell_s68`, `limit_cells`, `task`, `load_rows`; DSP; median pT error per |eta| bin -> `recipe_raw.json` |
| `make_tables.py` | `recipe.json` (all numbers: 1 sigma per cell, mean W/T/L, DSP, track counts, checks) and `tables.md` (runs locally) |
| `zlarge.py` | hits beyond 225 cm; U2, U2F, U2Fc on test tracks, grouped by a hit beyond 225 cm -> `zlarge.json` |
| `run.sh`, `sync.sh`, `pull.sh` | cluster environment (CUDA_VISIBLE_DEVICES empty, 1 thread per process), code up, json and logs down |

Definitions as built:
- Field fit: seed and chord start arc lengths as U2 (lower hits). Every Gauss-Newton step fits h - delta, delta = first-order field displacement at the step's starting helix (3 coefficients, beta(|z|) = a1 u^2 + a2 u^4 + a3 u^6, u = min(|z|, 270 cm) / 100 cm, B_eff = 3.811 T (1 + beta); a = -0.01224, 0.00139, -0.00028), computed per fit hit (both sensors for U2F). Removal: chi2 of every hit of the fit set on the field-corrected hits at the helix after step 2; drop the largest if above 11 (at least 5 hits); one more step with delta recomputed on the kept hits. Final covariance and predicted sigma from the normal matrix on the corrected kept hits (as study D's `gf_fixed.py`).
- U2F, U2LF take the 3rd step on every track (study B's U2, U2L). U2LFd takes it only on tracks with a removed hit (study D's `fixrm`). U0F = 2 steps with the field.
- U3F = U2F with the LUT: median error per (charge of c) x (|eta| bin of 0.2, capped at 13) x (octile of |c|) from U2F's training fits, c and eta from the U2F fit; pT corrected multiplicatively. U3F without the pT part: the same table for d0, z0, phi, eta and U2F's pT.
- Removal rates: U2F 15.8 % of test tracks and 15.9 % of training tracks (U2: 15.9 % of test); no non-finite error in 1,397,056 training tracks nor in any test row.
- DSP: lin.py counting ceil((150 x hits + 60) x steps x 22 / 108) for the fit (U0 392, U2L 587, U2 1,137) + study D's field count: per field evaluation 6 per hit (1 table interpolation + 5 multiplications) + 6 per track, x 22 / 108 (D: 42 per evaluation on 6 hits, 18 DSP for 2 evaluations). Evaluations: seed, after step 1, after step 2 (the chi2 of the removal and step 3 use the same delta, since step 3 starts at that helix); both sensors = 12 hits, 78 per evaluation, 234 for three, 48 DSP. U0F +18 (2 evaluations, 6 hits), U2LF +26 (3, 6 hits), U2F and U3F +48. Total U2F 1,185; the LUT is 0 DSP. Multiplication estimates, not synthesis; sin, cos and division are not counted (as in D).

## Checks and outcomes

| check | outcome |
|---|---|
| beta = 0 (all three coefficients zero) U2F vs U2, per track, test_prompt and test_disp | passed: max |difference| of the perigee 0.0, of the predicted sigmas (relative) 0.0, of every error 0.0; same removal decision on every track |
| beta = 0 U0F vs U0 | passed, all zeros as above |
| U2 and U0 of this run vs `upgrade/fits.npz` (study B's stored errors) | passed: max |difference| 0.0 in all five parameters |
| U0F vs study D's stored per-track errors (`bias/data/fix_*_reco.npz`, D's own 6-slot code path) | passed: max |difference| d0 1.6e-4 um, z0 4.4e-7 mm, phi 6.5e-7 mrad, pT 9.8e-5 % of pT, eta 7.7e-6e-4; no track differs by more than 1e-3 of the 1 sigma; 1 sigma identical to 9 digits (test_disp d0 140.5392, pT 3.29945) |
| U2LFd vs D's stored `fixrm` errors | passed: max |difference| d0 1.7e-3 um, z0 1.8e-5 mm, phi 1.4e-5 mrad, pT 3.3e-6 % of pT, eta 5.4e-4e-4; no track above 1e-3 of the 1 sigma (test_disp d0 128.3771, pT 3.08212) |
| U0, U2, U3, NN2 rows vs study B's table | reproduced: U0 147.1 / 1.650 / 0.671 / 3.72 / 21.85, U2 112.2 / 1.486 / 0.519 / 3.02 / 20.13, U3 104.5 / 1.479 / 0.466 / 2.48 / 20.14, NN2 124.2 ± 1.1, W/T/L U2 vs U0 73/27/0, U3 vs U0 71/29/0 (same numbers as study B's Table 1; same bootstrap streams) |
| same tracks | 12,126 in every row (asserted per row and parameter) |
| LUT fitted on training tracks only | yes (1,397,056 / 698,528 tracks); no test track, no holdout track in any fit; the field table was calibrated by study D on the first 43,658 train_disp rows' sim hits |

## Not done, and why

- No nets on U2F or U3F (not asked); whether a net still adds anything is open.
- No fixed-point study, no synthesis: DSP are multiplication estimates; the field count follows study D's per-hit formula and assumes the table lookups (2 tables of about 40 entries) are free.
- The field table was not recalibrated for both sensors or for the new fit; it is study D's, calibrated on sim hits of the training tracks (one sensor-agnostic table in |z|). Beyond |z| about 225 cm (D: no calibration hits there) the extrapolation was checked only for the 1 sigma (Table 9: U2F vs table frozen at 225 cm is a tie), not against sim hits.
- No second or third bootstrap stream; single-row counts can move by about 2 cells (study B's measurement). U3F vs U3 = 0 / 100 / 0 and U2F vs U3 = 3 / 95 / 2 are inside that noise. The verifier ran 2 more streams: U3F vs U3 stayed 0 / 100 / 0, U2F vs U3 2/95/2 to 3/95/2 (verifier's numbers, not re-run here).
- No per-region W/T/L tables beyond the per-parameter ones; no study of why the LUT's d0 and phi wins sit at 30-65 GeV (the 0-30 GeV cells are ties).
- Median pT error per |eta| bin shown for U0, U2, U2F, U3F only; no per-bin 1 sigma beyond Tables 4 and 5.

## Issues

- First cluster run flagged "hit removed" as 1.0 for the lower-sensor fits (the flag compared against all 12 slots, upper hits included); fixed (compare against the fit's own mask) and the whole run repeated; the numbers above are from the repeated run. The 1 sigma values did not change.
- The key `n_tracks_diff_gt_1e3_sigma_frac` in `check.json` is the number of tracks whose error differs by more than 1e-3 of the 1 sigma (not a fraction); it is 0 in every entry.
- The U0 + NN2 row W/T/L vs U0 + NN2 is "reference"; deck Step 5 vs U0 + NN2 is 2.0 / 75.3 / 22.7 (mean over the 10 deck nets x 5 NN2 seeds).

## Reproduce

```
bash sync.sh
bash run.sh rfit.py --check --procs 24            # ~3 min, check.json
bash run.sh rfit.py --procs 28                    # ~3 min, recipe_fits.npz, lut_f.json, train_info.json
RI_PROCS=28 bash run.sh rev.py                    # ~10 min, recipe_raw.json
bash run.sh zlarge.py --procs 28                  # ~3 min, zlarge.json
bash pull.sh; python3 make_tables.py              # recipe.json, tables.md
```
