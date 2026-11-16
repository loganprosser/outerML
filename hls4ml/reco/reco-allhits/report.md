# More hits per track: what the fit gains from every layer/disk hit, and what it costs

Scripts: `hits_table.py` (per-hit table with layer/disk ids), `premise.py`, `allfits.py` (all fits, CRLB), `analyze_all.py` (tables, bootstrap, 2-fold LUT, cost), `make_report.py`. Logs: `hits_table.log`, `premise.log`, `allfits.log`, `analyze_all.log`. Raw numbers: `results.json`, `premise.json`; per-track fits `fits_test_prompt.npz`, `fits_test_disp.npz`.

## Short answer
- (b) alone, robust weighted fit (R), stated errors, lower sensor, 12,126 test tracks. "One per layer/disk" is the version an L1 track can carry; plain (b) is the earlier definition. All tracks: d0 123.3 to 110.8 um, z0 1.549 to 1.412 mm, phi 0.547 to 0.489 mrad, pT 3.35 to 3.03 %, eta 20.86 to 18.20 e-4 (about -9 to -13 %). Barrel |eta| < 0.9: 0 to -2.4 %, within the bootstrap noise for d0, phi, pT. Endcap |eta| >= 1.6: -24 to -34 %.
- The Cramer-Rao limit moves with the hits (stated errors, lower sensor, with scattering: d0 124.0 to 109.3 um all tracks, endcap 265.7 to 195.5 um) and the fit follows it. The fit gain is not a fit artefact: the information is in the hits.
- Premise: partly wrong as stated. (b) is not always one new hit per new layer/disk: 513 of 13,792 (b) hits in the test set carry the id of a layer/disk already kept, and 2,706 repeat an id among the (b) hits of the same track. Keeping one per layer/disk removes 5 to 25 % of the (b) gain (all-track R: d0 -10.8 % to -10.2 %, z0 -11.6 % to -8.8 %, eta -14.7 % to -12.8 %; endcap pT -36.4 % to -34.3 %). Official L1 tracks do carry these disks (endcap: 5.80 stubs per track, 98.8 % have >= 2 stubs in one radius band).
- Cost: for the one-per-layer set, max 9 hits, 98.9 % of tracks <= 7, 99.8 % <= 8. DSPs (lin.py model): 8 slots x 2 sensors 1504 versus 1137 today (+367, +32 %); lower sensor only 587 (6 slots) to 770 (8 slots).
- Not done: the full best fit (both sensors, class errors, best-cluster choice) on the new hits. See "What is missing" for why and a transfer estimate.

## 1. Premise check (`premise.py`, `premise.log`, `premise.json`; ids = (subdet, layer/disk, side) of the simhit)
Hit table: 450,135 lower-sensor OT simhits in a band over 93,359 muons; kind 0 kept 323,901, (a) 53,397, (b) 72,825, (c) 12: same counts as reco-overlap/report.md (`hits_table.log`). Kept reco hits are asserted equal to reco_hits.npz.

- Kept hits repeat a layer/disk id in 1 of 12,126 test tracks (so "one hit per band" is already one per layer/disk, up to that track).
- (b) with a reco hit in the test set: 13,792 hits on 6,222 tracks. **513 of them have the (subdet, layer/disk, side) of a hit that is already kept** (a disk crossed in two radius bands, e.g. two rings of the same disk), **and 2,706 repeat an id among the (b) hits of the same track** (my reading: modules of one disk that overlap; not checked module by module). Over all 93,359 muons, 2,504 (b) simhits have a kept id. So the earlier "(b) = different layer/disk" is relative to the kept hit of the band only. The plain "+ (b)" row below adds these second hits, which an L1 track would not carry. The "one per layer/disk" row keeps the first hit per id (kept hits first, then table order = simhit order) and drops the rest: that is the L1-like set.
- Hits per test track (reco hits only):

| subset | variant | mean hits | max | tracks with n hits (3..13) |
|---|---|---|---|---|
| all (12,126) | kept | 5.20 | 6 | 3:1292, 4:1303, 5:3178, 6:6353 |
|  | kept+(b) | 6.34 | 13 | 3:220, 4:142, 5:714, 6:7085, 7:2541, 8:1084, 9:291, 10:41, 11:5, 12:2, 13:1 |
|  | kept+(b) one per layer/disk | 6.08 | 9 | 3:241, 4:136, 5:859, 6:8254, 7:2502, 8:107, 9:27 |
|  | kept+(a)+(b) | 7.16 | 16 | 3:104, 4:158, 5:337, 6:3550, 7:3736, 8:2387, 9:1165, 10:464, 11:155, 12:47, 13:14, 14:7, 15:1, 16:1 |
| barrel |eta|<0.9 (4,532) | kept | 6.00 | 6 | 5:12, 6:4520 |
|  | kept+(b) | 6.14 | 10 | 5:11, 6:4061, 7:312, 8:116, 9:29, 10:3 |
|  | kept+(b) one per layer/disk | 6.13 | 9 | 5:11, 6:4061, 7:329, 8:104, 9:27 |
|  | kept+(a)+(b) | 6.74 | 11 | 5:8, 6:2166, 7:1574, 8:610, 9:142, 10:27, 11:5 |
| transition (3,467) | kept | 5.43 | 6 | 4:3, 5:1961, 6:1503 |
|  | kept+(b) | 6.21 | 11 | 4:1, 5:592, 6:1942, 7:597, 8:285, 9:43, 10:6, 11:1 |
|  | kept+(b) one per layer/disk | 6.02 | 8 | 4:1, 5:592, 6:2213, 7:660, 8:1 |
|  | kept+(a)+(b) | 7.27 | 13 | 5:205, 6:884, 7:1045, 8:731, 9:392, 10:148, 11:47, 12:12, 13:3 |
| endcap |eta|>=1.6 (4,127) | kept | 4.14 | 6 | 3:1292, 4:1300, 5:1205, 6:330 |
|  | kept+(b) | 6.67 | 13 | 3:220, 4:141, 5:111, 6:1082, 7:1632, 8:683, 9:219, 10:32, 11:4, 12:2, 13:1 |
|  | kept+(b) one per layer/disk | 6.06 | 8 | 3:241, 4:135, 5:256, 6:1980, 7:1513, 8:2 |
|  | kept+(a)+(b) | 7.55 | 16 | 3:104, 4:158, 5:124, 6:500, 7:1117, 8:1046, 9:631, 10:289, 11:103, 12:35, 13:11, 14:7, 15:1, 16:1 |

Barrel tracks gain almost nothing (6.00 to 6.13), endcap tracks go from 4.14 to 6.06 (one per layer/disk), close to a full set of 5 disks plus barrel layers.

- Official L1 tracks (gun17: official hybrid tracks, no pileup, pT 2-200 GeV, CMSSW_17_0_0, geometry D121; stubs of the best genuine track per muon from `l1-vs-offline/gun17/fits/jobs_{A,B}.pkl`, bands from the stub's inner-cluster r with extract.slot). The default L1 track keeps 5.74 stubs on average; endcap tracks 5.80 stubs but only 3.9 distinct radius bands, i.e. the L1 tracks do carry the disks that extract.py throws away; no L1 track has two stubs in one layer/disk:

| sample, collection | subset | L1 tracks | stubs per track | distinct radius bands | tracks with >= 2 stubs in one band | tracks with 2 stubs in one layer/disk |
|---|---|---|---|---|---|---|
| A prompt (4-par) | all | 19733 | 5.74 | 4.96 | 46.8 % | 0.0 % |
|  | barrel | 7340 | 5.88 | 5.88 | 0.0 % | 0.0 % |
|  | endcap | 6653 | 5.80 | 3.90 | 98.8 % | 0.0 % |
| A extended (5-par) | all | 19812 | 5.75 | 4.97 | 46.8 % | 0.0 % |
|  | barrel | 7370 | 5.89 | 5.89 | 0.0 % | 0.0 % |
|  | endcap | 6666 | 5.80 | 3.91 | 98.8 % | 0.0 % |
| B prompt (4-par) | all | 19753 | 5.74 | 4.97 | 46.6 % | 0.0 % |
|  | barrel | 7330 | 5.89 | 5.89 | 0.0 % | 0.0 % |
|  | endcap | 6639 | 5.80 | 3.91 | 98.7 % | 0.0 % |
| B extended (5-par) | all | 19804 | 5.75 | 4.98 | 46.7 % | 0.0 % |
|  | barrel | 7369 | 5.90 | 5.90 | 0.0 % | 0.0 % |
|  | endcap | 6642 | 5.80 | 3.91 | 98.7 % | 0.0 % |

Our one-per-layer set has 6.06 hits per endcap track versus 5.80 stubs of L1 tracks (different geometry, pT range and pT >= 1.9 selection, no stub-finding efficiency applied here), so the set is of the same size as what L1 carries but not the same hits.

## 2. Fits (1 sigma = (P84.13 - P15.87)/2; d0, phi, pT, eta on test_disp, z0 on test_prompt; pT in % of true pT)
Same tracks (12,126), 0 failed fits in any variant, hits ordered by distance from the origin, no scattering (mat = 0), stated 3x3 errors, lower sensor, first reco candidate. Baseline W reproduces reco-overlap (146.69 um, 1.647 mm, 0.669 mrad, 3.730 %, 21.83) and its (a) and (a)+(b) rows to the digits shown (`analyze_all.log`). Percentages in brackets are the change against kept. Prompt scoring of all five (the reco-overlap scoring) differs by <= 0.1 % (printed in `analyze_all.log`).

### W (weighted fit, no removal)
| subset (N tracks) | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all (12,126) | kept (today) | 146.7 | 1.647 | 0.6691 | 3.73 | 21.84 |
|  | kept + (a) | 139 (-5.2 %) | 1.483 (-9.9 %) | 0.6426 (-4.0 %) | 3.537 (-5.2 %) | 20.01 (-8.4 %) |
|  | kept + (b) | 135.2 (-7.8 %) | 1.469 (-10.8 %) | 0.6181 (-7.6 %) | 3.376 (-9.5 %) | 19.13 (-12.4 %) |
|  | kept + (b), one per layer/disk (L1-like) | 135.4 (-7.7 %) | 1.51 (-8.3 %) | 0.6203 (-7.3 %) | 3.378 (-9.4 %) | 19.53 (-10.6 %) |
|  | kept + (a) + (b) | 131.2 (-10.6 %) | 1.342 (-18.5 %) | 0.6084 (-9.1 %) | 3.318 (-11.0 %) | 17.96 (-17.7 %) |
| barrel |eta|<0.9 (4,532) | kept (today) | 63.28 | 0.962 | 0.2346 | 2.085 | 21.99 |
|  | kept + (a) | 61.8 (-2.3 %) | 0.9284 (-3.5 %) | 0.2328 (-0.8 %) | 2.086 (+0.0 %) | 21.18 (-3.7 %) |
|  | kept + (b) | 62.79 (-0.8 %) | 0.9447 (-1.8 %) | 0.2349 (+0.1 %) | 2.092 (+0.3 %) | 21.66 (-1.5 %) |
|  | kept + (b), one per layer/disk (L1-like) | 62.76 (-0.8 %) | 0.9452 (-1.7 %) | 0.2349 (+0.1 %) | 2.093 (+0.4 %) | 21.66 (-1.5 %) |
|  | kept + (a) + (b) | 61.34 (-3.1 %) | 0.9079 (-5.6 %) | 0.2334 (-0.5 %) | 2.086 (+0.0 %) | 20.93 (-4.8 %) |
| endcap |eta|>=1.6 (4,127) | kept (today) | 318.3 | 3.585 | 1.761 | 6.174 | 24.43 |
|  | kept + (a) | 297.6 (-6.5 %) | 3.186 (-11.1 %) | 1.668 (-5.3 %) | 5.541 (-10.3 %) | 21.67 (-11.3 %) |
|  | kept + (b) | 260.9 (-18.0 %) | 2.787 (-22.3 %) | 1.428 (-18.9 %) | 4.185 (-32.2 %) | 18 (-26.3 %) |
|  | kept + (b), one per layer/disk (L1-like) | 265.2 (-16.7 %) | 2.888 (-19.5 %) | 1.43 (-18.8 %) | 4.296 (-30.4 %) | 18.95 (-22.4 %) |
|  | kept + (a) + (b) | 250.9 (-21.2 %) | 2.586 (-27.9 %) | 1.413 (-19.7 %) | 4.007 (-35.1 %) | 17.05 (-30.2 %) |

### R (W + drop the worst hit: fitlib.robust, chi2 drop > 11)
Hits dropped: 8.3 % of tracks (kept), 11.0 % (+ (b) 1/layer), 13.2 % (+ (a) + (b)).
| subset (N tracks) | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all (12,126) | kept (today) | 123.3 | 1.549 | 0.5473 | 3.352 | 20.86 |
|  | kept + (a) | 112 (-9.2 %) | 1.359 (-12.3 %) | 0.5057 (-7.6 %) | 3.113 (-7.1 %) | 18.69 (-10.4 %) |
|  | kept + (b) | 110 (-10.8 %) | 1.369 (-11.6 %) | 0.4859 (-11.2 %) | 3 (-10.5 %) | 17.79 (-14.7 %) |
|  | kept + (b), one per layer/disk (L1-like) | 110.8 (-10.2 %) | 1.412 (-8.8 %) | 0.4894 (-10.6 %) | 3.033 (-9.5 %) | 18.2 (-12.8 %) |
|  | kept + (a) + (b) | 103.8 (-15.9 %) | 1.23 (-20.6 %) | 0.4678 (-14.5 %) | 2.876 (-14.2 %) | 16.53 (-20.8 %) |
| barrel |eta|<0.9 (4,532) | kept (today) | 54.59 | 0.9387 | 0.2 | 1.8 | 21.31 |
|  | kept + (a) | 52.97 (-3.0 %) | 0.895 (-4.7 %) | 0.1967 (-1.7 %) | 1.774 (-1.4 %) | 20.32 (-4.7 %) |
|  | kept + (b) | 54.1 (-0.9 %) | 0.916 (-2.4 %) | 0.1983 (-0.8 %) | 1.799 (-0.0 %) | 20.88 (-2.0 %) |
|  | kept + (b), one per layer/disk (L1-like) | 54.08 (-0.9 %) | 0.9161 (-2.4 %) | 0.1986 (-0.7 %) | 1.802 (+0.1 %) | 20.88 (-2.0 %) |
|  | kept + (a) + (b) | 52.68 (-3.5 %) | 0.8668 (-7.7 %) | 0.1958 (-2.1 %) | 1.776 (-1.3 %) | 19.94 (-6.4 %) |
| endcap |eta|>=1.6 (4,127) | kept (today) | 307.2 | 3.455 | 1.689 | 5.947 | 23.71 |
|  | kept + (a) | 270.8 (-11.9 %) | 2.981 (-13.7 %) | 1.531 (-9.3 %) | 5.116 (-14.0 %) | 20.31 (-14.3 %) |
|  | kept + (b) | 229.4 (-25.3 %) | 2.551 (-26.1 %) | 1.246 (-26.2 %) | 3.782 (-36.4 %) | 16.85 (-28.9 %) |
|  | kept + (b), one per layer/disk (L1-like) | 234.6 (-23.6 %) | 2.697 (-21.9 %) | 1.257 (-25.6 %) | 3.908 (-34.3 %) | 17.53 (-26.1 %) |
|  | kept + (a) + (b) | 217.5 (-29.2 %) | 2.287 (-33.8 %) | 1.206 (-28.6 %) | 3.566 (-40.0 %) | 15.44 (-34.9 %) |

### R + LUT (2-fold on the test tracks, NOT the training-set LUT of the best fit)
Median error per charge x |eta| (0.2 bins) x |c| octile, taken from the other half of the test tracks (twin tracks stay together), subtracted (pT multiplicatively). Shows that a bias table keeps the gain; the absolute numbers are not those of the best fit.
| subset (N tracks) | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all (12,126) | kept (today) | 119.8 | 1.597 | 0.5148 | 2.943 | 21.3 |
|  | kept + (a) | 109.3 (-8.8 %) | 1.405 (-12.0 %) | 0.4791 (-6.9 %) | 2.722 (-7.5 %) | 19.12 (-10.2 %) |
|  | kept + (b) | 103.4 (-13.7 %) | 1.398 (-12.5 %) | 0.443 (-13.9 %) | 2.473 (-16.0 %) | 18.25 (-14.3 %) |
|  | kept + (b), one per layer/disk (L1-like) | 105.6 (-11.8 %) | 1.451 (-9.2 %) | 0.4521 (-12.2 %) | 2.524 (-14.2 %) | 18.74 (-12.0 %) |
|  | kept + (a) + (b) | 96.33 (-19.6 %) | 1.268 (-20.6 %) | 0.4172 (-19.0 %) | 2.355 (-20.0 %) | 16.91 (-20.6 %) |
| barrel |eta|<0.9 (4,532) | kept (today) | 55.83 | 0.9585 | 0.2074 | 1.822 | 21.71 |
|  | kept + (a) | 53.74 (-3.7 %) | 0.916 (-4.4 %) | 0.2045 (-1.4 %) | 1.769 (-2.9 %) | 20.56 (-5.3 %) |
|  | kept + (b) | 56.01 (+0.3 %) | 0.9334 (-2.6 %) | 0.2062 (-0.5 %) | 1.82 (-0.1 %) | 21.31 (-1.9 %) |
|  | kept + (b), one per layer/disk (L1-like) | 56.03 (+0.4 %) | 0.9345 (-2.5 %) | 0.2068 (-0.3 %) | 1.819 (-0.2 %) | 21.36 (-1.6 %) |
|  | kept + (a) + (b) | 53.72 (-3.8 %) | 0.883 (-7.9 %) | 0.2015 (-2.9 %) | 1.761 (-3.4 %) | 20.28 (-6.6 %) |
| endcap |eta|>=1.6 (4,127) | kept (today) | 275.1 | 3.492 | 1.523 | 5.741 | 24.08 |
|  | kept + (a) | 244.7 (-11.0 %) | 2.995 (-14.2 %) | 1.372 (-9.9 %) | 5.028 (-12.4 %) | 20.62 (-14.3 %) |
|  | kept + (b) | 198.6 (-27.8 %) | 2.564 (-26.6 %) | 1.034 (-32.1 %) | 3.607 (-37.2 %) | 17.13 (-28.9 %) |
|  | kept + (b), one per layer/disk (L1-like) | 204.9 (-25.5 %) | 2.714 (-22.3 %) | 1.084 (-28.8 %) | 3.753 (-34.6 %) | 18.14 (-24.7 %) |
|  | kept + (a) + (b) | 187.7 (-31.8 %) | 2.329 (-33.3 %) | 1.003 (-34.1 %) | 3.41 (-40.6 %) | 15.73 (-34.7 %) |

### By pT group (R, kept versus (b) one per layer/disk; ratios)
| pT group | N | kept d0 | + (b) 1/layer d0 | ratio | z0 ratio | phi ratio | pT ratio | eta ratio |
|---|---|---|---|---|---|---|---|---|
| pT 0-30 GeV | 4141 | 282.3 | 249.9 | 0.885 | 0.873 | 0.868 | 0.883 | 0.854 |
| pT 30-65 GeV | 3735 | 116.6 | 101.4 | 0.870 | 0.866 | 0.878 | 0.846 | 0.831 |
| pT 65-100 GeV | 1971 | 71.1 | 66.3 | 0.932 | 0.953 | 0.946 | 0.933 | 0.931 |
| pT 100-135 GeV | 1213 | 55.66 | 55.78 | 1.002 | 0.988 | 0.991 | 0.988 | 0.981 |
| pT 135-inf GeV | 1066 | 46.02 | 45.4 | 0.987 | 0.967 | 0.997 | 0.995 | 0.973 |

The gain sits below 100 GeV (endcap tracks and scattering-dominated bins); above 100 GeV it is 0 to 4 %.

## 3. Cramer-Rao limit (`allfits.py`, fitlib.wfit sigma at the simhit positions, as reco-hitmodel/crlb.py)
Stated errors, lower sensor only, hits chosen as in each variant. Not the class-error limit of crlb_summary.json (92.98 / 1306 / 0.375 / 2.216 / 17.35): that needs class errors and both sensors for the added hits, which I do not have (see below). 1 sigma of 20 normal draws per track, as crlb.summary.

With scattering (Highland kinks, radL from ph2_radL):
| subset | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all | kept (today) | 124 | 1487 | 0.4766 | 3.254 | 19.08 |
|  | kept + (a) | 114.8 (-7.5 %) | 1311 (-11.8 %) | 0.4447 (-6.7 %) | 3.015 (-7.4 %) | 17.26 (-9.6 %) |
|  | kept + (b) | 108.5 (-12.5 %) | 1307 (-12.1 %) | 0.4058 (-14.9 %) | 2.676 (-17.8 %) | 16.36 (-14.3 %) |
|  | kept + (b), one per layer/disk (L1-like) | 109.3 (-11.8 %) | 1332 (-10.4 %) | 0.4118 (-13.6 %) | 2.713 (-16.6 %) | 16.73 (-12.4 %) |
|  | kept + (a) + (b) | 102.2 (-17.6 %) | 1185 (-20.3 %) | 0.3888 (-18.4 %) | 2.554 (-21.5 %) | 15.1 (-20.9 %) |
| barrel |eta|<0.9 | kept (today) | 70.24 | 863.8 | 0.2411 | 2.398 | 19.64 |
|  | kept + (a) | 67.74 (-3.6 %) | 814.9 (-5.7 %) | 0.2338 (-3.0 %) | 2.33 (-2.9 %) | 18.85 (-4.1 %) |
|  | kept + (b) | 70.11 (-0.2 %) | 844.7 (-2.2 %) | 0.2424 (+0.6 %) | 2.381 (-0.7 %) | 19.4 (-1.2 %) |
|  | kept + (b), one per layer/disk (L1-like) | 70.07 (-0.2 %) | 850.6 (-1.5 %) | 0.2408 (-0.1 %) | 2.407 (+0.3 %) | 19.32 (-1.7 %) |
|  | kept + (a) + (b) | 67.2 (-4.3 %) | 797.8 (-7.6 %) | 0.2368 (-1.8 %) | 2.314 (-3.5 %) | 18.66 (-5.0 %) |
| endcap |eta|>=1.6 | kept (today) | 265.7 | 3200 | 1.281 | 5.37 | 20.9 |
|  | kept + (a) | 242.3 (-8.8 %) | 2755 (-13.9 %) | 1.169 (-8.7 %) | 4.764 (-11.3 %) | 18.1 (-13.4 %) |
|  | kept + (b) | 190.3 (-28.4 %) | 2348 (-26.6 %) | 0.8534 (-33.4 %) | 3.367 (-37.3 %) | 14.82 (-29.1 %) |
|  | kept + (b), one per layer/disk (L1-like) | 195.5 (-26.4 %) | 2451 (-23.4 %) | 0.8779 (-31.5 %) | 3.463 (-35.5 %) | 15.56 (-25.5 %) |
|  | kept + (a) + (b) | 181.9 (-31.5 %) | 2122 (-33.7 %) | 0.8224 (-35.8 %) | 3.217 (-40.1 %) | 13.53 (-35.3 %) |

Without scattering:
| subset | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all | kept (today) | 110.6 | 1463 | 0.4118 | 3.131 | 18.66 |
|  | kept + (a) | 99.36 (-10.1 %) | 1283 (-12.3 %) | 0.373 (-9.4 %) | 2.851 (-9.0 %) | 16.71 (-10.4 %) |
|  | kept + (b) | 94.57 (-14.5 %) | 1276 (-12.8 %) | 0.3417 (-17.0 %) | 2.497 (-20.3 %) | 15.75 (-15.6 %) |
|  | kept + (b), one per layer/disk (L1-like) | 95.78 (-13.4 %) | 1303 (-11.0 %) | 0.3486 (-15.3 %) | 2.55 (-18.6 %) | 16.16 (-13.4 %) |
|  | kept + (a) + (b) | 86.53 (-21.7 %) | 1150 (-21.4 %) | 0.3181 (-22.7 %) | 2.34 (-25.3 %) | 14.39 (-22.9 %) |
| barrel |eta|<0.9 | kept (today) | 65.28 | 861.3 | 0.218 | 2.329 | 19.53 |
|  | kept + (a) | 62.15 (-4.8 %) | 811.6 (-5.8 %) | 0.2088 (-4.2 %) | 2.25 (-3.4 %) | 18.74 (-4.0 %) |
|  | kept + (b) | 64.93 (-0.5 %) | 841.7 (-2.3 %) | 0.2179 (-0.0 %) | 2.311 (-0.8 %) | 19.3 (-1.2 %) |
|  | kept + (b), one per layer/disk (L1-like) | 64.91 (-0.6 %) | 847.3 (-1.6 %) | 0.2173 (-0.3 %) | 2.335 (+0.3 %) | 19.21 (-1.7 %) |
|  | kept + (a) + (b) | 61.3 (-6.1 %) | 795.1 (-7.7 %) | 0.2108 (-3.3 %) | 2.232 (-4.1 %) | 18.52 (-5.2 %) |
| endcap |eta|>=1.6 | kept (today) | 236.8 | 3134 | 1.14 | 5.236 | 20.16 |
|  | kept + (a) | 207 (-12.6 %) | 2667 (-14.9 %) | 1.004 (-11.9 %) | 4.575 (-12.6 %) | 17.13 (-15.0 %) |
|  | kept + (b) | 156 (-34.1 %) | 2249 (-28.2 %) | 0.6864 (-39.8 %) | 3.092 (-40.9 %) | 13.78 (-31.7 %) |
|  | kept + (b), one per layer/disk (L1-like) | 161.7 (-31.7 %) | 2360 (-24.7 %) | 0.7152 (-37.3 %) | 3.237 (-38.2 %) | 14.62 (-27.5 %) |
|  | kept + (a) + (b) | 142.9 (-39.7 %) | 2016 (-35.7 %) | 0.6352 (-44.3 %) | 2.869 (-45.2 %) | 12.39 (-38.5 %) |

The limit moves by about as much as the fit does: all tracks, fit R / limit with scattering for d0 is 0.99 for kept and 1.01 with (b) one per layer/disk (limit and fit use the same hit set; the limit is at the simhit positions with no cluster noise, so the fit sits near it for both sets). Barrel: the limit does not move (d0 70.2 to 70.1 um); endcap: -26 % in d0, -23 % in z0, -31 % in phi (one per layer/disk, with scattering).

## 4. Paired bootstrap (1000 resamplings of tracks, ratio of 1 sigma, variant / kept, point [2.5 %, 97.5 %])
Same resampled tracks for numerator and denominator; the 0.7 % statistical error of one 1 sigma on 12k tracks quoted in reco-hitmodel is much smaller than the gaps below except in the barrel.

### W
| subset | variant | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|---|
| all | kept + (b), one per layer/disk (L1-like) | 0.923 [0.899, 0.944] | 0.917 [0.897, 0.932] | 0.927 [0.899, 0.956] | 0.906 [0.890, 0.924] | 0.894 [0.880, 0.908] |
|  | kept + (b) | 0.922 [0.899, 0.944] | 0.892 [0.875, 0.909] | 0.924 [0.895, 0.953] | 0.905 [0.887, 0.923] | 0.876 [0.860, 0.890] |
|  | kept + (a) + (b) | 0.894 [0.868, 0.916] | 0.815 [0.796, 0.833] | 0.909 [0.879, 0.939] | 0.890 [0.868, 0.908] | 0.823 [0.806, 0.838] |
| barrel |eta|<0.9 | kept + (b), one per layer/disk (L1-like) | 0.992 [0.980, 1.000] | 0.983 [0.971, 0.992] | 1.001 [0.990, 1.009] | 1.004 [0.995, 1.012] | 0.985 [0.977, 0.997] |
|  | kept + (b) | 0.992 [0.981, 1.001] | 0.982 [0.970, 0.991] | 1.001 [0.990, 1.009] | 1.003 [0.993, 1.010] | 0.985 [0.977, 0.997] |
|  | kept + (a) + (b) | 0.969 [0.950, 0.989] | 0.944 [0.923, 0.959] | 0.995 [0.975, 1.016] | 1.000 [0.977, 1.019] | 0.952 [0.934, 0.969] |
| endcap |eta|>=1.6 | kept + (b), one per layer/disk (L1-like) | 0.833 [0.797, 0.864] | 0.805 [0.781, 0.838] | 0.812 [0.774, 0.851] | 0.696 [0.661, 0.733] | 0.776 [0.743, 0.798] |
|  | kept + (b) | 0.820 [0.783, 0.849] | 0.777 [0.747, 0.807] | 0.811 [0.770, 0.847] | 0.678 [0.644, 0.712] | 0.737 [0.709, 0.763] |
|  | kept + (a) + (b) | 0.788 [0.749, 0.819] | 0.721 [0.690, 0.753] | 0.803 [0.763, 0.839] | 0.649 [0.615, 0.679] | 0.698 [0.668, 0.721] |

### R
| subset | variant | d0 | z0 | phi | pT | eta |
|---|---|---|---|---|---|---|
| all | kept + (b), one per layer/disk (L1-like) | 0.898 [0.877, 0.920] | 0.912 [0.895, 0.926] | 0.894 [0.871, 0.917] | 0.905 [0.889, 0.921] | 0.872 [0.858, 0.885] |
|  | kept + (b) | 0.892 [0.873, 0.916] | 0.884 [0.869, 0.901] | 0.888 [0.865, 0.913] | 0.895 [0.880, 0.914] | 0.853 [0.840, 0.866] |
|  | kept + (a) + (b) | 0.841 [0.821, 0.866] | 0.794 [0.775, 0.811] | 0.855 [0.832, 0.880] | 0.858 [0.840, 0.876] | 0.792 [0.779, 0.807] |
| barrel |eta|<0.9 | kept + (b), one per layer/disk (L1-like) | 0.991 [0.984, 1.001] | 0.976 [0.964, 0.985] | 0.993 [0.985, 1.002] | 1.001 [0.992, 1.010] | 0.980 [0.971, 0.989] |
|  | kept + (b) | 0.991 [0.983, 1.001] | 0.976 [0.963, 0.985] | 0.992 [0.985, 1.002] | 1.000 [0.991, 1.009] | 0.980 [0.971, 0.989] |
|  | kept + (a) + (b) | 0.965 [0.946, 0.982] | 0.923 [0.907, 0.942] | 0.979 [0.960, 0.993] | 0.987 [0.961, 1.002] | 0.936 [0.919, 0.955] |
| endcap |eta|>=1.6 | kept + (b), one per layer/disk (L1-like) | 0.764 [0.736, 0.801] | 0.781 [0.752, 0.810] | 0.744 [0.715, 0.776] | 0.657 [0.625, 0.685] | 0.739 [0.712, 0.769] |
|  | kept + (b) | 0.747 [0.714, 0.781] | 0.739 [0.711, 0.769] | 0.738 [0.709, 0.772] | 0.636 [0.604, 0.664] | 0.711 [0.682, 0.734] |
|  | kept + (a) + (b) | 0.708 [0.677, 0.742] | 0.662 [0.636, 0.692] | 0.714 [0.679, 0.747] | 0.600 [0.570, 0.626] | 0.651 [0.626, 0.678] |

## 5. Cost (reco-study/lin.py model: 150 multiplications per hit and step + 60 per solve, DSP = mults x 22 / 108, 2 steps + removal)
DSP = ceil((150 hits + 60) x (2 steps + 1 removal) x 22 / 108), reco-study/lin.py; check: 12 hits -> 1137.
| hit slots | lower sensor only: DSPs | both sensors (2 hits per slot): DSPs |
|---|---|---|
| 6 (today) | 587 | 1137 |
| 7 | 679 | 1320 |
| 8 | 770 | 1504 |
| 9 | 862 | 1687 |
| 10 | 954 | 1870 |

Hits per track, test set: kept (today): mean 5.20, max 6, <=7 slots 100.0 %, <=8 slots 100.0 %; kept + (a): mean 6.03, max 12, <=7 slots 88.7 %, <=8 slots 97.3 %; kept + (b): mean 6.34, max 13, <=7 slots 88.3 %, <=8 slots 97.2 %; kept + (b), one per layer/disk (L1-like): mean 6.08, max 9, <=7 slots 98.9 %, <=8 slots 99.8 %; kept + (a) + (b): mean 7.16, max 16, <=7 slots 65.0 %, <=8 slots 84.7 %.
A fixed-slot design needs the worst case: 8 slots hold 99.8 % of tracks in the one-per-layer set (9 hold all); tracks with fewer hits leave slots unused. Whether truncation at 7 or 8 slots loses accuracy (which hits to drop) was not fitted. The extra 2 slots on 6 cost 183 DSPs lower-only and 367 with both sensors; the plain (b)+(a) set (max 16 hits) is not a fixed-slot candidate. A BDT/NN alternative is not costed here.

## What is missing for the full best fit, and a transfer estimate
Ingredients of the best fit (reco-hitmodel/README.md) and what exists for the added hits:
- both sensors: the upper-sensor reco hits are only extracted for the kept slots (stubs/upper_hits.npz); for the added hits they would need a new extraction (upper simhit of the same module, its reco candidates). Not done.
- best cluster among candidates: the added hits carry the first candidate only (as extras.npz); hits_mu.npz-style candidate lists do not exist for them.
- class errors: need module kind, geometry, width parity (hmfeat.npz) of each added hit; not built.
- bias LUT from training tracks: the training-set fits with extras were not run; the 2-fold test-set LUT above is a stand-in.
Transfer estimate (a ratio, not a measurement): apply the R ratios (one per layer/disk, all tracks: d0 0.898, z0 0.912, phi 0.894, pT 0.905, eta 0.872) to the best fit (94.85 um, 1435 um, 0.430 mrad, 2.298 %, 19.19e-4): about 85.2 um, 1308 um, 0.384 mrad, 2.08 %, 16.73e-4. This is likely an upper bound on the gain: the best fit is already at 1.02 to 1.10 times its class-error limit, and the stated-error ratio carries more weight for the poorly measured endcap hits than the class errors do. Treat it as "up to about -10 %", not as a result.

## Caveats
- The extras are simhit-linked: the added hit is the first reco candidate of the discarded simhit, as in reco-overlap (no ghost/duplicate check, hits assumed independent, no cluster merging). The Gaussian per-hit errors treat them as independent.
- "One per layer/disk" keeps the first simhit per id, an arbitrary rule; an L1 stub finder would keep the best-matching one. I did not check which of the two hits a real stub finder keeps; the plain (b) row (gain slightly larger) bounds the effect of this choice.
- The L1 comparison is gun17 (different geometry D121, ntuple 17_0_0, no pileup, pT 2-200 GeV), not the 12_2_0 sample. Stub count only; no check that the same module hits are those our (b) hits.
- Lower sensor only; stated errors; the removal rule is fitlib.robust (chi2 > 11), not the FPGA fixed-step version of lin.py (that one was not rerun on the new hits).
- Scoring: d0/phi/pT/eta on test_disp (reco-study repropagated hits, extra hits repropagated with the same transformation; extras after the sorting by radius), z0 on test_prompt, as the best fit. Hit ordering (distance from origin, not slot order) can differ slightly from reco-overlap's slot order; the baseline matches it to the digits shown.
- The 2-fold LUT is not the training-set LUT; the CRLB is for stated errors, not class errors.
- Machine: lnx4555 load was 3 to 51 during the runs; 40 worker processes for `allfits.py` (about 55 s per split), single process otherwise.

## Commands (lnx4555, from outerML; mirror /nfs/cms/tracktrigger/logan/claude_autorun/outerML)
```
../venv/bin/python hls4ml/reco/reco-allhits/hits_table.py > hls4ml/reco/reco-allhits/hits_table.log
../venv/bin/python hls4ml/reco/reco-allhits/premise.py > hls4ml/reco/reco-allhits/premise.log
FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve \
  RS_PROCS=40 ../venv/bin/python hls4ml/reco/reco-allhits/allfits.py > hls4ml/reco/reco-allhits/allfits.log
```
Locally (numpy only, after copying fits_test_*.npz, premise.json back): `python3 analyze_all.py > analyze_all.log; python3 make_report.py`.
hits_table.npz stays on the cluster.
