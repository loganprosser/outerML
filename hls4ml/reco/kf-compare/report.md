# Official L1 KF vs our classical fits, same official stubs (gun17)

Sample: gun17 (CMSSW_17_0_0, D121, no pileup, ~40k muons: A = flat pT 2-30 GeV, B = 30-200 GeV). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); d0 um, z0 mm, phi mrad, pT % of true pT, eta 1e-4.
Beam mode: official prompt track (4 par) and its stubs, ours with beam line d0 = 0 +- 10 um (39486 muons). Free mode: extended track (5 par) and its stubs, free d0 (39616 muons). Barrel |eta| < 0.9, transition 0.9-1.6, endcap |eta| >= 1.6.

## A. What the official KF is (CMSSW_17_0_0/src/L1Trigger, read on the cluster)

Path. Both collections come from the hybrid tracklet chain: `TrackFindingTracklet/python/l1tTTTracksFromTrackletEmulation_cfi.py:19-30` (Hnpar=4, Extended=False, RemovalType="merge"), the extended one is a clone with Extended=True, Hnpar=5 (`:34-37`). With `-DUSEHYBRID`, `FitTrack::trackFitKF` (`TrackFindingTracklet/src/FitTrack.cc:74`) only collects the seed stubs plus all full matches (several stubs per layer possible). The fit is `HybridFit::Fit` called at `PurgeDuplicate.cc:410-411`, which builds `tmtt::KFParamsComb` (`HybridFit.cc:181`) and calls `fitterKF.fit` (`HybridFit.cc:187`). It is the old TMTT floating-point KF (`TrackFindingTMTT/src/KFbase.cc`, `KFParamsComb.cc`). Settings are the C++ defaults: `tmtt::Settings` is default-constructed (`HybridFit.cc:55-59`), values in `TrackFindingTMTT/src/Settings.cc:42-63`. The TrackerTFP KF is not used.

1. Stub position: raw cluster centre, no Lorentz or alignment correction found. `L1FPGATrackProducer.cc:480` `ttPos = setup_->stubPos(stubRef)`; `TrackTrigger/src/Setup.cc:693-701` = `plane.toGlobal(topol->localPosition(clusterRef(0)->findAverageLocalCoordinatesCentered()))`. No digitisation in the fit. Measurement = (deltaPhi(stub phi, sector phi), stub z) (`KFParamsComb.cc:70-76`). Higher-order residual terms (r*inv2R)^3/6 on phi, and a tanL term on z, d0 term for 5 par (`KFbase.cc:591-626`). Stub bend is NOT used in the fit (no "bend" in `KFbase.cc`/`KFParamsComb.cc`; bend only in tracklet matching).
2. Per-stub error (`KFParamsComb.cc:88-157`): sigmaPerp = pitch/sqrt(12) (`Stub.h:202`), sigmaPar = length/sqrt(12) (`Stub.h:204`); fixed pitch 0.01 (PS) / 0.009 cm (2S), length 0.1467 / 5.025 cm (`TrackFindingTracklet/interface/Settings.h:1049-1053`). a = sigmaPerp^2, b = sigmaPar^2. Barrel: vphi = a/r^2 + sigmaScat^2, vz = b (tilted: b*(sin tilt + cos tilt tanL)^2, via approxB). Disk: vphi = a/r^2 + sigmaScat^2, vz = b*tanL^2; 2S disks add b*beta^2 to vphi and covariance b*beta*tanL. Scattering: `sigmaScat = kalmanMultiScattTerm / candidate.pt` with 0.00075 (`KFParamsComb.cc:98-99`, `Settings.cc:57`), the SEED pT, added to the phi variance only, independent per stub. Process noise matrix is zero (`KFbase.cc:461-464`, "currently zero"). So correlated kinks are not modelled.
3. Selection: up to 4 stubs per Kalman layer (`KFbase.cc:203-211`); up to max(6, 6) iterations (`:218`); each state is updated with every stub of the next layer and, if skips < 2 ("easy", `Settings.cc:46-47`), of the following layer (`:263`); every update must pass `isGoodState` (`KFParamsComb.cc:237-256`): |z0| <= 15 cm (4 par) / 25.5 cm (5 par), pT >= 2 - tolerance(0.1..0.05), |d0| <= 10 cm (5 par), chi2scaled = chi2rphi/8 + chi2rz <= {999,999,10,30,80,120,160}[nStubLayers] (`Settings.cc:50-58`). States sorted by chi2*(nSkipped+1) (`KFbase.cc:345-350`), best state kept per stub count if >= 4 stubs (`:351-354`); the final state is the one with the largest number of stubs, not the lowest chi2 (`:364-370`). So: best-stub choice and skip-layer outlier tolerance yes; no "drop worst hit if chi2 falls by > CUT" step.
4. Parameters: state (1/2R, phi0, z0, tanL [, d0]) (`KFParamsComb.cc:29-40`, linear H, identity F). 4 par: d0 fixed at 0, no separate beam step. 5 par: d0 seed from tracklet, sigma 1 cm; post-fit beam constraint off by default (`Settings.cc:44`, branch `HybridFit.cc:200`). Seeded from the tracklet (`HybridFit.cc:132-136`), seed sigmas inv2R 0.0314*k, phi0 0.0102, z0 5 cm, tanL 0.5, d0 1 cm (`KFParamsComb.cc:44-67`): weak priors. One update per stub (<= 6 layers, branching). Standard gain-matrix KF (`KFbase.cc:546-652`).
5. After the KF: values go to `Tracklet::setFitPars` and are quantised (z0 step 2*120/2^12 = 0.586 mm, d0 0.0244 mm, tanL 0.00195; `Tracklet.cc:~546-576`, `Track.h:63-66`, from the subagent reading, quantisation constants not re-verified by me). No bias correction or refit found after the KF.

Which of our steps the KF has: error weighting yes (pitch/length based, 2x2 phi-z, no stub covariance from the cluster width; ours uses the matched rechit 3x3 matrix); scattering partly (an uncorrelated phi-variance term, seed pT, no process noise, none in z); best-stub choice yes (combinatorial, largest stub count); outlier removal yes in a different form (layer skipping with chi2 cuts, no worst-hit drop); bias LUT no; beam constraint no (4 par fixes d0 = 0, which is a hard constraint); bend not used.

## B. Method

- Code: `fit.py` (fits), `report.py` (tables), `run.sh`; uses `gun17/fits/jobs_{A,B}.pkl` (official track's stubs: inner-cluster position `Pin`, matched rechit covariance `Crh`, as gun17 row 3). Fits per collection: prompt stubs -> beam mode, extended stubs -> free mode.
- plain W: `fitlib.wfit` on all stubs. robust W: `fitlib.robust` (drop one hit if chi2 falls by > CUT = 11); beam mode = W fit with beam line on the kept hits (exactly gun17 `fits/fit.py::run`). plain G: `fitlib.gfit`-equivalent (kinks with Highland priors, `fits.theta0`, mat = 1). robust G: drop chosen with the G chi2 (kink priors included), then G on kept hits; "robust G (W-chi2 drop)" = drop chosen by the W rule.
- radiation length: the gun17 dump has no per-hit radL (checked the rechits/stubs branches). I used PS 0.043, 2S 0.0189 (medians of `ph2_radL` per module type from `reco-hits/reco_hits.npz`, a CMSSW_12_2 ntuple, barrel only; no endcap or tilted-module values). Disk and barrel path factors as `fits.theta0`. Material before the first stub (beam pipe, inner tracker) is not modelled. Sensitivity to the scale of theta0^2 (0.25, 1, 4) is in the last section.
- LUT: median error per (charge sign of c, |eta| bin 0.2, |c| octile of the training tracks) of the robust G fit, subtracted (pT multiplicatively), as `reco-improve/evaluate.py::lut`. "A<->B": table from A applied to B and from B to A. Because A is 2-30 GeV and B is 30-200 GeV, the |c| octiles do not overlap, so this is a poor test; the fair version is "parity": tables from even-evt tracks of A+B applied to odd-evt and vice versa (never trained on the tracks it corrects). "official + LUT" does the same on the official errors, keyed by the official |c| = 0.3*3.8/(100 pT) and eta, with charge sign taken from our fit (dump has no official charge).
- Reproduction: row (3) of gun17 (`fits_{A,B}.npz` res[:, coll, 2, mode]) vs our robust W: all 39486 (beam) and 39616 (free) muons identical, max abs difference 0.0 in all five parameters (`report.json`, key "reproduction"). Tables for row (3) match `gun17/fits/report.md` (all eta, beam: z0 2.778 / 1.31, pT 1.503 / 4.47).
- Commands (cluster, from `.../hls4ml/reco/kf-compare`): `RI_PROCS=32 bash run.sh fit.py A B`; `MAT_SCALE=0.25 RI_PROCS=32 bash run.sh fit.py A B`; `MAT_SCALE=4 ...`; `bash run.sh report.py`; `bash run.sh report.py _m0.25`; `bash run.sh report.py _m4`. Fits take ~2 min per sample at 32 processes.

## C. Findings (evidence: tables below; "off" = official KF)

1. Scattering closes the low-pT gap in z0 and eta. Beam, all eta, pT 2-5 GeV: z0 off 1.927 mm, plain W 2.726, plain G 1.745, robust G 1.784; eta off 30.99, W 36.17, G 29.80 (1e-4). Barrel z0 2-5: off 1.039, W 1.214, G 1.027. Endcap z0 2-5: off 3.589, W 5.391, G 3.466. Free mode d0 barrel 2-5: off 343 um, W 374.5, G 329.7; endcap 671.9 / 845.9 / 768.3 (G still loses in the endcap at 2-5 GeV).
2. The gun17 row (3) loss at low pT is partly the robust drop, not only missing scattering: barrel z0 2-5, plain W 1.214 vs robust W 1.369; d0 free barrel >=135: plain W 102.7 vs robust W 112.1 (off 102.6). With the W rule the removal fires on good hits whose chi2 is inflated by scattering; with the G chi2 it fires rarely (robust G ~ plain G, except 2-5 GeV all-eta z0 1.784 vs 1.745). Plain W/G are at or better than robust in most bins.
3. High pT: ours beats the KF by a wide margin in z0 and eta (beam, all, >=135 GeV: z0 1.31 vs 1.731 mm; eta 16.7 vs 21.0; endcap z0 2.19 vs 3.07), and in pT (plain G 4.38 vs 4.93 %; endcap 6.57 vs 8.15). In the barrel at >=135 GeV pT/phi/z0 are within a few % of the KF: pT plain W 3.46 vs off 3.50, robust 3.63 (worse by 4%); free-mode d0 barrel plain W 102.7 vs 102.6. Free mode pT >=135: off 12.77, plain W 11.82, robust 12.30.
4. pT at low pT, all eta: ours does not beat the KF without the LUT (beam 2-5 GeV: off 1.412, plain W 1.494, plain G 1.777, robust G 1.764). Cause measured: a |eta|-dependent median pT bias (table "median pT error", 2-5 GeV: off -0.40% at |eta| < 0.4 to +1.85% at 2.0-2.4; plain G -0.39 to +2.97%) broadens the pooled width; within eta slices G's s68 is narrower than the KF's (e.g. 0.63 vs 0.75 at |eta| < 0.4, 2.01 vs 2.26 at 2.0-2.4). Origin of the bias not investigated.
5. LUT (parity): beam, all, pT: robust G 1.764 -> 1.082 at 2-5 GeV, 1.565 -> 1.192 at 10-30, 4.46 -> 4.24 at >=135; versus KF 1.412 / 1.527 / 4.933. But the KF with the same LUT also improves (1.219 / 1.265 / 4.755), so the fair gap at 2-5 GeV is 1.082 vs 1.219 (ours 11% better). Free mode pT 2-5: robust G + LUT 1.232 vs official + LUT 1.295; >=135: 10.45 vs 11.04 (all eta; endcap 16.65 vs 19.82). The LUT does not help z0 or eta (z0 beam all 2-5: 1.784 -> 1.811) and is noisy in sparse bins (barrel pT slightly worse in several bins). A<->B LUT is not representative (see method), shown for completeness.
6. phi: low pT beam, all: off 1.223, plain G 1.297, robust G + LUT 1.180 (KF + LUT 1.146); at >=135 GeV plain W 0.1114 vs off 0.1246 mrad.
7. Material scale (plain G, beam all eta): ms = 1 is at or near the optimum for z0 and eta (z0 2-5: 1.946 / 1.745 / 1.832 for ms 0.25 / 1 / 4); pT is better with smaller ms in the all-eta pooled number (1.661 / 1.777 / 1.870) because of the bias above. Conclusion on z0 does not depend on the radL guess within a factor 4 in theta0^2.

Not done / unsure: per-hit radL from the D121 geometry (used a two-value table, barrel-only source); the d0 official collection is the extended track in free mode only (no d0 for the prompt track); material before the first stub not modelled in G; the KF quantisation constants and `consistentSector()` in hybrid mode were not verified by me; KF code lines up to ~760 of `KFbase.cc` were read by a subagent and spot-checked by me (the cited lines above were re-read); no pileup so fake/duplicate effects are absent; our fits use the matched offline rechit covariance (which the KF does not see), so row (3) is "KF stubs, our errors", not "KF stubs, KF errors".

## D. Tables (generated by report.py; all muons, common set = all rows fitted)

### mode beam (prompt track stubs, beam line), |eta| all; 39486 muons with an official genuine track, 39486 common

muons per bin: 2-5: 2171, 5-10: 3548, 10-30: 14014, 30-65: 4170, 65-100: 4148, 100-135: 3910, >=135: 7525


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.927 | 1.814 | 1.736 | 1.754 | 1.718 | 1.681 | 1.731 |
| official + LUT (parity) | 1.911 | 1.839 | 1.758 | 1.767 | 1.694 | 1.674 | 1.721 |
| plain W | 2.726 | 1.778 | 1.412 | 1.351 | 1.292 | 1.303 | 1.292 |
| robust W (= gun17 row 3) | 2.778 | 1.828 | 1.435 | 1.365 | 1.298 | 1.324 | 1.31 |
| plain G | 1.745 | 1.559 | 1.38 | 1.346 | 1.294 | 1.303 | 1.292 |
| robust G (W-chi2 drop) | 1.963 | 1.62 | 1.401 | 1.36 | 1.297 | 1.324 | 1.311 |
| robust G | 1.784 | 1.569 | 1.396 | 1.36 | 1.297 | 1.323 | 1.311 |
| robust G + LUT (A<->B) | 1.826 | 1.577 | 1.413 | 1.382 | 1.303 | 1.322 | 1.323 |
| robust G + LUT (parity, A+B) | 1.811 | 1.588 | 1.415 | 1.372 | 1.297 | 1.336 | 1.321 |
| plain G + LUT (parity, A+B) | 1.79 | 1.573 | 1.397 | 1.359 | 1.291 | 1.314 | 1.308 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.223 | 0.5666 | 0.2713 | 0.1608 | 0.138 | 0.1305 | 0.1246 |
| official + LUT (parity) | 1.146 | 0.5498 | 0.2601 | 0.1578 | 0.1374 | 0.1329 | 0.1219 |
| plain W | 1.401 | 0.6343 | 0.2747 | 0.1511 | 0.1243 | 0.1159 | 0.1114 |
| robust W (= gun17 row 3) | 1.383 | 0.6386 | 0.2783 | 0.1539 | 0.1268 | 0.1187 | 0.1132 |
| plain G | 1.297 | 0.5866 | 0.2684 | 0.1506 | 0.1237 | 0.1161 | 0.1114 |
| robust G (W-chi2 drop) | 1.27 | 0.5891 | 0.2708 | 0.1533 | 0.1264 | 0.1187 | 0.1131 |
| robust G | 1.281 | 0.5888 | 0.2704 | 0.1532 | 0.1263 | 0.1187 | 0.1131 |
| robust G + LUT (A<->B) | 1.263 | 0.5763 | 0.2591 | 0.1533 | 0.1339 | 0.1309 | 0.1339 |
| robust G + LUT (parity, A+B) | 1.18 | 0.5561 | 0.2563 | 0.1488 | 0.1252 | 0.1193 | 0.1116 |
| plain G + LUT (parity, A+B) | 1.188 | 0.5581 | 0.2548 | 0.1466 | 0.123 | 0.1166 | 0.1095 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.412 | 1.4 | 1.527 | 1.987 | 2.785 | 3.68 | 4.933 |
| official + LUT (parity) | 1.219 | 1.162 | 1.265 | 1.749 | 2.613 | 3.635 | 4.755 |
| plain W | 1.494 | 1.419 | 1.504 | 1.812 | 2.51 | 3.261 | 4.378 |
| robust W (= gun17 row 3) | 1.503 | 1.425 | 1.513 | 1.848 | 2.553 | 3.324 | 4.47 |
| plain G | 1.777 | 1.601 | 1.56 | 1.833 | 2.514 | 3.273 | 4.377 |
| robust G (W-chi2 drop) | 1.696 | 1.584 | 1.565 | 1.858 | 2.563 | 3.319 | 4.46 |
| robust G | 1.764 | 1.6 | 1.565 | 1.857 | 2.563 | 3.319 | 4.46 |
| robust G + LUT (A<->B) | 1.208 | 1.114 | 1.199 | 1.621 | 2.375 | 3.114 | 4.302 |
| robust G + LUT (parity, A+B) | 1.082 | 1.032 | 1.192 | 1.654 | 2.406 | 3.172 | 4.241 |
| plain G + LUT (parity, A+B) | 1.062 | 1.031 | 1.179 | 1.613 | 2.345 | 3.089 | 4.172 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 30.99 | 24.66 | 21.64 | 21.29 | 21.04 | 20.97 | 21.01 |
| official + LUT (parity) | 30.95 | 24.94 | 21.74 | 21.45 | 21.02 | 21.11 | 21.11 |
| plain W | 36.17 | 24.15 | 18.72 | 17.61 | 16.75 | 16.65 | 16.48 |
| robust W (= gun17 row 3) | 37.86 | 24.75 | 18.92 | 17.71 | 16.84 | 16.88 | 16.65 |
| plain G | 29.8 | 21.84 | 18.45 | 17.57 | 16.76 | 16.66 | 16.49 |
| robust G (W-chi2 drop) | 31.47 | 22.52 | 18.61 | 17.67 | 16.86 | 16.9 | 16.66 |
| robust G | 29.92 | 21.85 | 18.57 | 17.67 | 16.86 | 16.89 | 16.66 |
| robust G + LUT (A<->B) | 30.46 | 22.35 | 18.66 | 17.76 | 16.96 | 17.14 | 16.85 |
| robust G + LUT (parity, A+B) | 30.34 | 22.32 | 18.7 | 17.66 | 16.93 | 17.16 | 16.84 |
| plain G + LUT (parity, A+B) | 30.05 | 22.13 | 18.52 | 17.63 | 16.86 | 16.93 | 16.64 |

### mode beam (prompt track stubs, beam line), |eta| barrel; 39486 muons with an official genuine track, 39486 common

muons per bin: 2-5: 803, 5-10: 1331, 10-30: 5206, 30-65: 1521, 65-100: 1563, 100-135: 1458, >=135: 2788


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.039 | 1.034 | 1.005 | 1.018 | 1.045 | 1.028 | 0.9786 |
| official + LUT (parity) | 1.078 | 1.024 | 1.014 | 1.033 | 1.048 | 1.018 | 1.002 |
| plain W | 1.214 | 1.03 | 0.9637 | 0.9551 | 0.935 | 0.9668 | 0.9277 |
| robust W (= gun17 row 3) | 1.369 | 1.068 | 0.9813 | 0.9783 | 0.9547 | 0.9916 | 0.9552 |
| plain G | 1.027 | 0.9985 | 0.9578 | 0.9463 | 0.9338 | 0.9668 | 0.9263 |
| robust G (W-chi2 drop) | 1.146 | 1.04 | 0.9773 | 0.974 | 0.954 | 0.992 | 0.9554 |
| robust G | 1.037 | 1.001 | 0.9718 | 0.974 | 0.954 | 0.9913 | 0.9554 |
| robust G + LUT (A<->B) | 1.048 | 0.9952 | 0.9738 | 0.994 | 0.9625 | 1.011 | 0.9517 |
| robust G + LUT (parity, A+B) | 1.041 | 1.014 | 0.9819 | 0.9731 | 0.9649 | 0.9777 | 0.9676 |
| plain G + LUT (parity, A+B) | 1.032 | 1.005 | 0.9623 | 0.9519 | 0.9432 | 0.9584 | 0.936 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 0.8516 | 0.421 | 0.2 | 0.1267 | 0.1123 | 0.1082 | 0.1046 |
| official + LUT (parity) | 0.8536 | 0.423 | 0.2032 | 0.1257 | 0.1127 | 0.1079 | 0.1037 |
| plain W | 1.004 | 0.4786 | 0.2108 | 0.1295 | 0.1127 | 0.1075 | 0.1051 |
| robust W (= gun17 row 3) | 0.9975 | 0.4744 | 0.2168 | 0.1346 | 0.1199 | 0.1137 | 0.1104 |
| plain G | 0.8326 | 0.4249 | 0.2032 | 0.1272 | 0.1135 | 0.1071 | 0.105 |
| robust G (W-chi2 drop) | 0.8611 | 0.4253 | 0.2087 | 0.1315 | 0.1192 | 0.1133 | 0.1104 |
| robust G | 0.8331 | 0.4251 | 0.2068 | 0.1314 | 0.1191 | 0.1133 | 0.1104 |
| robust G + LUT (A<->B) | 0.8258 | 0.4241 | 0.2065 | 0.1315 | 0.1201 | 0.1132 | 0.1112 |
| robust G + LUT (parity, A+B) | 0.8159 | 0.4263 | 0.2091 | 0.1318 | 0.1212 | 0.1149 | 0.1086 |
| plain G + LUT (parity, A+B) | 0.8145 | 0.4298 | 0.2058 | 0.1286 | 0.1119 | 0.1079 | 0.1034 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 0.8454 | 0.7833 | 0.88 | 1.218 | 1.781 | 2.513 | 3.497 |
| official + LUT (parity) | 0.8434 | 0.7725 | 0.8724 | 1.223 | 1.818 | 2.516 | 3.405 |
| plain W | 0.7814 | 0.678 | 0.8361 | 1.215 | 1.787 | 2.459 | 3.463 |
| robust W (= gun17 row 3) | 0.7705 | 0.6958 | 0.8604 | 1.26 | 1.877 | 2.588 | 3.629 |
| plain G | 0.6998 | 0.6757 | 0.838 | 1.197 | 1.802 | 2.478 | 3.469 |
| robust G (W-chi2 drop) | 0.7303 | 0.7024 | 0.865 | 1.267 | 1.887 | 2.605 | 3.638 |
| robust G | 0.7117 | 0.6848 | 0.8615 | 1.259 | 1.885 | 2.605 | 3.638 |
| robust G + LUT (A<->B) | 0.7056 | 0.698 | 0.8725 | 1.253 | 1.856 | 2.599 | 3.625 |
| robust G + LUT (parity, A+B) | 0.7078 | 0.7106 | 0.8575 | 1.265 | 1.869 | 2.617 | 3.546 |
| plain G + LUT (parity, A+B) | 0.7041 | 0.6999 | 0.8353 | 1.223 | 1.798 | 2.51 | 3.399 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 27.76 | 24.47 | 22.66 | 23.07 | 22.66 | 23.22 | 22.38 |
| official + LUT (parity) | 27.91 | 24.41 | 22.93 | 23.01 | 22.57 | 23.32 | 22.52 |
| plain W | 28.68 | 24.16 | 21.51 | 21.32 | 20.93 | 21.69 | 20.93 |
| robust W (= gun17 row 3) | 31.54 | 25.24 | 22.03 | 21.66 | 21.47 | 22.25 | 21.36 |
| plain G | 26.88 | 22.98 | 21.39 | 21.31 | 20.91 | 21.69 | 20.94 |
| robust G (W-chi2 drop) | 30.01 | 24.48 | 21.91 | 21.56 | 21.41 | 22.25 | 21.35 |
| robust G | 27.05 | 23.25 | 21.81 | 21.56 | 21.41 | 22.22 | 21.35 |
| robust G + LUT (A<->B) | 27.24 | 23.19 | 21.84 | 21.92 | 21.77 | 22.71 | 21.53 |
| robust G + LUT (parity, A+B) | 27.51 | 23.16 | 22 | 21.97 | 21.67 | 22.44 | 21.54 |
| plain G + LUT (parity, A+B) | 26.95 | 23.19 | 21.52 | 21.38 | 21.34 | 21.92 | 21.01 |

### mode beam (prompt track stubs, beam line), |eta| transition; 39486 muons with an official genuine track, 39486 common

muons per bin: 2-5: 611, 5-10: 1046, 10-30: 4083, 30-65: 1213, 65-100: 1236, 100-135: 1143, >=135: 2192


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.829 | 1.892 | 1.782 | 1.776 | 1.722 | 1.697 | 1.703 |
| official + LUT (parity) | 1.866 | 1.904 | 1.8 | 1.775 | 1.747 | 1.69 | 1.712 |
| plain W | 2.747 | 1.771 | 1.371 | 1.243 | 1.207 | 1.151 | 1.167 |
| robust W (= gun17 row 3) | 2.837 | 1.816 | 1.374 | 1.243 | 1.196 | 1.16 | 1.167 |
| plain G | 1.646 | 1.487 | 1.325 | 1.232 | 1.203 | 1.153 | 1.167 |
| robust G (W-chi2 drop) | 1.793 | 1.55 | 1.328 | 1.233 | 1.196 | 1.16 | 1.168 |
| robust G | 1.682 | 1.486 | 1.327 | 1.233 | 1.196 | 1.16 | 1.168 |
| robust G + LUT (A<->B) | 1.687 | 1.515 | 1.341 | 1.259 | 1.208 | 1.17 | 1.18 |
| robust G + LUT (parity, A+B) | 1.711 | 1.543 | 1.342 | 1.246 | 1.176 | 1.192 | 1.17 |
| plain G + LUT (parity, A+B) | 1.679 | 1.518 | 1.337 | 1.256 | 1.179 | 1.175 | 1.171 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.162 | 0.5485 | 0.2592 | 0.1579 | 0.1373 | 0.1223 | 0.1199 |
| official + LUT (parity) | 1.145 | 0.5391 | 0.2563 | 0.1547 | 0.1369 | 0.1248 | 0.1168 |
| plain W | 1.36 | 0.5756 | 0.2651 | 0.1382 | 0.1197 | 0.1085 | 0.1033 |
| robust W (= gun17 row 3) | 1.366 | 0.5829 | 0.2652 | 0.1388 | 0.1197 | 0.1094 | 0.104 |
| plain G | 1.191 | 0.5495 | 0.2558 | 0.1378 | 0.1184 | 0.1085 | 0.1035 |
| robust G (W-chi2 drop) | 1.202 | 0.5502 | 0.256 | 0.1383 | 0.1184 | 0.1093 | 0.1041 |
| robust G | 1.198 | 0.5507 | 0.2556 | 0.1383 | 0.1184 | 0.1093 | 0.1041 |
| robust G + LUT (A<->B) | 1.173 | 0.5454 | 0.2478 | 0.1421 | 0.1266 | 0.1202 | 0.1207 |
| robust G + LUT (parity, A+B) | 1.189 | 0.5428 | 0.2503 | 0.1367 | 0.1186 | 0.1099 | 0.1041 |
| plain G + LUT (parity, A+B) | 1.165 | 0.5428 | 0.2511 | 0.1368 | 0.1184 | 0.1095 | 0.1038 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.122 | 1.16 | 1.236 | 1.669 | 2.557 | 3.272 | 4.655 |
| official + LUT (parity) | 1.091 | 1.088 | 1.19 | 1.629 | 2.517 | 3.241 | 4.532 |
| plain W | 1.112 | 1.108 | 1.153 | 1.486 | 2.128 | 2.703 | 3.836 |
| robust W (= gun17 row 3) | 1.125 | 1.113 | 1.152 | 1.486 | 2.127 | 2.715 | 3.86 |
| plain G | 1.151 | 1.16 | 1.142 | 1.488 | 2.138 | 2.709 | 3.832 |
| robust G (W-chi2 drop) | 1.164 | 1.156 | 1.143 | 1.493 | 2.141 | 2.725 | 3.843 |
| robust G | 1.156 | 1.162 | 1.14 | 1.493 | 2.141 | 2.725 | 3.843 |
| robust G + LUT (A<->B) | 1.106 | 1.089 | 1.105 | 1.453 | 2.104 | 2.779 | 3.804 |
| robust G + LUT (parity, A+B) | 1.063 | 1.019 | 1.102 | 1.442 | 2.075 | 2.777 | 3.771 |
| plain G + LUT (parity, A+B) | 1.042 | 1.017 | 1.108 | 1.437 | 2.072 | 2.717 | 3.747 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 31 | 25.36 | 23.14 | 21.93 | 22.07 | 21.5 | 21.74 |
| official + LUT (parity) | 30.48 | 25.25 | 23.13 | 22.17 | 21.9 | 21.62 | 21.91 |
| plain W | 38.54 | 23.99 | 18.07 | 16.67 | 15.3 | 14.46 | 14.98 |
| robust W (= gun17 row 3) | 41.19 | 25.06 | 18.08 | 16.65 | 15.25 | 14.53 | 14.93 |
| plain G | 28.51 | 21.1 | 17.52 | 16.65 | 15.28 | 14.48 | 14.98 |
| robust G (W-chi2 drop) | 30.28 | 21.55 | 17.55 | 16.57 | 15.25 | 14.54 | 14.93 |
| robust G | 29.24 | 21.17 | 17.55 | 16.57 | 15.25 | 14.54 | 14.93 |
| robust G + LUT (A<->B) | 28.72 | 21.62 | 17.48 | 16.12 | 15.48 | 14.69 | 15.14 |
| robust G + LUT (parity, A+B) | 29.89 | 21.21 | 17.41 | 16.51 | 15.23 | 14.74 | 14.85 |
| plain G + LUT (parity, A+B) | 29.34 | 21.2 | 17.35 | 16.52 | 15.2 | 14.67 | 14.85 |

### mode beam (prompt track stubs, beam line), |eta| endcap; 39486 muons with an official genuine track, 39486 common

muons per bin: 2-5: 757, 5-10: 1171, 10-30: 4725, 30-65: 1436, 65-100: 1349, 100-135: 1309, >=135: 2545


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 3.589 | 3.129 | 3.081 | 2.923 | 2.973 | 2.963 | 3.071 |
| official + LUT (parity) | 3.634 | 3.176 | 3.088 | 2.945 | 3.052 | 2.973 | 3.068 |
| plain W | 5.391 | 3.27 | 2.396 | 2.236 | 2.162 | 2.183 | 2.191 |
| robust W (= gun17 row 3) | 5.288 | 3.263 | 2.399 | 2.236 | 2.162 | 2.187 | 2.193 |
| plain G | 3.466 | 2.72 | 2.334 | 2.24 | 2.16 | 2.181 | 2.19 |
| robust G (W-chi2 drop) | 3.656 | 2.749 | 2.339 | 2.24 | 2.16 | 2.185 | 2.193 |
| robust G | 3.534 | 2.734 | 2.337 | 2.24 | 2.16 | 2.185 | 2.193 |
| robust G + LUT (A<->B) | 3.511 | 2.763 | 2.357 | 2.203 | 2.192 | 2.193 | 2.197 |
| robust G + LUT (parity, A+B) | 3.554 | 2.727 | 2.368 | 2.252 | 2.181 | 2.23 | 2.213 |
| plain G + LUT (parity, A+B) | 3.501 | 2.747 | 2.363 | 2.259 | 2.174 | 2.224 | 2.213 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.712 | 0.8527 | 0.373 | 0.2153 | 0.176 | 0.1706 | 0.1561 |
| official + LUT (parity) | 1.537 | 0.7487 | 0.3326 | 0.2001 | 0.176 | 0.1779 | 0.1523 |
| plain W | 1.949 | 0.9487 | 0.3775 | 0.1903 | 0.1448 | 0.1346 | 0.1268 |
| robust W (= gun17 row 3) | 1.927 | 0.9435 | 0.3775 | 0.1912 | 0.1452 | 0.1348 | 0.1266 |
| plain G | 1.998 | 0.9477 | 0.3769 | 0.1903 | 0.1448 | 0.1344 | 0.127 |
| robust G (W-chi2 drop) | 1.909 | 0.943 | 0.3776 | 0.1906 | 0.1456 | 0.1348 | 0.1267 |
| robust G | 1.942 | 0.9482 | 0.3775 | 0.1906 | 0.1456 | 0.1348 | 0.1267 |
| robust G + LUT (A<->B) | 1.888 | 0.9004 | 0.3451 | 0.1898 | 0.168 | 0.172 | 0.1718 |
| robust G + LUT (parity, A+B) | 1.607 | 0.7599 | 0.3226 | 0.1789 | 0.1368 | 0.1332 | 0.1218 |
| plain G + LUT (parity, A+B) | 1.63 | 0.7799 | 0.3222 | 0.1788 | 0.1359 | 0.1329 | 0.1225 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.908 | 1.885 | 2.097 | 2.887 | 4.664 | 6.288 | 8.147 |
| official + LUT (parity) | 1.823 | 1.837 | 2.018 | 2.824 | 4.532 | 6.349 | 7.777 |
| plain W | 1.835 | 1.836 | 1.931 | 2.441 | 3.684 | 4.772 | 6.556 |
| robust W (= gun17 row 3) | 1.874 | 1.853 | 1.935 | 2.455 | 3.691 | 4.772 | 6.556 |
| plain G | 1.771 | 1.74 | 1.908 | 2.433 | 3.67 | 4.761 | 6.574 |
| robust G (W-chi2 drop) | 1.893 | 1.773 | 1.914 | 2.462 | 3.69 | 4.769 | 6.574 |
| robust G | 1.791 | 1.733 | 1.913 | 2.462 | 3.69 | 4.769 | 6.574 |
| robust G + LUT (A<->B) | 1.725 | 1.748 | 1.874 | 2.443 | 3.594 | 4.639 | 6.313 |
| robust G + LUT (parity, A+B) | 1.684 | 1.703 | 1.871 | 2.439 | 3.624 | 4.668 | 6.042 |
| plain G + LUT (parity, A+B) | 1.688 | 1.69 | 1.867 | 2.426 | 3.625 | 4.691 | 6.077 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 34.88 | 24.22 | 19.48 | 18.96 | 18.22 | 18.24 | 19.27 |
| official + LUT (parity) | 34 | 24.8 | 19.68 | 19.2 | 18.54 | 18.64 | 19.34 |
| plain W | 42.7 | 24.11 | 16.42 | 14.38 | 13.82 | 13.98 | 14.02 |
| robust W (= gun17 row 3) | 43.01 | 23.95 | 16.42 | 14.37 | 13.91 | 13.97 | 14.02 |
| plain G | 34.05 | 21.73 | 16.1 | 14.35 | 13.87 | 13.99 | 14.01 |
| robust G (W-chi2 drop) | 34.4 | 21.73 | 16.1 | 14.3 | 13.91 | 13.97 | 14.01 |
| robust G | 34.05 | 21.85 | 16.1 | 14.3 | 13.91 | 13.97 | 14.01 |
| robust G + LUT (A<->B) | 34.35 | 22.16 | 16.27 | 14.33 | 13.84 | 14 | 14.08 |
| robust G + LUT (parity, A+B) | 34.46 | 22.11 | 16.38 | 14.28 | 14.12 | 14.3 | 14.21 |
| plain G + LUT (parity, A+B) | 34.19 | 21.9 | 16.43 | 14.28 | 14.02 | 14.24 | 14.23 |

### mode free (extended track stubs, free d0), |eta| all; 39616 muons with an official genuine track, 39616 common

muons per bin: 2-5: 2183, 5-10: 3558, 10-30: 14071, 30-65: 4178, 65-100: 4158, 100-135: 3918, >=135: 7550


d0 [um]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 471.1 | 262.2 | 166.8 | 139.1 | 136.2 | 133.4 | 133.8 |
| official + LUT (parity) | 437.2 | 247 | 162 | 141.7 | 141.1 | 126.3 | 123.7 |
| plain W | 537.5 | 276.9 | 159.5 | 132.7 | 125.4 | 124 | 123.4 |
| robust W (= gun17 row 3) | 563.2 | 281.8 | 166.4 | 136.1 | 130.5 | 129.8 | 128.4 |
| plain G | 493.9 | 263.9 | 157.4 | 132.4 | 125.5 | 124 | 123.4 |
| robust G (W-chi2 drop) | 548.8 | 273.1 | 164.3 | 135.9 | 130.6 | 129.8 | 128.4 |
| robust G | 491.5 | 264.9 | 162.3 | 135.9 | 130.6 | 129.7 | 128.4 |
| robust G + LUT (A<->B) | 488 | 260.5 | 160.8 | 137.2 | 138.3 | 138.7 | 136.7 |
| robust G + LUT (parity, A+B) | 433.2 | 238.5 | 154.4 | 135.5 | 135.5 | 128.2 | 116.9 |
| plain G + LUT (parity, A+B) | 430.7 | 237.7 | 149.9 | 132.1 | 129.8 | 121.9 | 113.4 |

z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.916 | 1.824 | 1.754 | 1.767 | 1.734 | 1.698 | 1.753 |
| official + LUT (parity) | 1.899 | 1.846 | 1.779 | 1.795 | 1.717 | 1.697 | 1.759 |
| plain W | 2.081 | 1.641 | 1.513 | 1.571 | 1.468 | 1.498 | 1.515 |
| robust W (= gun17 row 3) | 2.077 | 1.694 | 1.542 | 1.583 | 1.495 | 1.519 | 1.535 |
| plain G | 1.774 | 1.623 | 1.511 | 1.573 | 1.471 | 1.498 | 1.515 |
| robust G (W-chi2 drop) | 1.964 | 1.683 | 1.541 | 1.585 | 1.495 | 1.519 | 1.535 |
| robust G | 1.797 | 1.626 | 1.531 | 1.585 | 1.495 | 1.519 | 1.535 |
| robust G + LUT (A<->B) | 1.799 | 1.643 | 1.541 | 1.588 | 1.518 | 1.542 | 1.541 |
| robust G + LUT (parity, A+B) | 1.844 | 1.661 | 1.536 | 1.575 | 1.493 | 1.541 | 1.549 |
| plain G + LUT (parity, A+B) | 1.821 | 1.648 | 1.522 | 1.561 | 1.474 | 1.532 | 1.533 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 2.853 | 1.427 | 0.7592 | 0.5578 | 0.5209 | 0.4973 | 0.4994 |
| official + LUT (parity) | 2.548 | 1.315 | 0.72 | 0.5513 | 0.5458 | 0.4743 | 0.4595 |
| plain W | 3.111 | 1.469 | 0.7398 | 0.5228 | 0.4849 | 0.4632 | 0.461 |
| robust W (= gun17 row 3) | 3.186 | 1.499 | 0.7677 | 0.5452 | 0.5071 | 0.4886 | 0.4787 |
| plain G | 3.023 | 1.441 | 0.7337 | 0.5221 | 0.4847 | 0.4628 | 0.4609 |
| robust G (W-chi2 drop) | 3.169 | 1.491 | 0.7621 | 0.5457 | 0.5068 | 0.4882 | 0.4787 |
| robust G | 2.99 | 1.449 | 0.7552 | 0.5446 | 0.5063 | 0.4879 | 0.4787 |
| robust G + LUT (A<->B) | 2.975 | 1.415 | 0.7327 | 0.5527 | 0.5416 | 0.5359 | 0.5423 |
| robust G + LUT (parity, A+B) | 2.522 | 1.27 | 0.6919 | 0.536 | 0.5219 | 0.4816 | 0.4401 |
| plain G + LUT (parity, A+B) | 2.521 | 1.253 | 0.6708 | 0.5165 | 0.5033 | 0.4605 | 0.4268 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.965 | 1.962 | 2.448 | 3.978 | 6.482 | 8.901 | 12.77 |
| official + LUT (parity) | 1.295 | 1.287 | 1.947 | 3.752 | 6.761 | 8.606 | 11.04 |
| plain W | 2.037 | 2.008 | 2.376 | 3.793 | 5.897 | 8.284 | 11.82 |
| robust W (= gun17 row 3) | 2.081 | 2.036 | 2.427 | 3.895 | 6.175 | 8.696 | 12.3 |
| plain G | 2.172 | 2.094 | 2.388 | 3.788 | 5.903 | 8.29 | 11.82 |
| robust G (W-chi2 drop) | 2.176 | 2.112 | 2.443 | 3.9 | 6.178 | 8.706 | 12.3 |
| robust G | 2.168 | 2.103 | 2.429 | 3.899 | 6.178 | 8.706 | 12.3 |
| robust G + LUT (A<->B) | 1.466 | 1.378 | 1.95 | 3.54 | 5.899 | 8.231 | 11.89 |
| robust G + LUT (parity, A+B) | 1.232 | 1.217 | 1.851 | 3.607 | 6.36 | 8.47 | 10.45 |
| plain G + LUT (parity, A+B) | 1.223 | 1.208 | 1.799 | 3.477 | 6.064 | 8.134 | 10.11 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 30.66 | 24.92 | 21.86 | 21.46 | 21.15 | 21.01 | 21.29 |
| official + LUT (parity) | 30.73 | 25.14 | 21.94 | 21.59 | 21.28 | 21.44 | 21.34 |
| plain W | 31.6 | 23.05 | 19.38 | 18.87 | 18.61 | 18.19 | 18.48 |
| robust W (= gun17 row 3) | 32.4 | 23.79 | 19.58 | 19 | 18.84 | 18.5 | 18.71 |
| plain G | 29.74 | 22.51 | 19.34 | 18.86 | 18.62 | 18.19 | 18.48 |
| robust G (W-chi2 drop) | 31.06 | 23.26 | 19.55 | 19.03 | 18.83 | 18.51 | 18.71 |
| robust G | 29.65 | 22.59 | 19.5 | 19.03 | 18.83 | 18.5 | 18.71 |
| robust G + LUT (A<->B) | 29.94 | 22.7 | 19.67 | 19.18 | 18.86 | 18.98 | 18.76 |
| robust G + LUT (parity, A+B) | 29.45 | 22.8 | 19.63 | 19.2 | 18.92 | 18.8 | 18.89 |
| plain G + LUT (parity, A+B) | 29.46 | 22.72 | 19.49 | 19.11 | 18.7 | 18.65 | 18.71 |

### mode free (extended track stubs, free d0), |eta| barrel; 39616 muons with an official genuine track, 39616 common

muons per bin: 2-5: 805, 5-10: 1335, 10-30: 5230, 30-65: 1524, 65-100: 1572, 100-135: 1466, >=135: 2807


d0 [um]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 343 | 186 | 123.5 | 107.6 | 104.2 | 104.5 | 102.6 |
| official + LUT (parity) | 339.4 | 183.8 | 123.5 | 107.8 | 103 | 105.8 | 98.66 |
| plain W | 374.5 | 189.2 | 122.5 | 105.8 | 102.9 | 105.5 | 102.7 |
| robust W (= gun17 row 3) | 391.6 | 203.1 | 133.2 | 113.3 | 113 | 114.2 | 112.1 |
| plain G | 329.7 | 185.2 | 121.7 | 106.4 | 102.8 | 105.4 | 102.8 |
| robust G (W-chi2 drop) | 373.3 | 199.7 | 131.7 | 113.5 | 112.6 | 114.1 | 112 |
| robust G | 329.7 | 188.1 | 129.3 | 113.3 | 112.5 | 114.1 | 112 |
| robust G + LUT (A<->B) | 329.7 | 188.3 | 130.3 | 115.7 | 116.1 | 117.3 | 111.4 |
| robust G + LUT (parity, A+B) | 337.9 | 186.4 | 131.3 | 115.4 | 114.1 | 113.6 | 104 |
| plain G + LUT (parity, A+B) | 338.7 | 182.2 | 122.3 | 106 | 104.3 | 106.5 | 96.9 |

z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.047 | 1.047 | 1.016 | 1.014 | 1.048 | 1.031 | 0.9884 |
| official + LUT (parity) | 1.081 | 1.04 | 1.023 | 1.024 | 1.047 | 1.016 | 1.017 |
| plain W | 1.084 | 1.037 | 0.9777 | 0.9659 | 1.007 | 0.9885 | 0.9614 |
| robust W (= gun17 row 3) | 1.227 | 1.068 | 1.001 | 0.9884 | 1.018 | 1.031 | 0.9888 |
| plain G | 1.033 | 1.013 | 0.977 | 0.965 | 1.007 | 0.9885 | 0.9614 |
| robust G (W-chi2 drop) | 1.176 | 1.063 | 0.9988 | 0.9903 | 1.018 | 1.031 | 0.9888 |
| robust G | 1.041 | 1.021 | 0.9934 | 0.9903 | 1.018 | 1.028 | 0.9888 |
| robust G + LUT (A<->B) | 1.037 | 1.013 | 0.9994 | 0.9992 | 1.001 | 1.027 | 0.9933 |
| robust G + LUT (parity, A+B) | 1.045 | 1.033 | 1.003 | 1.01 | 1.021 | 1.031 | 0.9908 |
| plain G + LUT (parity, A+B) | 1.034 | 1.019 | 0.9829 | 0.9863 | 0.9919 | 0.9935 | 0.9716 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.936 | 0.9439 | 0.5051 | 0.3791 | 0.3598 | 0.3523 | 0.3443 |
| official + LUT (parity) | 1.928 | 0.93 | 0.5065 | 0.3813 | 0.3622 | 0.3535 | 0.3335 |
| plain W | 1.958 | 0.9385 | 0.4974 | 0.3775 | 0.3558 | 0.3509 | 0.342 |
| robust W (= gun17 row 3) | 2.141 | 0.9827 | 0.5456 | 0.4125 | 0.3996 | 0.3896 | 0.3761 |
| plain G | 1.856 | 0.9346 | 0.4923 | 0.3775 | 0.3537 | 0.3509 | 0.342 |
| robust G (W-chi2 drop) | 2.069 | 0.9866 | 0.5408 | 0.4115 | 0.3994 | 0.3893 | 0.3762 |
| robust G | 1.854 | 0.942 | 0.5302 | 0.4099 | 0.3984 | 0.3877 | 0.3762 |
| robust G + LUT (A<->B) | 1.843 | 0.9229 | 0.5327 | 0.4141 | 0.3995 | 0.3889 | 0.375 |
| robust G + LUT (parity, A+B) | 1.851 | 0.9455 | 0.5361 | 0.4125 | 0.3998 | 0.3929 | 0.3643 |
| plain G + LUT (parity, A+B) | 1.863 | 0.9239 | 0.5017 | 0.3796 | 0.3684 | 0.353 | 0.3321 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 0.8499 | 0.83 | 1.178 | 2.171 | 3.736 | 5.32 | 7.563 |
| official + LUT (parity) | 0.8485 | 0.8138 | 1.189 | 2.199 | 3.798 | 5.359 | 6.979 |
| plain W | 0.7517 | 0.7511 | 1.146 | 2.167 | 3.758 | 5.293 | 7.565 |
| robust W (= gun17 row 3) | 0.8013 | 0.8475 | 1.272 | 2.317 | 4.08 | 5.854 | 8.178 |
| plain G | 0.7364 | 0.7852 | 1.151 | 2.18 | 3.756 | 5.301 | 7.571 |
| robust G (W-chi2 drop) | 0.7723 | 0.858 | 1.283 | 2.323 | 4.089 | 5.852 | 8.182 |
| robust G | 0.747 | 0.7993 | 1.251 | 2.32 | 4.087 | 5.839 | 8.171 |
| robust G + LUT (A<->B) | 0.7721 | 0.8188 | 1.261 | 2.312 | 4.144 | 5.841 | 8.178 |
| robust G + LUT (parity, A+B) | 0.7581 | 0.7772 | 1.244 | 2.403 | 4.254 | 5.991 | 7.483 |
| plain G + LUT (parity, A+B) | 0.7356 | 0.7489 | 1.147 | 2.174 | 3.853 | 5.375 | 6.914 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 27.8 | 24.64 | 22.78 | 22.94 | 22.84 | 23.11 | 22.57 |
| official + LUT (parity) | 27.88 | 24.47 | 23.15 | 22.64 | 22.61 | 22.98 | 22.55 |
| plain W | 27.34 | 23.89 | 21.76 | 21.43 | 21.94 | 22.38 | 21.5 |
| robust W (= gun17 row 3) | 30.82 | 25.27 | 22.27 | 21.63 | 22.49 | 22.93 | 22.07 |
| plain G | 27.05 | 23.29 | 21.75 | 21.39 | 21.91 | 22.38 | 21.49 |
| robust G (W-chi2 drop) | 30.06 | 24.85 | 22.24 | 21.61 | 22.48 | 22.94 | 22.07 |
| robust G | 27.1 | 23.76 | 22.14 | 21.61 | 22.48 | 22.87 | 22.07 |
| robust G + LUT (A<->B) | 27.24 | 23.52 | 22.28 | 22.08 | 22.64 | 23.23 | 22 |
| robust G + LUT (parity, A+B) | 27.01 | 23.65 | 22.36 | 22.12 | 22.91 | 23.22 | 22.14 |
| plain G + LUT (parity, A+B) | 27.17 | 23.29 | 21.94 | 21.66 | 22.41 | 22.62 | 21.59 |

### mode free (extended track stubs, free d0), |eta| transition; 39616 muons with an official genuine track, 39616 common

muons per bin: 2-5: 622, 5-10: 1050, 10-30: 4104, 30-65: 1216, 65-100: 1237, 100-135: 1144, >=135: 2196


d0 [um]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 448.4 | 255 | 159.3 | 137.7 | 128.9 | 121.2 | 126.9 |
| official + LUT (parity) | 449.6 | 237.6 | 156 | 139.3 | 132.5 | 124.5 | 121.6 |
| plain W | 501 | 271.8 | 153.8 | 129.6 | 118.7 | 112.8 | 114.5 |
| robust W (= gun17 row 3) | 556.3 | 273.2 | 154.8 | 129.3 | 118.8 | 114.9 | 115.9 |
| plain G | 464.9 | 257.6 | 150.7 | 128.3 | 118.3 | 112.6 | 114.4 |
| robust G (W-chi2 drop) | 524.6 | 262.5 | 152.4 | 129 | 118.5 | 115.1 | 115.9 |
| robust G | 462.1 | 258.9 | 151.8 | 129 | 118.5 | 115.1 | 115.9 |
| robust G + LUT (A<->B) | 469.7 | 249.6 | 148.5 | 126.1 | 123.9 | 118.5 | 124.3 |
| robust G + LUT (parity, A+B) | 433.8 | 231.6 | 144.7 | 126.8 | 121.6 | 118.8 | 111.2 |
| plain G + LUT (parity, A+B) | 430.4 | 229.7 | 143.9 | 127.6 | 121.6 | 116.5 | 110.7 |

z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.802 | 1.903 | 1.795 | 1.8 | 1.729 | 1.686 | 1.724 |
| official + LUT (parity) | 1.84 | 1.92 | 1.809 | 1.817 | 1.737 | 1.689 | 1.717 |
| plain W | 1.914 | 1.621 | 1.446 | 1.541 | 1.436 | 1.426 | 1.458 |
| robust W (= gun17 row 3) | 1.946 | 1.634 | 1.457 | 1.544 | 1.436 | 1.432 | 1.46 |
| plain G | 1.616 | 1.615 | 1.448 | 1.537 | 1.436 | 1.428 | 1.458 |
| robust G (W-chi2 drop) | 1.767 | 1.64 | 1.452 | 1.541 | 1.436 | 1.433 | 1.459 |
| robust G | 1.643 | 1.609 | 1.451 | 1.541 | 1.436 | 1.433 | 1.459 |
| robust G + LUT (A<->B) | 1.661 | 1.618 | 1.451 | 1.529 | 1.439 | 1.443 | 1.457 |
| robust G + LUT (parity, A+B) | 1.631 | 1.623 | 1.457 | 1.525 | 1.432 | 1.489 | 1.46 |
| plain G + LUT (parity, A+B) | 1.614 | 1.63 | 1.451 | 1.522 | 1.429 | 1.49 | 1.463 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 2.68 | 1.311 | 0.7158 | 0.5275 | 0.4793 | 0.4414 | 0.4607 |
| official + LUT (parity) | 2.58 | 1.275 | 0.6755 | 0.5149 | 0.5029 | 0.4474 | 0.4383 |
| plain W | 2.824 | 1.317 | 0.6894 | 0.4792 | 0.4567 | 0.4167 | 0.4214 |
| robust W (= gun17 row 3) | 2.964 | 1.354 | 0.6951 | 0.4782 | 0.4616 | 0.4196 | 0.4243 |
| plain G | 2.696 | 1.321 | 0.6893 | 0.4793 | 0.4575 | 0.4168 | 0.4212 |
| robust G (W-chi2 drop) | 2.857 | 1.346 | 0.6928 | 0.4787 | 0.4622 | 0.4188 | 0.4239 |
| robust G | 2.741 | 1.324 | 0.6903 | 0.4787 | 0.4622 | 0.4188 | 0.4239 |
| robust G + LUT (A<->B) | 2.668 | 1.257 | 0.6505 | 0.4753 | 0.4834 | 0.4648 | 0.4845 |
| robust G + LUT (parity, A+B) | 2.445 | 1.219 | 0.6368 | 0.4765 | 0.4736 | 0.424 | 0.4112 |
| plain G + LUT (parity, A+B) | 2.477 | 1.215 | 0.6363 | 0.4735 | 0.4719 | 0.4214 | 0.4074 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 1.302 | 1.347 | 1.887 | 3.396 | 5.721 | 7.759 | 11.21 |
| official + LUT (parity) | 1.274 | 1.229 | 1.8 | 3.418 | 5.926 | 7.667 | 10.12 |
| plain W | 1.31 | 1.277 | 1.733 | 3.133 | 5.163 | 7.006 | 10.04 |
| robust W (= gun17 row 3) | 1.342 | 1.304 | 1.741 | 3.105 | 5.188 | 7.045 | 10.06 |
| plain G | 1.327 | 1.318 | 1.748 | 3.111 | 5.156 | 7.022 | 10.04 |
| robust G (W-chi2 drop) | 1.384 | 1.365 | 1.763 | 3.111 | 5.187 | 7.045 | 10.06 |
| robust G | 1.341 | 1.32 | 1.753 | 3.111 | 5.187 | 7.045 | 10.06 |
| robust G + LUT (A<->B) | 1.232 | 1.211 | 1.646 | 3.079 | 5.193 | 6.851 | 9.888 |
| robust G + LUT (parity, A+B) | 1.206 | 1.204 | 1.642 | 3.076 | 5.31 | 6.961 | 9.16 |
| plain G + LUT (parity, A+B) | 1.191 | 1.201 | 1.635 | 3.084 | 5.357 | 6.919 | 9.131 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 30.8 | 26.01 | 23.16 | 22.51 | 22.12 | 21.51 | 21.96 |
| official + LUT (parity) | 31.01 | 25.87 | 23.14 | 23.31 | 22.2 | 21.71 | 21.99 |
| plain W | 30.99 | 22.83 | 18.17 | 18.23 | 17.76 | 16.7 | 17.42 |
| robust W (= gun17 row 3) | 30.72 | 23.1 | 18.19 | 18.26 | 17.76 | 16.84 | 17.45 |
| plain G | 28.63 | 21.83 | 18.13 | 18.14 | 17.76 | 16.71 | 17.41 |
| robust G (W-chi2 drop) | 29.74 | 22.22 | 18.16 | 18.14 | 17.76 | 16.85 | 17.44 |
| robust G | 28.93 | 21.69 | 18.15 | 18.14 | 17.76 | 16.85 | 17.44 |
| robust G + LUT (A<->B) | 29.1 | 22.16 | 18.27 | 18.48 | 17.73 | 17.08 | 17.78 |
| robust G + LUT (parity, A+B) | 29.41 | 21.82 | 18.42 | 18.72 | 18.09 | 17.09 | 17.57 |
| plain G + LUT (parity, A+B) | 29.3 | 22.16 | 18.37 | 18.63 | 18 | 16.95 | 17.54 |

### mode free (extended track stubs, free d0), |eta| endcap; 39616 muons with an official genuine track, 39616 common

muons per bin: 2-5: 756, 5-10: 1173, 10-30: 4737, 30-65: 1438, 65-100: 1349, 100-135: 1308, >=135: 2547


d0 [um]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 671.9 | 390 | 246.7 | 202.8 | 206.7 | 200.8 | 198 |
| official + LUT (parity) | 526.4 | 346.2 | 232.1 | 204.8 | 225.4 | 161 | 161.6 |
| plain W | 845.9 | 418 | 222.1 | 179.8 | 165.3 | 169.8 | 168.8 |
| robust W (= gun17 row 3) | 836.8 | 417.6 | 222.9 | 180.1 | 165.7 | 169.8 | 167.8 |
| plain G | 768.3 | 398.5 | 221 | 179 | 165.2 | 169.8 | 168.8 |
| robust G (W-chi2 drop) | 794.7 | 402.8 | 221.6 | 179.7 | 165.7 | 169.8 | 167.8 |
| robust G | 767.3 | 398.9 | 221.7 | 179.7 | 165.7 | 169.8 | 167.8 |
| robust G + LUT (A<->B) | 783.9 | 399 | 222.8 | 195.5 | 194.4 | 198.3 | 194.6 |
| robust G + LUT (parity, A+B) | 579.4 | 326.3 | 200.9 | 181 | 178 | 155.7 | 138.4 |
| plain G + LUT (parity, A+B) | 570.6 | 323.8 | 200.7 | 181.3 | 176.3 | 154.2 | 138.5 |

z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 3.559 | 3.17 | 3.109 | 2.992 | 2.982 | 2.995 | 3.102 |
| official + LUT (parity) | 3.613 | 3.208 | 3.132 | 2.992 | 3.063 | 3.108 | 3.113 |
| plain W | 3.889 | 2.988 | 2.658 | 2.529 | 2.513 | 2.524 | 2.631 |
| robust W (= gun17 row 3) | 3.723 | 2.997 | 2.657 | 2.546 | 2.526 | 2.537 | 2.628 |
| plain G | 3.466 | 2.93 | 2.661 | 2.528 | 2.513 | 2.524 | 2.631 |
| robust G (W-chi2 drop) | 3.521 | 2.992 | 2.661 | 2.545 | 2.527 | 2.537 | 2.628 |
| robust G | 3.533 | 2.948 | 2.661 | 2.545 | 2.527 | 2.537 | 2.628 |
| robust G + LUT (A<->B) | 3.612 | 2.97 | 2.659 | 2.573 | 2.59 | 2.553 | 2.625 |
| robust G + LUT (parity, A+B) | 3.538 | 2.959 | 2.661 | 2.619 | 2.475 | 2.538 | 2.644 |
| plain G + LUT (parity, A+B) | 3.523 | 2.936 | 2.662 | 2.6 | 2.469 | 2.528 | 2.646 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 4.394 | 2.355 | 1.272 | 0.9365 | 0.9144 | 0.8984 | 0.8786 |
| official + LUT (parity) | 3.414 | 1.993 | 1.147 | 0.9333 | 1.042 | 0.6895 | 0.7324 |
| plain W | 4.998 | 2.448 | 1.18 | 0.8427 | 0.7494 | 0.7448 | 0.7418 |
| robust W (= gun17 row 3) | 5.033 | 2.454 | 1.186 | 0.8392 | 0.7531 | 0.7448 | 0.7398 |
| plain G | 4.887 | 2.446 | 1.181 | 0.8361 | 0.7498 | 0.7451 | 0.7417 |
| robust G (W-chi2 drop) | 4.968 | 2.439 | 1.189 | 0.8357 | 0.7541 | 0.7451 | 0.7398 |
| robust G | 4.895 | 2.437 | 1.187 | 0.8357 | 0.7541 | 0.7451 | 0.7398 |
| robust G + LUT (A<->B) | 4.921 | 2.399 | 1.145 | 0.8634 | 0.8942 | 0.9332 | 0.9232 |
| robust G + LUT (parity, A+B) | 3.625 | 1.922 | 1.031 | 0.8295 | 0.8147 | 0.6704 | 0.6122 |
| plain G + LUT (parity, A+B) | 3.651 | 1.928 | 1.029 | 0.8263 | 0.8119 | 0.6692 | 0.614 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 2.193 | 2.591 | 4 | 7.719 | 15.13 | 21.54 | 29.95 |
| official + LUT (parity) | 1.954 | 2.407 | 3.845 | 7.769 | 17.04 | 15.86 | 19.82 |
| plain W | 2.234 | 2.333 | 3.464 | 6.872 | 11.95 | 17.49 | 24.27 |
| robust W (= gun17 row 3) | 2.352 | 2.382 | 3.478 | 6.896 | 12.1 | 17.49 | 23.84 |
| plain G | 2.092 | 2.251 | 3.455 | 6.841 | 11.94 | 17.49 | 24.27 |
| robust G (W-chi2 drop) | 2.26 | 2.347 | 3.469 | 6.901 | 12.1 | 17.49 | 23.83 |
| robust G | 2.125 | 2.263 | 3.468 | 6.901 | 12.1 | 17.49 | 23.83 |
| robust G + LUT (A<->B) | 2.22 | 2.329 | 3.507 | 6.469 | 11.47 | 16.7 | 22.98 |
| robust G + LUT (parity, A+B) | 1.903 | 2.145 | 3.223 | 6.903 | 13.98 | 14.85 | 16.65 |
| plain G + LUT (parity, A+B) | 1.927 | 2.118 | 3.2 | 6.876 | 13.84 | 14.86 | 16.84 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official | 34.2 | 24.25 | 19.82 | 19.22 | 18.38 | 18.82 | 19.4 |
| official + LUT (parity) | 33.22 | 25.03 | 19.87 | 19.48 | 18.37 | 19.36 | 19.58 |
| plain W | 38.11 | 22.18 | 17.76 | 16.2 | 16.15 | 15.93 | 16.5 |
| robust W (= gun17 row 3) | 34.83 | 22.45 | 17.7 | 16.26 | 16.24 | 15.95 | 16.52 |
| plain G | 34.18 | 22.28 | 17.76 | 16.18 | 16.15 | 15.93 | 16.5 |
| robust G (W-chi2 drop) | 33.24 | 22.56 | 17.71 | 16.26 | 16.24 | 15.95 | 16.52 |
| robust G | 34.07 | 22.15 | 17.72 | 16.26 | 16.24 | 15.95 | 16.52 |
| robust G + LUT (A<->B) | 34.12 | 22.56 | 17.71 | 16.65 | 16.43 | 16.05 | 16.37 |
| robust G + LUT (parity, A+B) | 33.53 | 22.68 | 17.54 | 16.42 | 16.27 | 16.03 | 16.76 |
| plain G + LUT (parity, A+B) | 33.33 | 22.56 | 17.61 | 16.43 | 16.01 | 15.98 | 16.76 |

### median pT error [%] (pT 2-5 GeV, beam mode) by |eta| slice

| |eta| | muons | official | plain W | plain G | robust G |
|---|---|---|---|---|
| 0-0.4 | 340 | -0.40 (s68 0.75) | -0.32 (s68 0.65) | -0.39 (s68 0.63) | -0.39 (s68 0.64) |
| 0.4-0.9 | 463 | -0.25 (s68 0.89) | -0.18 (s68 0.81) | -0.28 (s68 0.73) | -0.28 (s68 0.74) |
| 0.9-1.2 | 242 | +0.14 (s68 1.00) | +0.19 (s68 0.98) | +0.34 (s68 0.85) | +0.33 (s68 0.88) |
| 1.2-1.6 | 369 | +0.51 (s68 1.15) | +0.66 (s68 1.19) | +1.10 (s68 1.21) | +1.10 (s68 1.20) |
| 1.6-2.0 | 387 | +1.15 (s68 1.53) | +1.49 (s68 1.51) | +2.28 (s68 1.44) | +2.19 (s68 1.43) |
| 2.0-2.4 | 370 | +1.85 (s68 2.26) | +2.17 (s68 2.12) | +2.97 (s68 2.01) | +2.93 (s68 2.02) |

## E. Material-scale sensitivity (plain G; official and plain W for reference)

| mode | param | region | pT bin | official | plain W | plain G ms=0.25 | plain G ms=1 | plain G ms=4 |
|---|---|---|---|---|---|---|---|---|
| beam | z0 | all | 2-5 | 1.927 | 2.726 | 1.946 | 1.745 | 1.832 |
| beam | z0 | all | 5-10 | 1.814 | 1.778 | 1.608 | 1.559 | 1.586 |
| beam | z0 | all | 30-65 | 1.754 | 1.351 | 1.351 | 1.346 | 1.354 |
| beam | z0 | barrel | 2-5 | 1.039 | 1.214 | 1.039 | 1.027 | 1.018 |
| beam | z0 | barrel | 5-10 | 1.034 | 1.03 | 1.01 | 0.9985 | 1.003 |
| beam | z0 | barrel | 30-65 | 1.018 | 0.9551 | 0.9493 | 0.9463 | 0.9436 |
| beam | z0 | endcap | 2-5 | 3.589 | 5.391 | 3.691 | 3.466 | 3.538 |
| beam | z0 | endcap | 5-10 | 3.129 | 3.27 | 2.894 | 2.72 | 2.722 |
| beam | z0 | endcap | 30-65 | 2.923 | 2.236 | 2.238 | 2.24 | 2.253 |
| beam | pt | all | 2-5 | 1.412 | 1.494 | 1.661 | 1.777 | 1.87 |
| beam | pt | all | 5-10 | 1.4 | 1.419 | 1.485 | 1.601 | 1.751 |
| beam | pt | all | 30-65 | 1.987 | 1.812 | 1.811 | 1.833 | 1.885 |
| beam | pt | barrel | 2-5 | 0.8454 | 0.7814 | 0.7031 | 0.6998 | 0.7126 |
| beam | pt | barrel | 5-10 | 0.7833 | 0.678 | 0.6498 | 0.6757 | 0.7326 |
| beam | pt | barrel | 30-65 | 1.218 | 1.215 | 1.214 | 1.197 | 1.264 |
| beam | pt | endcap | 2-5 | 1.908 | 1.835 | 1.744 | 1.771 | 1.824 |
| beam | pt | endcap | 5-10 | 1.885 | 1.836 | 1.779 | 1.74 | 1.887 |
| beam | pt | endcap | 30-65 | 2.887 | 2.441 | 2.438 | 2.433 | 2.491 |
| beam | eta | all | 2-5 | 30.99 | 36.17 | 30.97 | 29.8 | 30.25 |
| beam | eta | all | 5-10 | 24.66 | 24.15 | 22.85 | 21.84 | 22.3 |
| beam | eta | all | 30-65 | 21.29 | 17.61 | 17.59 | 17.57 | 17.64 |
| beam | eta | barrel | 2-5 | 27.76 | 28.68 | 26.93 | 26.88 | 26.82 |
| beam | eta | barrel | 5-10 | 24.47 | 24.16 | 23.76 | 22.98 | 23.31 |
| beam | eta | barrel | 30-65 | 23.07 | 21.32 | 21.28 | 21.31 | 21.16 |
| beam | eta | endcap | 2-5 | 34.88 | 42.7 | 36.45 | 34.05 | 34.3 |
| beam | eta | endcap | 5-10 | 24.22 | 24.11 | 22.71 | 21.73 | 21.88 |
| beam | eta | endcap | 30-65 | 18.96 | 14.38 | 14.41 | 14.35 | 14.33 |
| free | d0 | all | 2-5 | 471.1 | 537.5 | 497.6 | 493.9 | 495.8 |
| free | d0 | all | 5-10 | 262.2 | 276.9 | 268.8 | 263.9 | 266.8 |
| free | d0 | all | 30-65 | 139.1 | 132.7 | 132.7 | 132.4 | 132.5 |
| free | d0 | barrel | 2-5 | 343 | 374.5 | 332.1 | 329.7 | 335.3 |
| free | d0 | barrel | 5-10 | 186 | 189.2 | 184.5 | 185.2 | 194.9 |
| free | d0 | barrel | 30-65 | 107.6 | 105.8 | 106 | 106.4 | 105.4 |
| free | d0 | endcap | 2-5 | 671.9 | 845.9 | 812.1 | 768.3 | 762.1 |
| free | d0 | endcap | 5-10 | 390 | 418 | 410.5 | 398.5 | 395.2 |
| free | d0 | endcap | 30-65 | 202.8 | 179.8 | 179.1 | 179 | 179.4 |
| free | z0 | all | 2-5 | 1.916 | 2.081 | 1.835 | 1.774 | 1.869 |
| free | z0 | all | 5-10 | 1.824 | 1.641 | 1.618 | 1.623 | 1.659 |
| free | z0 | all | 30-65 | 1.767 | 1.571 | 1.571 | 1.573 | 1.569 |
| free | z0 | barrel | 2-5 | 1.047 | 1.084 | 1.047 | 1.033 | 1.03 |
| free | z0 | barrel | 5-10 | 1.047 | 1.037 | 1.017 | 1.013 | 1.023 |
| free | z0 | barrel | 30-65 | 1.014 | 0.9659 | 0.9665 | 0.965 | 0.971 |
| free | z0 | endcap | 2-5 | 3.559 | 3.889 | 3.587 | 3.466 | 3.501 |
| free | z0 | endcap | 5-10 | 3.17 | 2.988 | 2.954 | 2.93 | 2.932 |
| free | z0 | endcap | 30-65 | 2.992 | 2.529 | 2.529 | 2.528 | 2.538 |
