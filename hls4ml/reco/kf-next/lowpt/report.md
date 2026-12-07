# kf-next/lowpt: why pT at 2-5 GeV sits 1.38x above the Cramer-Rao limit (2026-12-06)

Fit: kf-holistic final (gigafitter batch fit + bend + scattering kinks + pre-first-stub kink 0.08 x/X0 at 8 cm; equal to the improved KF within noise), beam mode for pT / z0 / phi / eta, free mode for d0, with its parity cross-fitted bias LUT. Sample: gun17 test muons (A 2-30 GeV, B 30-200 GeV, 40,000; 39,486 with fit and truth). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); pT in % of pT. Better / tie / worse: paired bootstrap, 95 %, 400 resamples, 112 beam cells + 28 d0 cells.

## Result in short
- **The gap is not a fit problem.** With every stub moved onto the muon's Geant4 trajectory (measurement noise removed), pT at 2-5 GeV barely moves: 1.043 vs 1.041 % (barrel 0.669 vs 0.682 %, 2 % lower). At >= 135 GeV the same replay gives 1.57 instead of 2.50 %, so the replay works.
- **It is physics the Gaussian limit leaves out.** Synthetic stubs on the fit's own trajectory model, with perfect measurements, adding one real effect at a time (barrel, 2-5 GeV; share of the gap in quadrature):

| trajectory | barrel 1 sigma [% of pT] | all |eta| | share of the barrel gap |
|---|---|---|---|
| Gaussian kinks at the model width (the limit's assumption) | 0.469 (limit L4m 0.485) | 0.808 (L4m 0.753) | |
| Geant4 kink angles (tails) | 0.598 | 0.928 | 56 % |
| + Geant4 energy loss per segment | 0.633 | 0.969 | 18 % |
| + Geant4 bending field per segment | 0.649 | 0.999 | 8 % |
| real trajectory (material where it really is), perfect stubs | 0.669 | 1.043 | 11 % |
| real stubs = the fit | 0.682 | 1.041 | 7 % |

- **Nothing on the fit side recovers it:** scattering widths calibrated on Geant4 (core or trimmed rms, modules and/or pre-kink, parity cross-fitted): 0 to 2 better and 0 to 5 worse of 112 cells, pT at 2-5 GeV 1.036 to 1.044 %; a field-map correction per muon: no gain; a finer bias table in (|eta| 0.05 x z0): 0 better, 2 worse of 28. Earlier: heavy-tailed priors (tails/) no gain.
- **The Gaussian limit with the real kink variance** (Geant4 trimmed rms per class and |eta|) is 0.785 % at 2-5 GeV (barrel 0.555 %): fit / limit 1.33 (barrel 1.23) instead of 1.38 (1.41).
- **The measured stub errors are not the cause:** at 2-5 GeV the stub and bend residuals are 0.78-0.81 of the model in the barrel and 0.87-1.04 in the disks (PS disk bend 1.04 the only cell above it), as at high pT.
- **Endcap (section 8):** same chain with exact along-strip coordinates; shares of the endcap gap: scattering tails 32 %, energy loss + field 56 % (mostly the field), material position 7 %, along-strip box about 0 %, measurement 5 %.
- **One gain found (section 9): a field-aware trajectory.** The fit with the bending field of each module in its trajectory (two constants per module, one multiply per hit) is better than the fit in 20 of 112 cells and worse in none (d0 3 of 28 better, none worse); endcap pT at 2-5 GeV 1.654 -> 1.560 %, all |eta| at >= 135 GeV 2.501 -> 2.467 %. On the 200-pileup muons (field table from gun17): 14 better, 0 worse of 112.
- Apart from the field, the 2-5 GeV bin is information-limited for any fit on these stubs; "fit / L4m = 1.38" measures how optimistic the Gaussian limit is there, not how much a better fit could gain.

## 1. Geant4 truth dump
- `MuSim.cc` (CMSSW_17_0_0 EDAnalyzer, built in gun17/dump's CMSSW area) + `mu_cfg.py`: every PSimHit of the gun muons (TrackingParticle |pdgId| 13, signal event) in all tracker collections: global entry / exit point, momentum at entry, |p|, energy deposit, tof, field B at the mid point; SimTrack momentum at the vertex. Output musim_{A,B}.root (cluster only). Secondary electrons carry the muon's track id; only |pdg| 13, process 0 hits are used.
- Check (checks.log): the field-predicted turn between consecutive OT hits matches Geant4 (median actual / predicted 1.00009 on A, 1.00015 on B).
- Stub matching (checks.log): the stub's detId is one of the muon's lower-sensor simhit detIds for 454,642 of 454,644 official-track stubs; truth point = (entry + exit) / 2.

## 2. Energy loss and field (`truth.py`, `summ.py`)
pT a perfect constant-curvature fit of the true OT trajectory would return, with the same LUT procedure (1 sigma, % of pT):

| | 2-5 | 5-10 | 10-30 | >=135 GeV |
|---|---|---|---|---|
| energy loss + field (ct) | 0.323 | 0.229 | 0.200 | 0.195 |
| energy loss only | 0.125 | 0.061 | 0.016 | 0.002 |
| field only | 0.201 | 0.197 | 0.192 | 0.193 |
| fit | 1.041 | 0.993 | 1.065 | 2.501 |
| fit after removing ct per muon (oracle) | 1.006 | 0.976 | 1.076 | 2.491 |
| fit after removing the field term per muon | 1.045 | 0.983 | 1.081 | 2.492 |

- Momentum loss at 2-5 GeV: vertex -> first OT hit median -0.19 % (1 sigma 0.08 %), first -> last OT hit -0.22 % (1 sigma 0.14 %).
- Field (endcap): 0.37 % of pT per muon; not recoverable with a per-muon field correction or a finer table (`lutfine.md`).

## 3. Scattering against the fit's model (`summ.md`)
1 sigma of (Geant4 kink / the fit's Highland width) between consecutive OT lower hits; Gaussian share beyond 3 widths = 0.27 %:

| class | 1 sigma, bending (p 1.5-5 / >= 60 GeV) | beyond 3 widths |
|---|---|---|
| PS barrel | 0.85 / 0.71 (core width per |eta| bin: 0.85 at eta 0 to 0.34 at |eta| 2.3, matfit.log; tilted modules) | 1.1-1.8 % |
| 2S barrel | 1.10 / 1.16 | 3.6-4.4 % |
| PS disk | 0.87-0.89 | 1.2-2.1 % |
| 2S disk | 0.96-1.12 | 3.2-4.8 % |
| vertex -> first OT (model x/X0 0.08) | 1.27-1.29 | 3.2-3.7 % |

- 99.5 %-trimmed rms / model (synth.log): PS barrel 0.99 (eta 0) to 0.40, 2S barrel 1.2-1.7, PS disk 0.96-1.07, 2S disk mostly 1.3 (0.71-1.34), pre-kink 1.26-1.39.
- kf-limit's per-layer "slopes" (PS barrel 1.17-1.25, from stub residuals vs 1/pT^2) point the other way for PS; a likely reason (not tested) is that the residuals also carry the under-modelled material before the first stub.

## 4. Fits with the calibrated material (`matfit.py`, `matfit2.py`, `evalmat.md`)
Event-parity cross-fitted tables (even events calibrate odd ones), class from the module table and |eta| from the fit's own seed (FPGA-available):

| row | pT 2-5 / >=135 GeV | vs base: beam / d0 |
|---|---|---|
| base (kf-holistic final, reproduced exactly) | 1.041 / 2.501 | |
| M1 module kinks, core width | 1.044 / 2.505 | 0/112/0, 0/28/0 |
| M2 modules + pre-kink, core | 1.044 / 2.506 | 1/106/5 (phi 1/22/5), 0/28/0 |
| M3 pre-kink only, core | 1.040 / 2.501 | 1/111/0, 0/28/0 |
| M4 modules + pre-kink, trimmed-rms width | 1.036 / 2.507 | 2/107/3 (phi 1/24/3), 1/27/0 |
| M5 module kinks, trimmed-rms width | 1.037 / 2.506 | 1/111/0, 1/27/0 |

## 5. Limits with the Geant4 material (`lim5.py`, `lim6.py`, `lim5sum.md`, `lim6sum.md`)
kf-limit L4m reproduced exactly (max relative difference 0). pT, all |eta| (% of pT):

| set | 2-5 | 5-10 | 10-30 | >=135 GeV |
|---|---|---|---|---|
| fit | 1.041 | 0.993 | 1.065 | 2.501 |
| L4m (model widths) | 0.753 | 0.780 | 0.891 | 2.487 |
| L5 (Geant4 core widths) | 0.692 | 0.706 | 0.782 | 2.429 |
| L6 (Geant4 trimmed-rms widths) | 0.785 | 0.798 | 0.872 | 2.465 |
| L6, the fit's own model widths in the estimator | 0.817 | 0.825 | 0.887 | 2.466 |

- With the narrower Geant4 core the Gaussian limit drops further for all |eta| (L5 0.692 vs L4m 0.753; barrel unchanged, 0.487 vs 0.485): the gap is not a wrong material amount.
- With the Geant4 kink variance (L6) fit / limit at 2-5 GeV goes from 1.38 to 1.33 (barrel 1.41 to 1.23); the rest is energy loss, field, material position and measurement (decomposition table at the top).

## 6. Measurement errors (`meas.md`)
| class | lower hit 1 sigma / model, 2-5 / >=100 GeV | bend pseudo-hit / model, 2-5 / >=100 GeV |
|---|---|---|
| PS barrel | 0.79 / 0.75 | 0.78 / 0.87 |
| 2S barrel | 0.81 / 0.65 | 0.78 / 0.66 |
| PS disk | 0.97 / 1.01 | 1.04 / 0.98 |
| 2S disk | 0.88 / 0.96 | 0.87 / 0.96 |
Medians within 2 um of 0 (largest +1.8 um, PS barrel bend, 2-5 GeV).

## 7. Replay and synthetic stubs (`replay.py`, `synth.py`, `synth2.py`; `evalrep.md`, `evalsyn.md`, `evalsyn2.md`)
- replay: real stubs with the across-strip coordinate (lower hit, bend pseudo-hit) set to the Geant4 point; along-strip coordinate and weights unchanged. 'ideal + noise' (Gaussian noise of the measured stub error) is consistent with the real fit: pT 2-5 GeV 1.052 vs 1.041 %, 0/108/4 beam and 0/24/4 d0 cells against it.
- synth: hits on kf-holistic's trajectory model (true perigee, one kink after each stub's lower hit, pre-kink at 8 cm), projected onto the module planes, along coordinate from the real stub; kinks from Geant4 (between consecutive stubs' lower-hit entries) or drawn; synth2 adds per-segment curvature from Geant4 pT and bending field.
- Rows at 2-5 GeV, all |eta| (barrel): Gaussian at model width 0.808 (0.469), at the Geant4 core 0.810 (0.471), at the trimmed rms 0.917 (0.563), Geant4 kinks 0.928 (0.598), Geant4 kinks clipped at 3 core widths 0.876 (0.567).
- Synthetic phi is not representative (the whole inner-tracker scattering is placed at 8 cm).

## 8. Endcap chain (`synth3.py`, `evalsyn3.md`)
Synthetic rows with exact hits in all coordinates (the disks' along-strip coordinate runs along r and enters pT), and the real trajectory with all coordinates exact.
pT 1 sigma at 2-5 GeV [% of pT]:

| trajectory | endcap | barrel | all |eta| |
|---|---|---|---|
| Gaussian kinks at the model width, exact hits | 1.185 (limit L4m 1.192) | 0.478 | 0.738 |
| Geant4 kinks, exact hits | 1.355 | 0.597 | 0.921 |
| + Geant4 energy loss and field per segment | 1.608 | 0.643 | 1.002 |
| real trajectory, all coordinates exact | 1.638 | 0.667 | 1.029 |
| real trajectory, real along coordinate (replay ideal) | 1.635 | 0.669 | 1.043 |
| real stubs (the fit) | 1.654 | 0.682 | 1.041 |

- Endcap shares of 1.654^2 - 1.185^2: tails 32 %, energy loss + field 56 %, material position 7 %, along box -1 % (no effect), measurement 5 %. synth2 (real along coordinate) splits energy loss + field in the endcap as 1.436 -> 1.459 (energy loss) -> 1.644 (field).

## 9. Field-aware trajectory (`fafit.py`, `evalfa.md`)
The holistic final fit with the curvature of each trajectory segment multiplied by f = (B_z - tan(lambda) B_r) / 3.8112 T, averaged over the segment's two end modules (first segment from the beam line, B_z = 3.8112 T, B_r = 0). B_z, B_r per module = median of the CMSSW field map at the muon simhits on that module (13,179 modules; B_z 3.66-3.82 T, B_r -0.06 to 0.06 T): a property of the field map, two constants per module in firmware, plus one multiply per hit. Base row reproduces kf-holistic final exactly.

| row | pT 2-5 / >=135 GeV, all | endcap pT 2-5 | transition pT 2-5 | vs base: beam / d0 |
|---|---|---|---|---|
| base | 1.041 / 2.501 | 1.654 | 1.065 | |
| FA field-aware trajectory | 1.042 / 2.467 | 1.560 | 1.030 | 20/92/0 (pT 7, z0 5, phi 3, eta 5 better), 3/25/0 |
| FE + mean energy loss | 1.049 / 2.467 | 1.554 | 1.054 | 19/93/0, 3/25/0 |

- Other FA cells (all |eta|): z0 2-5 GeV 1.750 -> 1.727 mm, eta 2-5 GeV 29.23 -> 28.98 (1e-4), d0 2-5 GeV 404.6 -> 398.9 um.
- **Independent check, 200-pileup muons (39,468; field table from gun17, so nothing of these muons enters; `evalfapu.md`):** FA vs base 14/98/0 beam, 1/27/0 d0; pT all |eta| 2-5 GeV 0.984 -> 0.968 %, 5-10 GeV 1.053 -> 1.004 %; endcap 2-5 GeV 1.637 -> 1.679 % (tie), 5-10 GeV 1.651 -> 1.501 %; eta 2-5 GeV 31.81 -> 31.08 (1e-4).
- The earlier corrections after the fit (per-muon field factor, finer table) did not recover this: the field has to be in the trajectory the fit fits.
- **The gigafitter gains too** (`fafit2.py`, `evalfa2.md`, `evalfa2pu.md`): lower stub hits + Lorentz table, no bend, no kinks, converged weighted fit (base row = kf-holistic common.wfit exactly), with and without the field-aware trajectory:

| sample | beam / d0 vs base | pT 2-5 GeV all / endcap [% of pT] | z0 2-5 GeV [mm] | eta 2-5 GeV [1e-4] | pT >= 135 GeV [% of pT] |
|---|---|---|---|---|---|
| gun17 | 20/92/0, 3/25/0 | 1.169 -> 1.136 / 1.874 -> 1.763 | 2.654 -> 2.533 | 35.50 -> 34.88 | 3.100 -> 3.083 |
| 200 pileup | 17/95/0, 0/28/0 | 1.079 -> 1.064 / 1.943 -> 1.846 | 2.697 -> 2.406 | 38.44 -> 36.12 | 3.158 -> 3.125 |

- Not tried yet: the same in the improved Kalman filter / B1 (its propagation would use the per-module field the same way; expected to carry over since the holistic fit and the filter tie, not tested).

## Checked / not checked
- Checked (checks.log, lim5.log): the base rows of matfit, matfit2 and replay reproduce kf-holistic final exactly (max difference 0); L4m reproduced exactly; field prediction against Geant4; stub-simhit matching by detId (100 %); replay closure with measured noise.
- Not checked: endcap decomposition (the box-shaped along-strip error enters pT through r there; the synthetic keeps the real along coordinate, so endcap rows are not a clean model test); pileup; whether a non-Gaussian (e.g. Gaussian-sum) filter could exploit the kink tails beyond what tails/ tried; the calibration tables come from the test muons' Geant4 truth (event-parity cross-fitted), since the training samples kept no simhits.
- A first version matched stubs to simhits by distance (< 0.5 cm), which missed most 2S stubs (strip centre up to 2.5 cm from the crossing); meas, replay and synth were rerun with detId matching, and only the rerun numbers are quoted.

## Files and commands (cluster: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/lowpt; `bash run.sh X.py`)
1. `bash ../../l1-vs-offline/gun17/dump/run_el9.sh "cd <here> && cmsRun mu_cfg.py inp=<gun17>/A_step2.root out=musim_A.root"` (same for B; MuSim.cc in the dump's CMSSW area, `scram b`)
2. `truth.py A B` -> truth_{A,B}.npz; `summ.py` -> summ.md
3. `meas.py` -> meas.md; `matfit.py A,B` + `evalmat.py mat`; `matfit2.py A,B` + `evalmat.py mat2`
4. `lim5.py A,B`, `lim6.py A,B`, `limsum.py lim5|lim6`
5. `replay.py A,B` + `evalmat.py rep`; `synth.py A,B` + `evalmat.py syn`; `synth2.py A,B` + `evalmat.py syn2`; `lutfine.py`
Large outputs (musim_*.root, truth_*.npz, mat*_*.npz, lim*_*.npz, rep_*.npz, syn*_*.npz) stay on the cluster.
