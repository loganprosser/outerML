# Bit-accurate firmware Kalman filter vs the default float KF (gun17, same muons)

Sample: gun17 (CMSSW_17_0_0, D121, no pileup), A = flat pT 2-30 GeV, B = 30-200 GeV, 2000 events each, 40000 truth muons (TrackingParticles, pdgId 13). Beam mode (prompt, 4 parameters), as in `../kf-compare/report.md`. 1σ = (P84.13 - P15.87)/2 of (estimate - truth); z0 mm, phi mrad, pT % of the true pT, eta 1e-4. Truth z0 = `z0_helix` of the dump (same as kf-compare). All |eta|, barrel |eta| < 0.9, endcap |eta| >= 1.6 (transition omitted for brevity).

## Result in short

1. The bit-accurate chain ran on the full samples A and B (all 4000 events, not a subset). The chain's own TFP summary (AnalyzerTFP in `fw_A.log`, `fw_B.log`) reports a tracking efficiency of 0.992 (algorithmic, TFP output).
2. The firmware KF (TFP output tracks) is clearly worse than the default float KF in every parameter and every pT bin, and worse than our plain W and G fits. Same muons, all |eta|, beam mode, firmware / official / plain W / plain G:
   - pT at 10-30 GeV: 1.86 / 1.53 / 1.50 / 1.56 %; at >= 135 GeV: 9.35 / 4.93 / 4.38 / 4.38 % (barrel >= 135: 4.00 / 3.50 / 3.47 / 3.47 %; endcap >= 135: 17.4 / 8.16 / 6.56 / 6.58 %).
   - z0 at 30-65 GeV: 2.34 / 1.75 / 1.35 / 1.35 mm (barrel 1.22 / 1.02 / 0.96 / 0.95 mm; endcap 3.83 / 2.92 / 2.24 / 2.24 mm).
   - phi at >= 135 GeV: 0.213 / 0.125 / 0.111 / 0.111 mrad; eta at >= 135 GeV: 26.9 / 21.0 / 16.5 / 16.5 (1e-4).
   - At 2-5 GeV the gap is small (pT 1.55 / 1.41 / 1.49 / 1.78 %, phi 1.22 / 1.23 / 1.40 / 1.30 mrad) because multiple scattering dominates.
   So the earlier comparison against the float KF flatters the firmware: our fits beat the firmware KF by a larger margin than they beat the float KF (z0 at high pT 1.29 vs 2.33 mm, pT 4.38 vs 9.35 %).
3. The firmware chain does not fit d0: the bit-accurate emulation is 4-parameter only (`TrackTrigger/python/Setup_cfi.py:177`, "Use5ParameterFit: double precision simulation of 5 parameter fit instead of bit accurate emulation of 4 parameter fit"; `TrackFindingTracklet/plugins/ProducerKF.cc:156,176`), and the matched firmware tracks carry d0 = -999 in the ntuple. No firmware d0 comparison was possible (the 5-parameter path is the old TMTT float KF, not bit-accurate).
4. Efficiency (muons with a genuine matched prompt track, of the 40000 muons): firmware 0.9903, official float 0.9871. Barrel 0.9976 vs 0.9920, endcap 0.9871 vs 0.9861. Not lower than the float KF.
5. Cause of the resolution gap: see section C. Quantisation of the integer arithmetic is not the cause (same algorithm in double precision gives the same resolution). The gap comes from the firmware KF algorithm itself (uses fewer stubs, simpler per-stub errors), not from the tracklet/TM/DR input.

## A. How the bit-accurate chain was run

- Code read (CMSSW_17_0_0/src/L1Trigger, cluster): `TrackFindingTracklet/python/Producer_cff.py:15-19` defines ProducerTM, ProducerKF (`trklet::ProducerKF` with `HybridKalmanFilterFormats_params`), ProducerTFP (also ProducerIRin, ProducerDR, ProducerTQ). `Customize_cff.py:6-10` `fwConfig`: `Fakefit=True`, `RemovalType=""`, `DoMultipleMatches=False`, `StoreTrackBuilderOutput=True` (tracklet outputs before DR and KF). The official recipe is `TrackFindingTracklet/test/L1TrackNtupleMaker_cfg.py` option `L1TRKALGO='HYBRID_NEWKF'` (lines 192-215): `L1THybridTracks + ProducerTM + ProducerDR + ProducerKF + ProducerTQ + ProducerTFP`, `fwConfig`, `HitPatternHelperSetup.useNewKF = True`, associator on the TFP TTTracks (`ProducerTFP:TTTrackAccepted`), then `L1TrackNtupleMaker`. My `fw_cfg.py` is that recipe with the gun17 step2 file as input (see the config below).
- Inputs: `gun17/{A,B}_step2.root` (TTClusters, TTStubs, associators, MergedTrackTruth). The stored default products `l1tTTTracksFrom*`, `TTTrackAssociatorFromPixelDigis*` and `ProducerDTC` are dropped on read (`inputCommands`), and DTC, tracklet (Fakefit), TM, DR, KF, TQ, TFP and the associator are re-run in a new process FWKF. The default official collection is not re-run: its numbers are the ones already in `kf-compare/kfc_{A,B}.npz` (taken from the stored step2 tracks, as kf-compare).
- Output tracks: `ProducerTFP:TTTrackAccepted` (TTTracks after TQ and the TFP output format, i.e. the f/w output word). Parameters per muon: best-chi2 matched track of the `L1TrackNtupleMaker` (`matchtrk_*`), loosely genuine, matched to the TrackingParticle by the standard associator. `L1TrackNtupleMaker` runs with `MyProcess=13`, `TP_minNStub=TP_minNStubLayer=0` ("loose" TP selection, as the existing `*_looseTP` ntuples), TP pT > 1.9 GeV, |eta| < 2.5.
- Matching to kf-compare muons: by (pt, eta, phi) of the TrackingParticle rounded to 4 decimals (unique per muon; all 40000 muons found). The truth z0 of the ntuple (`tp_z0`, PCA) differs from the dump's `z0_helix` by a median of 1 um (99th percentile 44 um, max 0.17 mm); all rows use the dump truth.
- Not done: the chain was not run with pileup (gun17 has none); no per-hit comparison of fw vs float KF stubs (the TFP output has no stub-level truth association in the ntuple, only the nstub count).

### Commands (cluster, dir `/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-firmware/`, all inside `/cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash run.sh <cmd>`)

```
cmsRun fw_cfg.py sample=A label=fw nthreads=4                      # firmware chain, ntuple_A_fw.root   (same for B)
cmsRun fw_cfg.py sample=A label=float kfmode=float nthreads=3      # diagnostic: same KF algorithm, integer emulation off
cmsRun fw_cfg.py sample=A label=sim   kfmode=sim   nthreads=3      # diagnostic: old TMTT float KF run on the DR output (UseSimmulation, oldKFConfig)
python3 export.py ntuple_A_fw.root fw_A.npz                        # per-TP table (ROOT + numpy in the CMSSW env), same for the other 5 ntuples
python3 compare.py <dir with kfc_{A,B}.npz and fw*_{A,B}.npz> .    # (Mac, numpy only) writes tables.md and report.json
```

`kfc_{A,B}.npz` are copied from `../kf-compare/` on the cluster. Run time was ~2 minutes per sample (the cluster was at load 190-230 of 192 CPUs from other users; I used 3-4 threads per job, at most 4 jobs at once; no GPU). A 20-event test run came first.

`fw_cfg.py` (verbatim, in this folder; chain part):

```
fwConfig(process); process.HitPatternHelperSetup.useNewKF = True
process.TTTrackAssociatorFromPixelDigis.TTTracks = cms.VInputTag(cms.InputTag('ProducerTFP', 'TTTrackAccepted'))
process.dtc = cms.Path(process.StubAssociator + process.ProducerDTC)
process.HybridNewKF = cms.Sequence(process.L1THybridTracks + process.ProducerTM + process.ProducerDR + process.ProducerKF + process.ProducerTQ + process.ProducerTFP)
process.trk = cms.Path(process.HybridNewKF + process.TrackTriggerAssociatorTracks + process.Analyzer{Tracklet,TM,DR,KF,TQ,TFP})
process.L1TrackNtuple = L1TrackNtupleMaker.clone(MyProcess=13, L1Tk_nPar=4, L1TrackInputTag=('ProducerTFP','TTTrackAccepted'), MCTruthTrackInputTag=('TTTrackAssociatorFromPixelDigis','TTTrackAccepted'), TP_minNStub=0, TP_minNStubLayer=0)
```

Geometry `GeometryExtendedRun4D121Reco_cff`, GT `auto:phase2_realistic_T35`, era `Phase2C22I13M9` (as the gun17 step2 and dump configs).

## B. What the firmware KF is (read in `TrackFindingTracklet/src/KalmanFilter.cc`, `State.cc`, `DataFormats.cc`, `TrackTrigger/python/Setup_cfi.py`)

- 4-parameter (inv2R, phiT, cot, zT), integer emulation of the f/w, class `trklet::KalmanFilter`; seeds are rebuilt from pairs of stubs (`NumSeedStubs = 2`, `MaxSeedingLayer = 4`, `calcSeeds` at `KalmanFilter.cc:399-460`, `Setup_cfi.py:190-192`) rather than taken from the tracklet seed; `UseTTStubResiduals = True` (stub r, phi, z taken from the TTStub position, `Setup_cfi.py:179`).
- Per-stub error: v0 = (2 dPhi)^2, v1 = (2 dZ)^2 from the stub's DR-format half-widths (`State.cc:16-17`), i.e. the full strip width squared, one fixed value per module; no multiple-scattering term and no process noise anywhere in `KalmanFilter.cc` (grep for "scatt" finds nothing). The float KF has pitch/sqrt(12), a scattering term 0.00075/pT in the phi variance, and a tilted-module z term (`kf-compare/report.md` section A).
- Final state per candidate: `accumulator` (`KalmanFilter.cc:322-358`) keeps the state with the most "consistent" stubs, then most consistent PS stubs, not the lowest chi2; `finalize` (`:263-320`) drops stubs whose residual falls outside the format range; at least `MinLayers = 4` stub layers (`Setup_cfi.py:185`).
- Output precision (`DataFormats.cc:74-98`, `TTTrack_TrackWord.h:44-96`): rInv 15 bit, step 2*0.006/2^15 = 3.7e-7 per cm (relative to pT: 0.5 % at pT 150 GeV for the step, 0.14 % uniform 1σ); phi 12 bit over 1.5708 rad (0.38 mrad step, relative to the sector centre); tan lambda 16 bit over 16 (2.4e-4 step, about 0.7e-4 1σ in eta, vs 16-37e-4 measured); z0 12 bit over 40.9 cm (0.1 mm step). These are far below the measured resolutions except phi at high pT (step 0.38 mrad, uniform 1σ 0.11 mrad vs measured 0.21), which does contribute in quadrature at the highest pT (0.11^2 is about 27 % of 0.21^2).
- Internal KF variables: 20-bit C and R widths (`KalmanFilterFormats_cfi.py`), `EnableIntegerEmulation = True`.

## C. Why the firmware KF differs from the float KF

Evidence from the diagnostic runs (tables "DIAGNOSTIC", same events; rows: firmware, same KF algorithm with `EnableIntegerEmulation=False`, old TMTT float KF run on the firmware DR output, official):

1. Not integer quantisation inside the KF: the double-precision run of the same algorithm is as good as, or slightly worse than, the integer emulation (all |eta|, >= 135 GeV: pT 9.66 vs 9.47 %, z0 2.59 vs 2.34 mm, phi 0.218 vs 0.214 mrad, eta 28.1 vs 26.5). Output word quantisation (TFP formats above) can only explain a small part and only for phi at high pT; it is applied in the double run as well (not switched off).
2. Not the tracklet/TM/DR input, for z0 and eta: the old float KF run on the same DR output reproduces the official z0 (>= 135 GeV: 1.72 vs 1.75 mm) and eta. It does NOT reproduce the official phi and pT: 0.263 mrad and 12.6 % (worse than the firmware KF, official 0.125 mrad and 4.98 %). I did not find out why (candidates: the `simulate()` path converts the DR stubs with `UseTTStubResiduals` and takes the seed from the DR track, while the official path runs inside L1FPGATrackProducer with other seed and stub conversion; TMTT settings come from the ProducerKF PSet via `oldKFConfig`). This diagnostic therefore only supports the z0 and eta statement; the pT and phi cause is not isolated.
3. Fewer stubs: the matched firmware track has 5.13 stubs on average vs 5.74 for the official track (same muons); 49.5 % of the muons have fewer stubs in the firmware track, 47.8 % the same, 2.7 % more. The float KF keeps up to 6 layers with skipped-layer tolerance; the firmware KF's stub-residual window in `finalize` and the consistency-based selection discard hits. Fewer hits at fixed pitch directly raise the high-pT pT, phi and z0 widths.
4. Simpler weighting: fixed (2 dPhi)^2 / (2 dZ)^2 with no tilted-barrel or disk-geometry z term. The |eta| slice table (pT >= 30 GeV, firmware / official) is worst where geometry is least barrel-like: pT ratio 1.13 (|eta| < 0.4), 1.22 (0.4-0.9), 1.48 (0.9-1.2), 2.9 (1.2-1.6), 2.6 (1.6-2.0), 1.45 (2.0-2.4). The 1.2-2.0 region is where tilted barrel modules and the first disks dominate. This is consistent with a geometry-blind weighting, but I did not run a test that isolates it; it is a hypothesis.
5. Bias: median z0 error of the firmware track +0.20 mm in all pT bins (official -0.01 mm, TMTT float on DR output -0.01 mm); the double-precision run of the firmware algorithm has the same +0.20 mm, so it is algorithmic (not integer rounding). Median pT error +0.24 % (official +0.49 %). Not corrected for in the tables (1σ is bias-insensitive).
6. Efficiency: the firmware chain is not less efficient (0.9903 vs 0.9871). Different definitions: official numbers use "genuine" tracks of the stored association in kf-compare, the firmware ones use the ntuple maker's matched-track count (genuine or loosely genuine). Duplicates: firmware chain duplicate rate 0.034 per its own analyzer (after DR); not compared with the official chain.

Direct per-muon comparison (firmware minus official, same muon): s68 of the z0 difference is 1.3-1.4 mm at all pT, of the pT difference 0.48 % (2-5 GeV) to 7.3 % (>= 135 GeV), median z0 +0.2 mm.

## D. Caveats

- Truth muons are those with offline rechits in the kf-compare dump (20000 per sample); the denominator of the efficiencies is that set. Muons without any track in a collection are excluded from the 1σ rows. The "common" set (firmware and official and our fits present) has 39447 muons; the firmware-only table at the end of the tables covers all 39614 muons with a firmware track.
- Firmware numbers use the TFP output (after TQ and output formatting). I did not check the KF-stage output separately (for the 4-parameter emulation ProducerKF does not produce TTTracks, `ProducerKF.cc:156-185`).
- The best-chi2 track per muon is chosen by the ntuple maker's chi2/dof (a firmware chi2 definition for the firmware tracks, a different one for the official); with 1.14 tracks per TFP and duplicate rate 0.034 this changes few muons.
- Our plain W and G rows are exactly the kf-compare rows (beam line constraint d0 = 0 +- 10 um on the official stubs); reproduced here from `kfc_{A,B}.npz`; numbers match kf-compare/report.md (e.g. all |eta| z0 2-5 GeV: official 1.92 mm, plain W 2.73, plain G 1.74).
- The diagnostic "sim" mode is not understood for pT and phi (section C.2). Its common set is the 38178 muons with a track in all four rows (it is 95.6 % efficient).
- Default Setup values were used (`TrackTrigger/python/Setup_cfi.py`, e.g. truncation enabled `EnableTruncation=True`, 360 MHz); the reducedConfig and the `Demonstrator` flow were not used.
- No pileup, no displaced tracks, no 5-parameter firmware comparison.

## E. Tables (generated by `compare.py`)

Rows: firmware KF (bit-accurate), official KF (float, default), plain W and plain G (ours). Common muons only unless the heading says otherwise.

### |eta| all, common muons: firmware, official and our fits all present

muons per bin: 2-5: 2168, 5-10: 3544, 10-30: 14000, 30-65: 4168, 65-100: 4147, 100-135: 3903, >=135: 7517


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 2.588 | 2.353 | 2.353 | 2.335 | 2.317 | 2.293 | 2.333 |
| official KF (float, default) | 1.923 | 1.809 | 1.734 | 1.753 | 1.719 | 1.679 | 1.73 |
| plain W (ours) | 2.727 | 1.777 | 1.41 | 1.351 | 1.291 | 1.301 | 1.292 |
| plain G (ours, scattering) | 1.744 | 1.558 | 1.379 | 1.345 | 1.291 | 1.302 | 1.292 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.22 | 0.583 | 0.3149 | 0.2346 | 0.2152 | 0.2107 | 0.2134 |
| official KF (float, default) | 1.225 | 0.5675 | 0.2709 | 0.1608 | 0.138 | 0.1302 | 0.1246 |
| plain W (ours) | 1.401 | 0.6343 | 0.2746 | 0.1511 | 0.1243 | 0.1158 | 0.1113 |
| plain G (ours, scattering) | 1.297 | 0.5865 | 0.2682 | 0.1508 | 0.1237 | 0.1159 | 0.1114 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.549 | 1.52 | 1.86 | 2.931 | 4.602 | 6.267 | 9.349 |
| official KF (float, default) | 1.412 | 1.4 | 1.527 | 1.986 | 2.785 | 3.669 | 4.933 |
| plain W (ours) | 1.493 | 1.419 | 1.504 | 1.813 | 2.51 | 3.252 | 4.38 |
| plain G (ours, scattering) | 1.777 | 1.6 | 1.56 | 1.834 | 2.514 | 3.264 | 4.378 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 37.03 | 29.51 | 27.33 | 26.47 | 26.53 | 26.62 | 26.95 |
| official KF (float, default) | 31.05 | 24.66 | 21.64 | 21.26 | 21.04 | 20.94 | 21 |
| plain W (ours) | 36.22 | 24.17 | 18.72 | 17.61 | 16.75 | 16.66 | 16.48 |
| plain G (ours, scattering) | 29.82 | 21.85 | 18.44 | 17.57 | 16.76 | 16.66 | 16.48 |

### |eta| barrel, common muons: firmware, official and our fits all present

muons per bin: 2-5: 803, 5-10: 1331, 10-30: 5206, 30-65: 1521, 65-100: 1563, 100-135: 1458, >=135: 2787


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.3 | 1.189 | 1.195 | 1.223 | 1.187 | 1.216 | 1.183 |
| official KF (float, default) | 1.039 | 1.034 | 1.005 | 1.018 | 1.045 | 1.028 | 0.9783 |
| plain W (ours) | 1.214 | 1.03 | 0.9637 | 0.9551 | 0.935 | 0.9668 | 0.9282 |
| plain G (ours, scattering) | 1.027 | 0.9985 | 0.9578 | 0.9463 | 0.9338 | 0.9668 | 0.9268 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 0.8735 | 0.4388 | 0.2347 | 0.1773 | 0.1564 | 0.155 | 0.1593 |
| official KF (float, default) | 0.8516 | 0.421 | 0.2 | 0.1267 | 0.1123 | 0.1082 | 0.1046 |
| plain W (ours) | 1.004 | 0.4786 | 0.2108 | 0.1295 | 0.1127 | 0.1075 | 0.1051 |
| plain G (ours, scattering) | 0.8326 | 0.4249 | 0.2032 | 0.1272 | 0.1135 | 0.1071 | 0.105 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 0.9036 | 0.8027 | 0.948 | 1.372 | 2.112 | 2.88 | 3.996 |
| official KF (float, default) | 0.8454 | 0.7833 | 0.88 | 1.218 | 1.781 | 2.513 | 3.497 |
| plain W (ours) | 0.7814 | 0.678 | 0.8361 | 1.215 | 1.787 | 2.459 | 3.465 |
| plain G (ours, scattering) | 0.6998 | 0.6757 | 0.838 | 1.197 | 1.802 | 2.478 | 3.469 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 32.53 | 27.61 | 26.48 | 26.49 | 26.05 | 26.63 | 25.72 |
| official KF (float, default) | 27.76 | 24.47 | 22.66 | 23.07 | 22.66 | 23.22 | 22.38 |
| plain W (ours) | 28.68 | 24.16 | 21.51 | 21.32 | 20.93 | 21.69 | 20.93 |
| plain G (ours, scattering) | 26.88 | 22.98 | 21.39 | 21.31 | 20.91 | 21.69 | 20.94 |

### |eta| endcap, common muons: firmware, official and our fits all present

muons per bin: 2-5: 754, 5-10: 1169, 10-30: 4712, 30-65: 1434, 65-100: 1348, 100-135: 1304, >=135: 2539


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 4.545 | 4.128 | 4.183 | 3.832 | 4.056 | 4.295 | 4.264 |
| official KF (float, default) | 3.597 | 3.13 | 3.079 | 2.92 | 2.973 | 2.963 | 3.067 |
| plain W (ours) | 5.407 | 3.267 | 2.394 | 2.236 | 2.162 | 2.184 | 2.191 |
| plain G (ours, scattering) | 3.455 | 2.723 | 2.331 | 2.237 | 2.16 | 2.18 | 2.19 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.648 | 0.7973 | 0.428 | 0.3033 | 0.2837 | 0.2798 | 0.291 |
| official KF (float, default) | 1.714 | 0.8549 | 0.3727 | 0.2157 | 0.1761 | 0.1705 | 0.1561 |
| plain W (ours) | 1.955 | 0.948 | 0.3772 | 0.191 | 0.1448 | 0.134 | 0.1269 |
| plain G (ours, scattering) | 2.002 | 0.9477 | 0.3765 | 0.1904 | 0.145 | 0.1341 | 0.1271 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 2.201 | 2.247 | 2.894 | 4.849 | 8.098 | 11.64 | 17.39 |
| official KF (float, default) | 1.913 | 1.886 | 2.096 | 2.887 | 4.669 | 6.261 | 8.155 |
| plain W (ours) | 1.835 | 1.834 | 1.929 | 2.442 | 3.685 | 4.749 | 6.563 |
| plain G (ours, scattering) | 1.768 | 1.741 | 1.906 | 2.437 | 3.674 | 4.726 | 6.578 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 40.26 | 28.67 | 26.31 | 24.85 | 24.84 | 25.29 | 26.13 |
| official KF (float, default) | 34.93 | 24.21 | 19.47 | 18.93 | 18.23 | 18.29 | 19.27 |
| plain W (ours) | 42.75 | 24.14 | 16.41 | 14.41 | 13.84 | 13.91 | 14.02 |
| plain G (ours, scattering) | 34.06 | 21.74 | 16.08 | 14.43 | 13.88 | 13.94 | 14.01 |

### DIAGNOSTIC |eta| all: firmware variants, 38178 muons with a track in all four rows


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 2.599 | 2.336 | 2.356 | 2.347 | 2.319 | 2.298 | 2.337 |
| firmware chain, KF in double precision | 2.885 | 2.508 | 2.572 | 2.61 | 2.529 | 2.598 | 2.586 |
| firmware chain, TMTT float KF | 1.914 | 1.776 | 1.748 | 1.754 | 1.747 | 1.687 | 1.721 |
| official KF (float, default) | 1.932 | 1.822 | 1.746 | 1.766 | 1.734 | 1.7 | 1.745 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.221 | 0.5824 | 0.3161 | 0.2368 | 0.216 | 0.2123 | 0.2143 |
| firmware chain, KF in double precision | 1.202 | 0.6001 | 0.3181 | 0.2388 | 0.2198 | 0.2171 | 0.2179 |
| firmware chain, TMTT float KF | 1.245 | 0.6022 | 0.3682 | 0.2921 | 0.2561 | 0.259 | 0.2631 |
| official KF (float, default) | 1.23 | 0.5704 | 0.2721 | 0.1619 | 0.1388 | 0.1322 | 0.1252 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.553 | 1.524 | 1.87 | 2.981 | 4.686 | 6.415 | 9.472 |
| firmware chain, KF in double precision | 1.571 | 1.542 | 1.888 | 3.023 | 4.765 | 6.622 | 9.657 |
| firmware chain, TMTT float KF | 1.522 | 1.585 | 2.217 | 3.814 | 5.806 | 8.31 | 12.56 |
| official KF (float, default) | 1.415 | 1.409 | 1.535 | 1.998 | 2.81 | 3.754 | 4.978 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 36.74 | 29.24 | 27.05 | 26.18 | 26.16 | 26.29 | 26.49 |
| firmware chain, KF in double precision | 38.56 | 30.39 | 28.5 | 28.04 | 27.18 | 28.27 | 28.08 |
| firmware chain, TMTT float KF | 31.11 | 24.34 | 21.54 | 21.42 | 21.24 | 20.69 | 20.81 |
| official KF (float, default) | 30.9 | 24.67 | 21.67 | 21.26 | 20.99 | 20.89 | 20.96 |

### DIAGNOSTIC |eta| barrel: firmware variants, 13882 muons with a track in all four rows


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.284 | 1.177 | 1.181 | 1.204 | 1.167 | 1.19 | 1.162 |
| firmware chain, KF in double precision | 1.323 | 1.257 | 1.264 | 1.28 | 1.23 | 1.321 | 1.254 |
| firmware chain, TMTT float KF | 1.046 | 0.978 | 0.9704 | 0.9993 | 0.9868 | 0.9606 | 0.9569 |
| official KF (float, default) | 1.049 | 1.042 | 1.008 | 1.024 | 1.047 | 1.031 | 0.9834 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 0.871 | 0.4414 | 0.2344 | 0.1784 | 0.156 | 0.1573 | 0.1602 |
| firmware chain, KF in double precision | 0.8636 | 0.4368 | 0.2368 | 0.1817 | 0.1564 | 0.1604 | 0.1621 |
| firmware chain, TMTT float KF | 0.8657 | 0.4263 | 0.2281 | 0.1672 | 0.1475 | 0.1505 | 0.1491 |
| official KF (float, default) | 0.8505 | 0.4206 | 0.2003 | 0.1261 | 0.1125 | 0.1093 | 0.1051 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 0.8896 | 0.8108 | 0.9487 | 1.371 | 2.116 | 2.89 | 4.011 |
| firmware chain, KF in double precision | 0.9142 | 0.8608 | 0.9801 | 1.454 | 2.183 | 3.063 | 4.27 |
| firmware chain, TMTT float KF | 0.9273 | 0.8184 | 0.906 | 1.315 | 1.891 | 2.665 | 3.758 |
| official KF (float, default) | 0.8406 | 0.7874 | 0.879 | 1.21 | 1.77 | 2.54 | 3.543 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 32.09 | 26.88 | 26 | 26.03 | 25.33 | 25.89 | 25.03 |
| firmware chain, KF in double precision | 34.42 | 28.47 | 27.7 | 28.35 | 26.67 | 27.74 | 26.99 |
| firmware chain, TMTT float KF | 27.69 | 23.8 | 22 | 22.55 | 21.73 | 21.71 | 21.14 |
| official KF (float, default) | 27.82 | 24.39 | 22.82 | 23.05 | 22.73 | 23.12 | 22.39 |

### DIAGNOSTIC |eta| endcap: firmware variants, 13027 muons with a track in all four rows


z0 [mm]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 4.545 | 4.143 | 4.17 | 3.843 | 4.047 | 4.289 | 4.263 |
| firmware chain, KF in double precision | 4.711 | 4.218 | 4.231 | 4.063 | 4.206 | 4.371 | 4.26 |
| firmware chain, TMTT float KF | 3.49 | 3.11 | 3.106 | 2.9 | 3.054 | 3.026 | 2.995 |
| official KF (float, default) | 3.598 | 3.138 | 3.079 | 2.935 | 2.973 | 2.969 | 3.064 |

phi [mrad]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 1.649 | 0.8 | 0.4276 | 0.3031 | 0.2834 | 0.2797 | 0.2908 |
| firmware chain, KF in double precision | 1.63 | 0.8161 | 0.4316 | 0.3052 | 0.2849 | 0.2892 | 0.2939 |
| firmware chain, TMTT float KF | 1.81 | 0.9395 | 0.6146 | 0.4908 | 0.4443 | 0.4584 | 0.4588 |
| official KF (float, default) | 1.713 | 0.8539 | 0.3728 | 0.2152 | 0.1763 | 0.171 | 0.1563 |

pt [%]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 2.202 | 2.245 | 2.897 | 4.845 | 8.09 | 11.6 | 17.24 |
| firmware chain, KF in double precision | 2.216 | 2.215 | 2.944 | 4.897 | 8.477 | 12.15 | 17.28 |
| firmware chain, TMTT float KF | 2.049 | 2.445 | 4.035 | 8.74 | 13.74 | 21.33 | 32.18 |
| official KF (float, default) | 1.927 | 1.888 | 2.108 | 2.876 | 4.659 | 6.311 | 8.164 |

eta [1e-4]

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| firmware KF (bit-accurate) | 40.16 | 28.61 | 26.09 | 24.9 | 24.78 | 25.08 | 25.96 |
| firmware chain, KF in double precision | 40.81 | 29.48 | 26.34 | 25.73 | 24.63 | 26.02 | 26.1 |
| firmware chain, TMTT float KF | 36 | 23.89 | 19.76 | 19.28 | 19.17 | 18.7 | 18.94 |
| official KF (float, default) | 34.83 | 24.21 | 19.45 | 19.02 | 18.2 | 18.31 | 19.24 |

### efficiency: fraction of muons with >=1 genuine matched prompt track

| |eta| | row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 | all |
|---|---|---|---|---|---|---|---|---|---|
| all | firmware | 0.9878 | 0.9891 | 0.9902 | 0.9901 | 0.9919 | 0.9911 | 0.9908 | 0.9903 |
| all | official | 0.9832 | 0.9872 | 0.9870 | 0.9867 | 0.9886 | 0.9894 | 0.9868 | 0.9871 |
| all | KF algorithm of firmware, double precision | 0.9878 | 0.9897 | 0.9899 | 0.9905 | 0.9917 | 0.9916 | 0.9907 | 0.9903 |
| all | TMTT float KF on the firmware DR output | 0.9552 | 0.9588 | 0.9572 | 0.9543 | 0.9569 | 0.9534 | 0.9527 | 0.9557 |
| barrel | firmware | 0.9938 | 0.9970 | 0.9983 | 0.9987 | 0.9981 | 0.9966 | 0.9975 | 0.9976 |
| barrel | official | 0.9889 | 0.9948 | 0.9931 | 0.9941 | 0.9892 | 0.9918 | 0.9901 | 0.9920 |
| barrel | KF algorithm of firmware, double precision | 0.9951 | 0.9970 | 0.9983 | 0.9987 | 0.9981 | 0.9966 | 0.9975 | 0.9977 |
| barrel | TMTT float KF on the firmware DR output | 0.9495 | 0.9462 | 0.9449 | 0.9359 | 0.9367 | 0.9306 | 0.9311 | 0.9394 |
| endcap | firmware | 0.9921 | 0.9824 | 0.9873 | 0.9843 | 0.9861 | 0.9872 | 0.9895 | 0.9871 |
| endcap | official | 0.9934 | 0.9791 | 0.9864 | 0.9822 | 0.9861 | 0.9872 | 0.9880 | 0.9861 |
| endcap | KF algorithm of firmware, double precision | 0.9934 | 0.9833 | 0.9866 | 0.9856 | 0.9861 | 0.9887 | 0.9907 | 0.9875 |
| endcap | TMTT float KF on the firmware DR output | 0.9738 | 0.9649 | 0.9672 | 0.9651 | 0.9722 | 0.9706 | 0.9697 | 0.9685 |

### |eta| slices, pT >= 30 GeV, common muons: 1 sigma firmware / official (ratio)

| |eta| | muons | z0 [mm] | phi [mrad] | pT [%] | eta [1e-4] |
|---|---|---|---|---|---|
| 0-0.4 | 3287 | 1.127 / 0.9154 (1.23) | 0.1606 / 0.1166 (1.38) | 2.738 / 2.418 (1.13) | 26.9 / 22.96 (1.17) |
| 0.4-0.9 | 4042 | 1.259 / 1.098 (1.15) | 0.1623 / 0.1069 (1.52) | 2.737 / 2.237 (1.22) | 25.58 / 22.58 (1.13) |
| 0.9-1.2 | 2531 | 1.952 / 1.512 (1.29) | 0.1966 / 0.1271 (1.55) | 4.706 / 3.176 (1.48) | 29.51 / 23.16 (1.27) |
| 1.2-1.6 | 3250 | 2.69 / 1.897 (1.42) | 0.2669 / 0.1334 (2.00) | 8.837 / 3.031 (2.92) | 29.16 / 20.87 (1.40) |
| 1.6-2.0 | 3229 | 3.775 / 2.707 (1.39) | 0.2923 / 0.1484 (1.97) | 10.34 / 3.989 (2.59) | 27.53 / 19.62 (1.40) |
| 2.0-2.4 | 3396 | 4.501 / 3.283 (1.37) | 0.2862 / 0.2007 (1.43) | 10.96 / 7.569 (1.45) | 23.23 / 18.16 (1.28) |

### firmware minus official, same muon (common set): s68 of the difference and median

| quantity | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| z0 [mm] s68 | 1.404 | 1.295 | 1.373 | 1.274 | 1.323 | 1.395 | 1.385 |
| z0 [mm] median | +0.245 | +0.226 | +0.22 | +0.183 | +0.224 | +0.208 | +0.188 |
| phi [mrad] s68 | 0.364 | 0.2289 | 0.1815 | 0.1682 | 0.1652 | 0.1697 | 0.1704 |
| phi [mrad] median | +0.0279 | +0.0102 | +0.0104 | +0.016 | +0.007 | +0.0104 | +0.0116 |
| pt [%] s68 | 0.4785 | 0.5289 | 0.927 | 1.991 | 3.466 | 4.909 | 7.273 |
| pt [%] median | -0.0208 | -0.0535 | -0.0535 | -0.0535 | -0.0535 | -0.0535 | -0.0535 |
| eta [1e-4] s68 | 16.37 | 15.6 | 16.08 | 15.32 | 15.75 | 15.59 | 15.95 |
| eta [1e-4] median | +0.0176 | +0.1 | -0.123 | +0.54 | -0.289 | +0.183 | +0.334 |

muons 40000; firmware track 39614; official track 39486; both 39447; only firmware 167; only official 39; common with fits 39447. Stubs on the matched track: firmware 5.132, official 5.743; fraction firmware < / = / > official: 0.495 / 0.478 / 0.027


### firmware KF on all muons with a firmware track (not restricted to the common set)

| |eta| | par | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|---|
| all | z0 [mm] | 2.592 | 2.36 | 2.361 | 2.341 | 2.322 | 2.298 | 2.337 |
| all | phi [mrad] | 1.222 | 0.5826 | 0.3151 | 0.2345 | 0.215 | 0.211 | 0.2134 |
| all | pt [%] | 1.55 | 1.519 | 1.86 | 2.932 | 4.582 | 6.268 | 9.341 |
| all | eta [1e-4] | 37 | 29.63 | 27.42 | 26.56 | 26.57 | 26.63 | 27.03 |
| barrel | z0 [mm] | 1.301 | 1.189 | 1.199 | 1.223 | 1.197 | 1.223 | 1.192 |
| barrel | phi [mrad] | 0.8721 | 0.4386 | 0.2348 | 0.1775 | 0.1566 | 0.1559 | 0.1598 |
| barrel | pt [%] | 0.9038 | 0.8029 | 0.9489 | 1.373 | 2.119 | 2.87 | 3.993 |
| barrel | eta [1e-4] | 32.63 | 27.64 | 26.63 | 26.76 | 26.2 | 26.7 | 25.93 |
| endcap | z0 [mm] | 4.542 | 4.147 | 4.183 | 3.832 | 4.054 | 4.296 | 4.267 |
| endcap | phi [mrad] | 1.651 | 0.7963 | 0.4279 | 0.3031 | 0.2837 | 0.2807 | 0.291 |
| endcap | pt [%] | 2.205 | 2.243 | 2.905 | 4.859 | 8.097 | 11.65 | 17.4 |
| endcap | eta [1e-4] | 40.18 | 28.7 | 26.35 | 24.94 | 24.82 | 25.34 | 26.15 |