# Final fit vs the default and firmware L1 Kalman filters with 200 pileup, efficiency and fakes

All numbers come from `results.json` and the per-sample `*_tables.md`, `*_grids.md`, `*.json` in this folder. 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); d0 in um, z0 in mm, phi in mrad, pT in % of the true pT, eta in 1e-4. Regions: barrel |eta| < 0.9, transition 0.9-1.6, endcap >= 1.6. "Final" = the kf-holistic final pipeline (`../kf-holistic/report.md` sections 1 and 3), code imported unchanged (`common.py`, `run_fits.run_row`, `report.py` LUT and bootstrap). Verdict per cell: paired bootstrap over tracks (B = 400); W = ours better with 95 % confidence, T = tie, L = worse. Beam mode = 112 cells (4 parameters x 7 pT bins x 4 regions), free mode = 140 cells (5 parameters); cells with fewer than 20 tracks are counted as T.

## 1. Result in short

1. The final fit with its bias table beats the default KF and the firmware KF at 200 pileup. PU200 muon gun, beam mode, all muons: W/T/L = 105/7/0 vs default KF, 102/10/0 vs default KF + the same table, 111/1/0 vs firmware KF. Free mode (d0): 133/7/0 vs default KF, 126/13/1 vs default KF + table. Odd events only (clean score): 101/11/0 and 99/13/0 beam, 123/17/0 and 116/24/0 free. Not one losing cell in beam mode in any sample.
2. The model holds on other data. With everything frozen from gun17 (bias table trained on all gun17 muons, module table, radiation lengths, pre-kink; no retraining, no cross-fitting) the grids are the same: PU200 muons 104/8/0 vs default KF and 110/2/0 vs firmware KF (beam). Frozen/cross-fitted sigma ratio over all cells: median 1.001, 5-95 % range 0.966-1.033 (section 4).
3. 2-10 GeV, no pileup (4000 events, 40,000 muons): the ties of gun17 are resolved. Of the 32 populated beam cells, 30 W / 2 T / 0 L vs default KF and 32/0/0 vs firmware KF; of 40 free cells 39/1/0 vs default KF.
4. Wrong stubs: with pileup 13.1 % of default prompt tracks of the signal muons carry at least one stub that belongs to another particle (ttbar: 14.5 %; no pileup: 4.0 %). Hit removal judged with the scattering-aware chi2 (R1, R2) now helps on tracks that have a wrong stub (beam, R1: 12 W / 70 T / 2 L of 84 cells) but gains little overall (14 W / 63 T / 7 L, all signal muons) and loses at 2-10 GeV without pileup (0 W / 76 T / 8 L). Not part of the final pipeline.
5. Efficiency vs fakes (ttbar PU200, maker definitions, section 5): at the same efficiency a cut on our chi2/ndf leaves fewer fakes than a cut on the default KF chi2/dof at the 95 % working point (fake fraction 0.0008 vs 0.0020, pions), the same at the 99 % point (0.0069 vs 0.0069). The firmware chain has 2.2 times more fakes uncut (0.0275 vs 0.0124) and its chi2 and TQ output barely trade any of them (0.0237 at 95 %); our chi2 on the same firmware stubs reaches 0.0007.
6. Material: disk radiation length x 2 gives 3 W / 81 T / 0 L (PU200 muons, beam), 6 W / 78 T / 0 L at 2-10 GeV without pileup, no loss anywhere (retest done, still not the default; it never loses, small gain).

## 2. Samples (what was produced, CMSSW_17_0_0, D121, era Phase2C22I13M9, GT as gun17)

| sample | events | generator | pileup | host | CPU-h | disk |
|---|---|---|---|---|---|---|
| MinBias library | 20,000 (8 x 2500) | MinBias_14TeV_pythia8_TuneCP5, GEN-SIM | none (is the library) | lnx4555 | 15.5 | 7.4 GB |
| puA | 2000 (8 shards x 250) | 5 mu pairs/event, flat pT 2-30 GeV, |eta| < 2.4 | PU200 | lnx4555 | 21.3 | 11 GB (step2 files) |
| puB | 2000 (8 x 250) | same, pT 30-200 GeV | PU200 | lnx4555 | 21.5 | 11 GB |
| tt | 1000 (10 x 100) | TTbar_14TeV_TuneCP5 | PU200 | lnx7188 | 26.1 | 5.2 GB |
| lowpt | 4000 (4 x 1000) | 5 mu pairs/event, flat pT 2-10 GeV | none | lnx4555 | 3.3 | not measured |
| ttrech | 10 | ttbar, full output, offline rechits (module constants) | PU200 | lnx7188 | not summed | small |

Total about 88 CPU-h for generation, simulation, L1 chains and dumps (fits and analysis not included, not timed). New disk 38 GB (gen 7.4, samples 30, data 0.3). Truth muons in puA + puB: 40,000; in lowpt: 40,000.

### Pileup mixing and every deviation from the standard setup

- Template: `runTheMatrix.py -w upgrade -l 34634.0 --dryRun` (TTbar_14TeV Run4D121PU, classic mixing). Step 2 there uses `--pileup AVE_200_BX_25ns --pileup_input das:/RelValMinBias_14TeV/CMSSW_16_0_0_pre2-.../GEN-SIM`. No grid access exists for us (the only proxy on the machine, `/tmp/x509up_u63526`, belongs to another user and was not touched), so the input is the local library: `--pileup_input file:gen/mb_0.root,...,mb_7.root`.
- Mixing parameters from `AVE_200_BX_25ns`: Poisson mean 200 per bunch crossing, bunch spacing 25 ns, bunch crossings -3 to +3 (7), i.e. about 1400 minimum-bias events per signal event.
- Library size and reuse: 20,000 events. Drawn without further structure, so each library event is used about 350 times over the 5000 PU events (5000 x 1400 / 20000). Pileup is therefore not independent between events (same minimum-bias events recur); this is not corrected for in the bootstrap (resampling is over tracks, not over library events). Library is TuneCP5 14 TeV GEN-SIM generated here, not the relval one.
- Digitization restricted to the tracker: `mix.digitizers` = phase-2 pixel/OT digitizer + merged truth only, and the digitization path = mix only. The standard path digitizes calorimeter, HGCal, timing and muon systems of 1400 events (measured > 10 CPU-min per event, dominated by HGCal); the tracker L1 chain does not use them.
- TrackingParticles with pT < 1 GeV are not stored (`mergedtruth.select.ptMinTP = 1.0`): storing all TPs was 37 MB per event. Consequence: stubs from lower-pT particles have no TP, so they count as wrong stubs; a track whose only true TP is below 1 GeV is counted as a fake. Tracks with pT > 2 GeV from such particles are rare; not quantified.
- Step-2 output trimmed to TT clusters/stubs/associators/tracks, tracker digis, TPs, genParticles. Not run (as gun17): L1, L1P2GT, DIGI2RAW, HLT.
- Conditions as gun17: step 1 `auto:phase2_realistic_T35_13TeV`, beamspot DBrealisticHLLHC, step 2 `auto:phase2_realistic_T35`. Muon gun as gun17 (FlatRandomPtGunProducer, 5 pairs/event). Seeds and `firstEvent` per shard so event numbers are unique.
- L1 chains: default hybrid prompt and extended tracks as stored by step 2 (same as gun17); firmware chain `HYBRID_NEWKF` re-run on the step-2 stubs (`dump_cfg.py chain=fw`, same as `../kf-firmware/fw_cfg.py`: DTC, tracklet Fakefit, TM, DR, bit-accurate KF, TQ, TFP).
- Dump: `plugin/L1VPU` (copy of the gun17 `L1vsOffline` plugin) writes ALL tracks of every collection (genuine, loosely genuine, combinatoric, fakes, duplicates), their stubs with per-stub TP and genuine flag, and the TPs (all primary-interaction TPs with pT > 1 GeV, plus every TP that some track is matched to), with nStub, nLayer and nCluster per TP.

## 3. Resolution grids (3a, 3b)

Matching: for each signal TP the best-chi2 loosely genuine track of each collection (the maker's `matchtrk`; gun17 used genuine tracks only, so tracks with wrong stubs are now included). Signal = primary-interaction (event 0, bx 0) muon; for ttbar all charged primary particles with lxy < 1 cm and pT > 1.9 GeV. Rows "official KF" (default prompt for beam, extended for free), "official KF + LUT" (same table recipe, cross-fitted), "firmware KF" (TFP track, 4 parameters, no d0), "final" (ours, no table), "final + LUT" (cross-fitted by event parity within the sample), "final + LUT (gun17 frozen)". W/T/L counts (all / odd / even events), final + LUT vs:

| sample, mode | default KF | default KF + LUT | firmware KF | firmware KF + LUT |
|---|---|---|---|---|
| PU200 muons beam, all | 105/7/0 | 102/10/0 | 111/1/0 | 111/1/0 |
| PU200 muons beam, odd | 101/11/0 | 99/13/0 | 110/2/0 | 110/2/0 |
| PU200 muons beam, even | 102/10/0 | 102/10/0 | 108/4/0 | 108/4/0 |
| PU200 muons free, all | 133/7/0 | 126/13/1 | - | - |
| PU200 muons free, odd | 123/17/0 | 116/24/0 | - | - |
| ttbar PU200 beam, all (84 populated of 112) | 47/65/0 | 53/59/0 | 67/45/0 | 68/44/0 |
| ttbar PU200 beam, odd | 34/78/0 | 41/71/0 | 60/52/0 | 62/50/0 |
| ttbar PU200 free, all (105 populated of 140) | 75/65/0 | 74/65/1 | - | - |
| 2-10 GeV no PU beam, all (32 populated of 112) | 30/82/0 | 30/82/0 | 32/80/0 | 32/80/0 |
| 2-10 GeV no PU free, all (40 populated of 140) | 39/101/0 | 35/104/1 | - | - |

Empty cells (fewer than 20 tracks) count as T, so the ttbar and 2-10 GeV totals contain many forced ties: ttbar beam vs default KF is 47 W of 84 populated cells (rest T, no L); 2-10 GeV is 30 W of 32. Muon PU200 is fully populated (112 / 140 cells). The even/odd columns are within a few cells of each other; nothing was tuned in this study (pre-kink, radiation lengths and module table are the gun17 values), so odd is a plain second half.

Selected 1 sigma, all |eta| (default KF / default KF + LUT / firmware KF / final + LUT cross-fitted / final + LUT gun17 frozen), PU200 muons, beam:

| quantity | 2-5 GeV | 10-30 GeV | 30-65 GeV | 100-135 GeV | >= 135 GeV |
|---|---|---|---|---|---|
| pT [%] | 1.316 / 1.129 / 1.401 / 0.986 / 1.003 | 1.519 / 1.250 / 2.024 / 1.082 / 1.074 | 1.943 / 1.692 / 3.343 / 1.182 / 1.187 | 3.609 / 3.593 / 8.103 / 2.063 / 2.097 | 5.095 / 4.845 / 10.90 / 2.647 / 2.650 |
| z0 [mm] | 1.935 / 1.989 / 2.820 / 1.805 / 1.885 | 1.829 / 1.821 / 2.598 / 1.318 / 1.321 | 1.738 / 1.744 / 2.517 / 1.195 / 1.206 | 1.805 / 1.842 / 2.508 / 1.172 / 1.159 | 1.790 / 1.778 / 2.659 / 1.181 / 1.181 |
| phi [mrad] | 1.183 / 1.139 / 1.156 / 1.037 / 1.010 | 0.280 / 0.262 / 0.337 / 0.229 / 0.226 | 0.164 / 0.162 / 0.257 / 0.115 / 0.116 | 0.132 / 0.134 / 0.241 / 0.080 / 0.080 | 0.129 / 0.127 / 0.245 / 0.071 / 0.071 |
| eta [1e-4] | 32.8 / 32.9 / 38.4 / 31.4 / 31.2 | 22.8 / 22.7 / 29.7 / 17.4 / 17.4 | 22.9 / 22.8 / 29.9 / 16.3 / 16.7 | 22.2 / 22.6 / 29.2 / 15.1 / 15.1 | 22.2 / 22.1 / 29.8 / 15.4 / 15.6 |

Free mode d0 [um], all |eta| (default KF / default KF + LUT / final + LUT / final + LUT frozen): 2-5 GeV 470 / 435 / 425 / 425; 10-30 GeV 178 / 168 / 121 / 120; 30-65 GeV 142 / 140 / 82 / 80; >= 135 GeV 136 / 126 / 69 / 70.

ttbar PU200 (genuine primary tracks, beam, all |eta|), default KF / firmware KF / final + LUT: pT 2-5 GeV 1.352 / 1.481 / 1.015 %, 5-10 GeV 1.296 / 1.525 / 0.991 %, 10-30 GeV 1.498 / 2.058 / 1.100 %; z0 30-65 GeV 1.498 / 2.094 / 1.308 mm; phi 30-65 GeV 0.220 / 0.333 / 0.190 mrad; d0 (free) 30-65 GeV 153 / - / 105 um.

2-10 GeV, no pileup (default KF / default KF + LUT / firmware KF / final + LUT): pT 2-5 GeV 1.432 / 1.149 / 1.512 / 1.033 %, 5-10 GeV 1.410 / 1.150 / 1.526 / 1.010 %; z0 2-5 GeV 1.967 / 1.976 / 2.555 / 1.820 mm, 5-10 GeV 1.796 / 1.782 / 2.350 / 1.465 mm; phi 2-5 GeV 1.166 / 1.118 / 1.146 / 1.021 mrad; d0 2-5 GeV 458 / 422 / - / 401 um, 5-10 GeV 265 / 239 / - / 212 um. All eta/region tables: `lowpt_all_tables.md`, `lowpt_all_grids.md`.

Median biases per cell (official KF, final, final + LUT, frozen) are in `results.json` (`*_median`) and `*_tables.md` for the same cells as the gun17 tables.

### Disk radiation length x 2 (retest)

Final vs final with disk radl x 2, paired, 3 sub-regions, beam: PU200 muons 3 W / 81 T / 0 L, ttbar 5 / 79 / 0, 2-10 GeV 6 / 78 / 0; free: 1 / 104 / 0, 4 / 101 / 0, 9 / 96 / 0. Never worse; the gains are a few cells at low pT and in the free fit (cells in `*_all_grids.md`, section `disk x2 vs final`).

## 4. Generalization gap (frozen gun17 vs cross-fitted within the sample)

"Frozen" = bias table made from all 39,486 (beam) / 39,616 (free) gun17 muons (`gun17_frozen.py`, from the kf-holistic final rows), applied unchanged. The module table, radiation lengths, pre-kink and disk factor are fixed constants of the final pipeline in both versions. One exception: 291 modules (65, 50, 120, 96 tracks of puA, puB, tt, lowpt would otherwise have no module) never hit in gun17 had their constants built from the 10-event ttbar PU200 rechit dump (`ext_modtab.py`, same construction, no muon truth). The "official KF + LUT (gun17 frozen)" row is built the same way. Ratio sigma(frozen)/sigma(cross-fitted), over populated cells and all parameters (>= 20 tracks):

| sample | mode | cells | median | 5-95 % | min - max | within 2 % |
|---|---|---|---|---|---|---|
| PU200 muons | beam | 112 | 1.001 | 0.966 - 1.033 | 0.936 - 1.056 | 71 % |
| PU200 muons | free | 140 | 1.003 | 0.965 - 1.037 | 0.952 - 1.078 | 66 % |
| ttbar PU200 | beam | 84 | 0.991 | 0.935 - 1.050 | 0.836 - 1.128 | 56 % |
| ttbar PU200 | free | 105 | 0.998 | 0.937 - 1.072 | 0.829 - 1.142 | 49 % |
| 2-10 GeV, no PU | beam | 32 | 1.000 | 0.986 - 1.017 | 0.979 - 1.022 | 94 % |
| 2-10 GeV, no PU | free | 40 | 1.003 | 0.990 - 1.032 | 0.981 - 1.074 | 83 % |

There is no systematic gap; the spread is the statistical noise of the cells (largest in the sparsely populated ttbar bins). The frozen version also beats the KFs: PU200 muons beam 104/8/0 vs default KF, 110/2/0 vs firmware KF; free 135/5/0; ttbar beam 49/63/0 and 68/44/0; free 75/65/0; 2-10 GeV beam 31/81/0, 32/80/0, free 39/101/0. Where the frozen table differs most from the cross-fitted one is pT at 2-5 GeV (1.003 vs 0.986 % PU200 muons; 1.043 vs 1.033 % without pileup), still far below the default KF (1.316 %, 1.432 %) and below the default KF + its own table (1.129 %, 1.149 %).

## 5. Wrong stubs and hit removal (3c)

Wrong stub = a stub of the track whose stub-level TP (TTStubAssociator) differs from the TP the track is matched to, or that has no TP. Tracks matched (loosely genuine) to signal particles:

| sample | collection | tracks | with >= 1 wrong stub | mean wrong stubs |
|---|---|---|---|---|
| PU200 muons | default prompt | 39,287 | 13.1 % | 0.15 |
| PU200 muons | default extended | 39,467 | 14.3 % | - |
| PU200 muons | firmware | 39,515 | 11.0 % | - |
| ttbar PU200 | default prompt | 22,245 | 14.5 % | 0.16 |
| ttbar PU200 | default extended | 22,965 | 16.7 % | 0.18 |
| ttbar PU200 | firmware | 22,907 | 13.1 % | 0.14 |
| 2-10 GeV, no PU | default prompt | 39,335 | 4.0 % | 0.04 |

By pT (PU200 muons, default prompt) the fraction is flat: 13.2 % at 2-5 GeV, 13.1 % at 10-30 GeV, 13.4 % at >= 135 GeV. Of all default prompt tracks of the PU200 muon samples (all events), 0.8 % have no matched TP at all and 14.7 % of the matched tracks carry a wrong stub (92,029 of 627,298); for the extended collection 23 % of all tracks have no matched TP.

Hit removal, final vs final + removal, beam, 3 regions x 7 pT bins x 4 parameters (84 cells), PU200 muons: R1 (leave-one-out, scattering-aware chi2) 14 W / 63 T / 7 L over all signal muons, 12 / 70 / 2 on the 5154 tracks with at least one wrong stub; R2 (largest chi2 share) 9 / 70 / 5 and 4 / 79 / 1. ttbar: R1 14 / 67 / 3 all, 19 / 65 / 0 on the tracks with a wrong stub; R2 2 / 79 / 3 and 3 / 81 / 0. 2-10 GeV without pileup: R1 0 / 76 / 8, R2 0 / 79 / 5 (removal hurts when there are almost no wrong stubs). Free mode PU200 muons: R1 18 / 80 / 7 (25 / 78 / 2 on wrong-stub tracks).

Resolution without and with removal, PU200 muons, beam, tracks with >= 1 wrong stub (final / R1 / R2): z0 at 2-5 GeV 2.73 / 2.57 / 2.56 mm; phi at 2-5 GeV 0.961 / 0.898 / 0.940 mrad; pT at >= 135 GeV 3.94 / 3.76 / 3.76 %; all signal muons z0 at 2-5 GeV 1.857 / 1.845 / 1.842 mm, pT at >= 135 GeV 2.874 / 2.836 / 2.836 %. So removal gives up to 6 % at low pT on the affected tracks (z0 2-5 GeV, phi 2-5 GeV) but is worse in some bins (z0 at 30-65 GeV 1.280 to 1.347 mm), and under 1.5 % overall. Removal precision is low: R1 removes a stub on 1814 PU200 tracks, 900 of them among the 5154 tracks with a wrong stub (17 % of those), and also fires on 914 tracks without any wrong stub (it was not checked whether, on the tracks with a wrong stub, the removed stub was the wrong one). Verdict: with pileup it does help where wrong stubs exist, but the gain is small, partly offset by removing good stubs; it is not added to the final pipeline.

## 6. Efficiency and fakes (3d)

Definitions follow `L1TrackNtupleMaker.cc` and `L1TrackNtupleMaker_cfi.py` (CMSSW_17_0_0, TrackFindingTracklet/test):
- Denominator TPs: primary interaction (eventId.event 0, bx 0), charged, pT > 1.9 GeV (`TP_minPt`), |eta| < 2.5 (`TP_maxEta`), |z0| < 30 cm (`TP_maxZ0`, helix-propagated), at least 1 TTCluster, at least 4 stubs in at least 4 layers/disks (`TP_minNStub = TP_minNStubLayer = 4`), species |pdgId| 13 (`MyProcess` 13, muon gun) or |pdgId| 211 with lxy < 1 cm (`MyProcess` 6, ttbar; all charged with lxy < 1 cm also in `results.json`, key `charged`).
- Tracks: at least 4 stubs (`L1Tk_minNStub`), pT > 2 GeV and |eta| < 2.4 (plotting-macro cuts), both for numerator and fakes.
- Matched track = TTTrackAssociator loosely genuine (the maker's `findTTTrackPtrs`). Efficiency = denominator TPs with at least one selected matched track / denominator TPs. Fake (`trk_fake` 0) = selected track with no matched TP; tracks matched to a pileup TP (`trk_fake` 2) are not fakes (92.4 % of all PU200 muon-gun tracks, 81 % in the ttbar firmware set). Fake fraction = fakes / selected tracks.
- Quality variables (cut keeps value <= t): default KF chi2/dof (TTTrack chi2Red, prompt collection); default chain TQ MVA (1 - trkMVA1); firmware chi2/dof (TFP track chi2Red); firmware TQ MVA (1 - trkMVA1); our chi2/ndf = scattering-aware free fit with the bend pseudo-hits (`common.gfit` chi2: white residuals + kink priors), ndf = 3 n_lower + 2 n_bend - 5, computed on the stubs of the default prompt track (so the same tracks, same efficiency) and, separately, on the stubs of the firmware track.
- Event bootstrap: Poisson(1) weights per event (B = 100), 95 % interval in `results.json`.

ttbar PU200, 1000 events, 17,065 denominator pions (24,038 charged), pions, prompt collections. "Fake at X %": fake fraction at the cut that keeps X % of the uncut efficiency (95 % interval).

| tracks | uncut efficiency | uncut fake fraction | fakes / event | tracks / event | fake at 99 % | fake at 95 % |
|---|---|---|---|---|---|---|
| default KF, cut on default chi2/dof | 0.899 | 0.0124 | 2.0 | 162 | 0.0069 (0.0062-0.0075) | 0.0020 (0.0017-0.0023) |
| default KF, cut on default chain MVA | 0.899 | 0.0124 | 2.0 | 162 | 0.0041 (0.0035-0.0045) | 0.0020 (0.0017-0.0022) |
| default KF stubs, cut on our chi2/ndf | 0.898 | 0.0124 | 2.0 | 162 | 0.0069 (0.0062-0.0079) | 0.0008 (0.0007-0.0010) |
| firmware, cut on firmware chi2/dof | 0.913 | 0.0275 | 4.9 | 179 | 0.0255 (0.0245-0.0264) | 0.0237 (0.0228-0.0246) |
| firmware, cut on TQ MVA | 0.913 | 0.0275 | 4.9 | 179 | 0.0275 (no trade-off) | 0.0275 (no trade-off) |
| firmware stubs, cut on our chi2/ndf | 0.913 | 0.0275 | 4.9 | 179 | 0.0054 (0.0044-0.0074) | 0.0007 (0.0006-0.0009) |

PU200 muon gun (400 events per sample so that the non-signal tracks could be fitted; 3995 / 3991 denominator muons for puA / puB; 29 tracks per event, 0.23 fakes per event uncut), puA: default chi2/dof fake at 99 % 0.0020 (0.0016-0.0027), at 95 % 0.0011; our chi2/ndf 0.0009 (0.0008-0.0014) and 0.0004; default MVA 0.0023 and 0.0014. Firmware: uncut fake fraction 0.0184, chi2 0.0176 / 0.0163, our chi2 on its stubs 0.0006 / 0.0003. puB: default 0.0017 / 0.0012, ours 0.0004 / 0.0001, firmware 0.0171 / 0.0160, ours on firmware stubs 0.0005 / 0.0001. Uncut efficiency 0.982 (puA) and 0.988 (puB) default, 0.990 and 0.992 firmware.

Reading: (i) the firmware chain is more efficient than the default one (0.913 vs 0.899 ttbar, 0.990 vs 0.982 muons) and has 2.2 to 2.5 times more fakes; its chi2 hardly separates them, and its emulated TQ output takes only a few discrete values between 0 and 0.125 and gives no selectable trade-off. (ii) Our chi2 on the same stubs removes fakes more efficiently at a 5 % efficiency loss (0.0008 vs 0.0020 on ttbar pions, 0.0004 vs 0.0011 on puA muons), but at the 99 % point on ttbar it equals the default chi2 (0.0069), so the advantage appears only when more than 1 % of the efficiency is traded. (iii) Fake rates are small in absolute terms (about 2 fakes per event of 162 tracks with the default chain).

## 7. What was checked and what was not

Checked (evidence: files named above): the full chain ran on the stated numbers of events; fit failures: 0 in the 2-10 GeV sample (`logs/fit_lowpt.log`); for the PU samples the 'fit failed' number printed in `logs/fit_*.log` counts also the tracks that were deliberately not fitted (non-signal tracks beyond the first 400 events and extended-collection non-signal tracks), so failures there were not separated; tracks without a module-table entry (65, 50, 120, 96, and 9 of 2426 in the test) were not fitted (below 0.1 % of fitted tracks); the dump contains all tracks and stub-level truth; W/T/L grids with bootstrap for odd, even, all events; frozen gun17 version for all three samples; wrong-stub and removal statistics; efficiency/fake curves for both gun samples and ttbar.

Not done or limited:
- Pileup is not independent between events (20,000 library events reused about 350 times); bootstrap ignores this correlation. No second library, no different seeds of the same library, so the size of this effect is unknown.
- TPs below 1 GeV not stored (affects stub-level truth and fakes slightly, direction: more wrong stubs and more fakes); calorimeter etc. not digitized (irrelevant to tracker tracks, not tested for any effect).
- Extended-chain fake rates are not analysed beyond the wrong-stub fractions; no efficiency curve for free-mode d0 selection; no efficiency vs pT/eta/region, only totals.
- Muon-gun fake curves use 400 events per sample; ttbar uses all 1000.
- The firmware chain has no d0, so no firmware free-mode comparison; the firmware KF + LUT row uses the cross-fitted table only (no gun17-frozen firmware row).
- The gun17 W/T/L of `../kf-holistic/report.md` was not re-run; the frozen table is built from the stored `hol_{A,B}_final.npz` rows.
- Odd-only scoring is a clean second half only in the sense that nothing was tuned here; the pre-kink strength was fixed on gun17 even events earlier.
- Sample d0 truth for ttbar uses the helix propagation of the dump (as maker); secondary vertices (lxy > 1 cm) are excluded from the denominator and from the resolution sample.
- No plots were made; tables only.

## 8. Commands (cluster `/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup/`, `cmssw-el9` = `/cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs --`)

```
cmssw-el9 bash build.sh                                          # own scram area + plugin L1VPU
cmssw-el9 bash run.sh bash gen_mb.sh K 2500 6                    # K = 0..7, MinBias library (cwd gen/); mkmb.sh makes the cfg
bash launch_pu.sh 16                                             # puA, puB (and tt) shards via run_sample.sh (mkpu.sh -> step1, step2 with PU, dump_cfg.py default and fw)
bash launch_tt_7188.sh                                           # on lnx7188: tt_s0..9
cmssw-el9 bash run.sh bash run_sample.sh lowpt_sK mugun 2 10 1000 400+K 4 none     # K = 0..3
cmssw-el9 bash run.sh bash rech.sh                               # 10 ttbar events, offline rechits
bash runpy.sh ext_modtab.py samples/ttrech_rechdump.root modtab_pu.pkl
bash runpy.sh gun17_frozen.py                                    # gun17_lut.pkl
bash prep_all.sh ; bash fit_all.sh                               # prep_pu.py, fit_pu.py (data/*.npz)
bash runpy.sh analyze_pu.py res pu_mu_all puA,puB mu             # also sel=odd / sel=even; tt: "tt charged"; lowpt: "lowpt mu"
bash runpy.sh analyze_pu.py wrong pu_mu_wrong puA,puB mu
bash runpy.sh analyze_pu.py effake pu_mu_effake puA mu ; ... tt_effake tt both
python3 summarize.py                                             # results.json (local)
```
Job hosts and markers: `STATUS.md`.
