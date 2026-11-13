# Cluster-width ground truth, CMSSW_17_0_0 muon gun (D121, no pileup)

Data: gun17 A (2-30 GeV) and B (30-200 GeV), 2000 events x 10 muons each (4000 events, 40k muons), |eta| < 2.4. Note the pT groups of the 12_2 study
(30-65 ... >=135 GeV) are all inside sample B, flat in pT here (not flat in p).

## What was done
1. step2 files keep the PSimHits, but the OT ones are in `TrackerHitsPixel{Barrel,Endcap}{Low,High}Tof` (not TOB/TID). `plugin/L1vsOffline.cc`
   (made by `make_plugin.py` from the dump plugin) adds a table `musim` (every signal-muon PSimHit on an OT sensor: local entry/exit, direction, p)
   and `ncols, nrows, lx0 (centre without Lorentz shift), thick` to the rechit table. Run with `run_el9.sh`, `l1v17_width_cfg.py` (8 threads, ~40 s per sample).
2. Truth association is geometric: for every muon crossing of a sensor, the rechit on that sensor nearest in local x to the simhit mid-point (entry+exit)/2.
   Two cheaper links were tested and rejected: PixelDigiSimLink::CFposition does not index the PSimHit correctly (Phase2TrackerDigitizerAlgorithm::accumulateSimHits
   counts only det-matched copies; 21 % of links failed the trackId/detId check), and trackId links include delta-ray hits that carry the muon trackId (clusters 6 cm from the muon).
3. `build_table.py` -> cross_w.pkl, `analyze_width.py` -> `results_width.json`, `plots_width.py` -> fig1-4.

Checks: 581,186 crossings; 0.24 % have no cluster on the sensor; 94.9 % have exactly one cluster there (no ambiguity), 4.8 % two or more; the nearest cluster is
> 300 um away in 0.04 % and > 1 mm in 0.006 % of crossings. Results restricted to the one-cluster crossings agree with all crossings (e.g. 2S w1 21.9 vs 21.9 um, w2 17.1 vs 17.2 um).
Lorentz-corrected hit median residual is 0.0 to 0.7 um; without the correction it is -15 to -33 um (so the stub path, which has no Lorentz correction, is biased by that amount).
Not done: truth for clusters made by delta rays only (no muon simhit); a track-level fit with width-dependent errors; pileup.

## Width fractions (share of muon clusters, %)  [fig1]
| type | region | N | 1 | 2 | 3 | 4 | >=5 |
|---|---|---|---|---|---|---|---|
| 2S | all | 214,647 | 60.5 | 37.9 | 1.0 | 0.3 | 0.3 |
| 2S | barrel flat | 116,425 | 41.3 | 56.7 | 1.2 | 0.3 | 0.4 |
| 2S | endcap | 98,222 | 83.3 | 15.6 | 0.7 | 0.2 | 0.2 |
| PS-p macro-pixel (lower) | all | 181,714 | 75.7 | 23.5 | 0.6 | 0.2 | 0.1 |
| PS-p | flat / tilted / endcap | | 54.9 / 75.6 / 87.3 | 43.8 / 23.5 / 12.0 | | | |
| PS-s strip (upper) | all | 183,403 | 69.4 | 29.3 | 0.9 | 0.2 | 0.2 |
| PS-s | flat / tilted / endcap | | 44.0 / 69.9 / 83.0 | 54.2 / 29.0 / 15.7 | | | |
Fractions are the same for lower/upper sensor of 2S and independent of pT group (2S w1 58-60 % in every group); the pattern follows the Lorentz drift (B along z: drift along local x in the flat barrel, none in the endcap).
Full breakdown (|eta|, pT, sensor) in results_width.json `width_fractions` ([N, f1, f2, f3, f4, f>=5]).
Lower sensor of a PS module = macro-pixel (ncols 32), upper = strip (ncols 2).

## Resolution along local x, reco hit minus simhit mid-point [um]  [fig2]
1 sigma = (P84.13 - P15.87)/2; pull width = 1 sigma / (pitch/sqrt12) with the ph2 error pitch/sqrt12 (26 um 2S, 29 um PS).
| type | width | N | median | 1 sigma | pull width | rms (|res-median|<5 pitch) | share |res|>3 pitch |
|---|---|---|---|---|---|---|---|
| 2S | 1 | 129,898 | 0.0 | 21.9 | 0.84 | 19.8 | 0 |
| 2S | 2 | 81,312 | 0.1 | 17.2 | 0.66 | 17.2 | 0 |
| 2S | 3 | 2,160 | -7.1 | 62 | 2.4 | 57 | 0 |
| 2S | 4 | 611 | -28 | 118 | 4.6 | 105 | 0 |
| 2S | >=5 | 666 | 34 | 226 | 8.7 | 208 | 23 % |
| PS-p | 1 / 2 / 3 / 4 | 137.5k / 42.6k / 1.1k / 280 | 0.6 / 0.6 / -1.9 / -71 | 27.3 / 11.6 / 82 / 130 | 0.95 / 0.40 / 2.8 / 4.5 | | |
| PS-s | 1 / 2 / 3 / 4 | 127.3k / 53.8k / 1.7k / 344 | 0.7 / 0.7 / -4.2 / 25 | 25.7 / 13.5 / 64 / 126 | 0.89 / 0.47 / 2.2 / 4.4 | | |
Width 2 is 1.5-2.5x better than the stated error, widths >= 3 are 2-9x worse (delta rays, merged clusters; 1.3-1.5 % of clusters). Outliers beyond 3 pitch: 0.027 % (2S), 0.012 % (PS-p), 0.009 % (PS-s) of crossings, 93-98 % of them width >= 5 (PS-p: 31 % width 1, mis-association).
By region (flat / tilted / endcap), width 1 and 2 for 2S: w1 14.9 / - / 26.4, w2 18.9 / - / 5.3 um; PS-p w2 17.4 / 9.4 / 4.4 um (results_width.json `resolution_by_geometry_sensor`).
Versus incidence angle (tan theta_x up to 0.35 in this sample) the 1 sigma changes by < 30 % [fig4], so width is mostly a Lorentz-drift / crossing-position effect, not an angle effect.

## Parity on the half-strip grid  [fig3]
- Stub row (DTC `row_`, half-strip units) parity equals width parity: 100.000 % (2S, 107,682 stubs), 99.80 % (PS, 179,889; the misses are the 3,136 PS clusters whose digis span 2 columns, nhits != width). Lower cluster 99.88 % overall, outer cluster 100 %. Exact by construction: centre = first + width/2.
- Front-end raw bend (half-strips) parity equals parity(w_in + w_out): 99.89 %. After the back-end encoding (`bendBE`) only 62.2 % (2S 69.6 %, PS 57.8 %): the degraded bend loses it (14.9 % of stubs have bendBE != bendFE).
- So the FPGA has parity of the lower-sensor width (not the upper one, unless raw bend were kept). 1 vs 2 strips (97-99 % of clusters) is fully identified by parity; parity cannot separate 1 from 3 or 2 from 4.
- Information along x (weights 1/sigma^2, widths 1-4, sigma from rms within 5 pitch; s68 version in json is larger): effective per-hit error, width unknown / parity known / full width known:
  2S 20.4 / 20.3 / 18.8 um, PS-p 23.5 / 22.9 / 21.3 um, PS-s 22.2 / 21.8 / 20.2 um. Full width gains 8-10 % in per-hit sigma over no width, parity captures only 0.5-3 % of that; the rest is in the 1-3 % of clusters with width >= 3 (weights 1/(2.4)^2 to 1/(4.6)^2 of nominal). With the s68 sigma the gain is larger (PS-p: 25.7 / 22.7 / 19.0 um) because tails are ignored.
  Practical reading: parity is a good proxy for the 1/2-strip bulk, but the value is in flagging width >= 3 (needs the full width, or a robust fit) and in using different errors for w1 vs w2 (parity does that).
- Stub inner cluster 1 sigma: 2S w1 21.9, w2 17.2, w3 63, w4 118 um (same as offline). L1 TTClusters equal the offline cluster width in 99.92 % of stubs.

## What the chain sends (CMSSW_17_0_0, /cvmfs/cms.cern.ch/el9_amd64_gcc13/cms/cmssw/CMSSW_17_0_0/src, lines of that release)
- Clustering: `L1Trigger/TrackTrigger/src/TTClusterAlgorithm_official.cc` 151-155 (PS) and 164-167 (2S) drop clusters with (last row - first row) >= WidthCut; `python/TTClusterAlgorithmRegister_cfi.py:7` WidthCut = 4, so widths > 4 never reach stubs. Digi threshold: `python/TTCluster_cfi.py` ADCThreshold 30.
- Cluster width / centre: `DataFormats/L1TrackTrigger/src/TTCluster.cc` findWidth 15-30, findAverageLocalCoordinates 54-80, ...Centered 83-107 (mean of strip centres, i.e. first + width/2).
- Stub bend: `L1Trigger/TrackTrigger/src/TTStubAlgorithm_official.cc` PatternHitCorrelation (from line 15): bend = 2*(mean_row_outer - mean_row_inner), half-strip units, floor of |.| (so its parity = w_out + w_in parity); offset projection and window cut follow. `plugins/TTStubBuilder.cc` 76-78, 204-206 store rawBend, offset, bendBE; `DataFormats/L1TrackTrigger/interface/TTStub.h` 170-215 (bendFE = 0.5*(disp - offset), bendBE).
  BE degradation: `src/Setup.cc` 303-310 encodeBend (stubAlgorithm_->degradeBend), `TrackerDTC/src/Stub.cc` 127-130 maps bendBE to an encoded index.
- DTC stub: `L1Trigger/TrackerDTC/src/Stub.cc` 23-30: row_ = floor((mean_row_centred - nRows/2)/0.5) half-strip units (BaseRow 0.5, `TrackTrigger/python/Setup_cfi.py:107`), col_ in pitch units (BaseCol 1), bend_ in quarter-pitch (BaseBend 0.25, line 105); hybrid frame 144-163 = gap + r + z + phi + alpha(disk 2S only, = row_) + bend + layer + valid; bend widths 3/4/3/4 bits (Setup_cfi.py:40), phi 14/17/14/14 bits (line 38). No width field anywhere in the frame.
- Track fit consumers: `TrackFindingTracklet/plugins/L1FPGATrackProducer.cc` 505-600 uses only the stub frame, bendFE, cluster refs for truth; `TrackFindingTMTT/src/Stub.cc` 87-111 uses centred position; `ChiSquaredFit4.cc:48,141` nStrips is the module strip count, not cluster width. `TTStubBuilder.cc` 245-330 FE limits (CBC/MPA/CIC) count stubs, not widths.
Conclusion: the cluster width is never transmitted. Its parity is implicit in the row LSB (half-strip) of the lower cluster, which the hybrid frame carries through phi (row_ -> rowSub_ -> phi_; not exposed as a field), and the exact FE bend would carry the parity of w_in + w_out but the encoded BE bend does not. A width-dependent error could reach the fit only by (a) adding a width/flag field to the DTC frame or (b) deriving parity from the phi LSB; width >= 3 cannot be recovered.
Caveat: I did not verify bit-exactly that the phi LSB reproduces row_ parity after the digi() truncation at hybridBasePhi (not read).

## Files
results_width.json (all numbers), fig1_width_fractions.png, fig2_sigma_per_width.png, fig3_parity_information.png, fig4_sigma_vs_angle.png, plots_width.py, analyze_width.py, build_table.py,
make_plugin.py, plugin/, l1v17_width_cfg.py, run_el9.sh. Large outputs (A/B_dump.root, *.pkl, CMSSW_17_0_0) stay on the cluster.
