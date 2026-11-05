# Reco-hit pipeline: plan

One pipeline for reconstructed hits and stubs, from the CMSSW trackingNtuple to the deck plots, for the muon gun and ttbar PU200.
Replaces the env-var wrappers of `reco-hits/`, `reco-study/` (those stay as the record of how the numbers were first found).
Stub building lives in `hls4ml/reco/stubs/`; this folder holds the stages, one config, and the run script.

## Stages (each writes one file per sample; each has a check)

| # | Stage | Where | Output | Check |
|---|---|---|---|---|
| 1 | **extract**: tracking particles (selection per sample), their truth, every ph2 cluster they made (both sensors, error matrix, radL, detId, subdet) | lnx4555 (ntuple) | `tracks_<sample>.npz` | muon gun: same 93,359 tracks and hits as `reco-hits/reco_hits.npz` + `stubs/upper_hits.npz` |
| 2 | **stubs** (`hls4ml/reco/stubs/`): pair each lower cluster with the upper sensor (detId + 1) of the same module, bend = r-phi offset, window per (subdet, layer) from pT >= 2 GeV truth pairs; L1-style quantised bend | lnx4555 | `stubs_<sample>.npz` | stub efficiency vs pT (muon gun), bend vs 1/pT |
| 3 | **associate**: muon gun = the track's own stubs (truth); PU200 = road around the true trajectory: per layer the nearest stub within a window, whoever made it | lnx4555 | `track_stubs_<sample>.npz` | purity (fraction of picked stubs that are the track's own) vs pT, eta |
| 4 | **fit**: FastFit (as now) and the FPGA-shaped robust fit (2 Gauss-Newton steps on the full error matrix + 1 chi2 removal + 1 step), on lower clusters / both clusters / stubs (position + quantised bend) | lnx4555 | `fits_<sample>.npz` | muon gun reproduces reco-study (d0 112 um both sensors) |
| 5 | **datasets**: rng-42 split (muon gun: the existing split), leak-free +-2 mm displacement, NN inputs | lnx4555 | `data/<sample>/` | same rows as fpga-config for the muon gun |
| 6 | **learn** (optional): lookup table, nets (fpga-config/train.py with an explicit config), BDTs | lnx4555 GPU | runs | reproduces reco-study round 2 |
| 7 | **evaluate + deck plots**: 1σ resolution overall / barrel / per pT group / per abs(eta) bin, predicted vs true per pT group, error distributions, garbage gate | lnx4555 -> Mac | `plots/`, `numbers.json` | numbers match reco-study/summary.pdf |

## Decisions so far
- Inputs to compare: lower clusters, both clusters, stubs (the L1 input).
- PU200 association: road around the true trajectory (user, 2026-11-03). Tracklet-style emulation later if needed.
- Barrel / endcap from `ph2_subdet` (5 / 4), not abs(z) < 120 cm (tilted modules).
- Module pairing: upper sensor detId = lower detId + 1 (98.5% of lower sensors with a hit have it).

## Samples
- muon gun: `/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_10mu_pt_0p5_50.root` (9,973 events, 93,359 muons with pT >= 1.9 GeV)
- ttbar PU200: `/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_ttbar_PU200.root` (175 events, 4.9 GB, ~36k tracking particles and
  ~240k ph2 clusters per event). Selection: charged, pT >= 2 GeV, abs(eta) < 2.4, in-time (bunch crossing 0).
