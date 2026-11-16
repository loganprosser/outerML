# Second hits in a layer: how often, and what they buy

Scripts: `extras.py` (find and classify the discarded simhits, save their reco hits), `analyze.py` (counts + W fits). Raw output: `analyze.log`, `results.json`.

## Method
- `extras.py` repeats extract.py's selection and loop (muons, pT >= 1.9 GeV, q != 0, first hitType 4, isLower == 1, bands 30/45/60/80/100/120 cm) without the early break. Every later simhit in an already-filled band is an "extra". It is compared with the kept hit of that band: (a) same subdet+layer/disk+side, different detId (module overlap); (b) different layer/disk; (c) same detId. Barrel/endcap = the extra's own subdet (5 / 4). Asserted: 93,359 tracks in the same order as reco_hits.npz, and kept-simhit count per track identical to extract.py.
- The extra's reco hit = first simhit_hitIdx entry of type 4 (own ph2 position and covariance). Extras with no reco hit are not added to the fit.
- Fits: `fits.fit_wg(mat=0)` on the 12,126 test tracks, prompt, no mirror. Hits in slot order, each kept hit followed by the extras of its band. Score = (P84.13 - P15.87)/2 of fit - truth. pT = 100 (|c_true/c_fit| - 1) [% of true pT]. 0 failed fits in any variant, same tracks in every column.

## Counts (extra simhits; tracks with >= 1 extra of that kind, fraction of tracks)
| sample | tracks | kept simhits | extras | (a) overlap | (b) other layer/disk | (c) same module |
|---|---|---|---|---|---|---|
| all selected muons | 93,359 | 323,901 | 126,234 (0.39 per kept hit) | 53,397 sim hits; 36,662 tracks (39.3%) | 72,825; 34,288 (36.7%) | 12; 7 (0.01%) |
| test tracks | 12,126 | 63,096 | 23,786 | 9,994; 6,828 (56.3%) | 13,792; 6,222 (51.3%) | 0 |

Barrel / endcap split (by the extra's own subdet), tracks with >= 1:
| sample | (a) barrel | (a) endcap | (b) barrel | (b) endcap | any extra (all / barrel / endcap) |
|---|---|---|---|---|---|
| all muons | 33,103 sim hits; 25,174 tracks (27.0%) | 20,294; 16,390 (17.6%) | 3,225; 2,358 (2.5%) | 69,600; 31,931 (34.2%) | 54.7% / 28.5% / 37.8% |
| test | 6,580; 5,022 (41.4%) | 3,414; 2,755 (22.7%) | 653; 467 (3.9%) | 13,139; 5,756 (47.5%) | 77.1% / 43.9% / 50.9% |

Extras that have a reco hit: all muons (a) 53,397 / (b) 72,825 / (c) 12 (every extra has one); test (a) 9,994 / (b) 13,792. The test set is higher than the full sample because it requires >= 3 reco hits (longer tracks have more chances). Tracks are counted in barrel and endcap columns separately, so those columns can overlap.

## Fits (1σ resolution, test tracks, W, mat = 0)
Baseline z0 all = 1.647 mm: reproduces numbers.json (1646.77 um); d0 146.69 um (146.66), barrel d0 63.28 / z0 0.962 mm also match.

| subset (N tracks) | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all (12,126) | baseline | 146.69 | 1.647 | 0.669 | 3.730 | 21.83 |
| | + overlaps (a) | 139.02 | 1.483 | 0.643 | 3.538 | 20.01 |
| | + (a)+(b) | 131.16 | 1.342 | 0.608 | 3.318 | 17.97 |
| barrel |eta|<0.9 (4,532) | baseline | 63.28 | 0.962 | 0.235 | 2.085 | 21.99 |
| | + overlaps (a) | 61.80 | 0.928 | 0.233 | 2.086 | 21.18 |
| | + (a)+(b) | 61.34 | 0.908 | 0.233 | 2.086 | 20.93 |
| tracks with >= 1 (a) hit (6,828) | baseline | 150.43 | 1.667 | 0.693 | 3.777 | 21.19 |
| | + overlaps (a) | 138.66 | 1.367 | 0.653 | 3.431 | 17.98 |
| | + (a)+(b) | 131.38 | 1.272 | 0.620 | 3.228 | 16.45 |
| same, barrel |eta|<0.9 (2,065) | baseline | 64.39 | 0.985 | 0.244 | 2.158 | 22.25 |
| | + overlaps (a) | 61.84 | 0.905 | 0.245 | 2.122 | 20.67 |
| | + (a)+(b) | 61.19 | 0.881 | 0.245 | 2.112 | 20.35 |
| tracks with >= 1 (a) or (b) hit (9,353) | baseline | 173.00 | 1.922 | 0.839 | 4.061 | 21.73 |
| | + overlaps (a) | 162.63 | 1.685 | 0.798 | 3.796 | 19.38 |
| | + (a)+(b) | 150.76 | 1.484 | 0.737 | 3.391 | 16.90 |

Mean added hits on tracks that get any: 1.46 for (a), 2.54 for (a)+(b).

## Caveats
- The simhit-to-reco-hit link takes the first type-4 hitIdx; no check that two kept hits are distinct reco hits or that an extra is not a ghost/duplicate cluster. The Gaussian per-hit errors treat hits as independent.
- (b) is mostly endcap: 69,600 of 72,825, i.e. adjacent disks falling into one radius band, not a module overlap. Its gain mixes "more hits" with "more lever arm along z"; it is not a pure overlap effect.
- Gains are mainly endcap (all-track z0 -10%, d0 -5%); in the barrel |eta| < 0.9 the (a) gain is small (d0 -2.3%, z0 -3.5%, pT 0%).
- Hit order within a slot is "kept first, then extras"; the fit frees all arc lengths so order should not matter, but I did not test a different order. Not done: edge-proximity of kept hits, negative information, no mat > 0 fit, no uncertainties on the resolutions (no bootstrap), no check that the NN pipeline (fixed 6 slots) could use the extra hits.
- Cluster load was ~175 on 192 CPUs at start; used 24 worker processes.

## Commands (lnx4555, from outerML; mirror at /nfs/cms/tracktrigger/logan/claude_autorun/outerML)
```
../venv/bin/python hls4ml/reco/reco-overlap/extras.py
PYTHONPATH=small-NN:small-NN/z0d0_64x64 RS_PROCS=24 ../venv/bin/python hls4ml/reco/reco-overlap/analyze.py > hls4ml/reco/reco-overlap/analyze.log
```
extras.npz stays on the cluster (not copied back).
