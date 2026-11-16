# Module overlaps as box intersections: does a narrower coarse coordinate help?

Everything here is in `reco-edges/` (scripts, logs, jsons). Large intermediates (`hits.npz`, `modules.npz`, `pairs_*.npz`, `neg.npz`, `run_c_params.npz`) stayed on the cluster. Reco hits, muon gun (10mu pT 0.5-50), same 93,359 tracks and 12,126 test tracks as reco-overlap and reco-hits.

## Summary
- The idea is right for 2S modules and its validation is clean, but its payoff in the track fit is small. Truth is inside the intersection for 98.2% (barrel 2S, coarse-direction pairs) to 99.2% (endcap 2S); the intersection is 0.56 cm wide (median) instead of 5.03 cm in the barrel and the centre is good to 0.24 cm rms instead of 2.25 cm.
- Refit of W, all 12,126 test tracks: z0 1.483 (Gaussian overlap hits) -> 1.468 mm with the box (-1.0%, bootstrap +-0.5%), eta 20.01 -> 19.69e-4 (-1.6%, +-0.4%), d0 and phi unchanged within noise. Relative to the plain kept hits (z0 1.647 mm) the whole overlap gain is now 10.9% in z0 instead of 9.9%.
- The gain concentrates where the tracks have a coarse-direction overlap on a 2S module in the barrel: z0 0.888 -> 0.823 mm (-7.3%), eta 19.47 -> 18.10e-4 (-7.0%), on 1,140 test tracks (9% of the test set). Those tracks are the minority; the z0 of most tracks is set by the PS layers (0.42 mm per hit), which a 2S box does not change.
- Two things that did not work: (a) replacing PS overlaps by boxes gives nothing (PS cell is 1.47 mm and the intersection is still 0.7 of a cell) and costs a little d0; (b) widening the box by 0.5 mm for safety loses the whole gain (z0 1.529 mm, worse than the Gaussian treatment) because PS boxes get over-widened.
- Negative information (neighbour did not fire): not usable as implemented. My data-driven module edges fail the truth check (31% of the "excluded" crossings are actually inside the excluded strip for endcap 2S, 7% barrel 2S, 82-92% PS), so no gain is quoted. Counts of hits touched are given in D.

## A. Where is the neighbouring module? (53,397 pairs: kept hit + same-layer other-module extra, 36,662 tracks)
Method. Per-hit cell frame from the ph2 covariance eigen-decomposition: long axis u (sigma 14.5 mm 2S, 0.42 mm PS, so L = sqrt12 sigma = 5.03 cm and 0.147 cm), precise axis v (26 or 29 um, W = 90 or 100 um), normal n (sigma 0). Module frames and midrange centres come from the 40 first ttbar PU200 events (`modules.py`, 13,200 detIds, median 278 hits per module; the extent of hit centres plus one cell is the module extent: 2S 10.05 x 9.1 cm, PS 4.69 x 9.59 cm). For each pair the centre offset D = centre_B - centre_A is projected on A's u and v and divided by A's extent along that axis: nu = |D_u|/L_mod, nv = |D_v|/W_mod. "coarse" = nu > nv.

A first attempt used the hit separation corrected for the track path (reco-centre offset at the true crossing). It does not measure the module offset, because both cells contain the crossing and the offset is then bounded by the cell size (PS gave 0.4 mm for every pair). It was dropped; module centres are the right quantity.

| subdet / type | pairs | coarse only (nu>0.5, nv<=0.5) | precise only | diagonal | adjacent along coarse (nu>nv) | median abs D_u, D_v [cm] |
|---|---|---|---|---|---|---|
| barrel 2S | 3,458 | 59.3% | 32.8% | 7.9% | 61.7% | 9.10, 0.11 |
| barrel PS | 29,645 | 57.7% | 35.5% | 6.9% | 62.2% | 3.47, 0.02 |
| endcap 2S | 8,603 | 38.1% | 48.8% | 13.0% | 49.2% | 5.84, 7.90 |
| endcap PS | 11,691 | 41.7% | 48.0% | 10.3% | 51.4% | 2.83, 7.89 |
| all | 53,397 | | | | 57.7% | |

Barrel: the neighbours are either the next module of the rod along z (offset D_u about 9.1 cm for a 10.05 cm 2S module, so an overlap strip of about 1 cm) or the next rod in phi (D_v about one module width, 9 cm, at a different radius; D_u about 0). Endcap: ring neighbours (offset along r) and phi neighbours are about equally common; disks 1-2 are more radial, disks 3-5 more in phi (median nu 0.20, nv 0.82). Per layer and disk numbers: `analysis_a.log`. Of the 2S barrel pairs, 2,323/3,458 (67%) lie along z, matching a 0.7-1 cm overlap strip.

## B. Box intersection and its validation
Method (`core.interval`, `analysis_b.py`). Cell i is centre +- L/2 along u_i. The crossing on plane i is Q = h_i + a u_i. The track direction t at hit i comes from the W fit of the kept hits (tangent of the fitted helix at that hit). Q reaches plane j after path D with n_j.(Q + D t - h_j) = 0; cell j requires |u_j.(Q + D t - h_j)| <= L_j/2. This is linear in a, so cell j maps to an interval in a; intersect with [-L_i/2, L_i/2]. In the barrel this is the delta_r cot(theta) shift of the brief, written for arbitrary module orientation (disks, tilted PS). Pseudo-measurement: centre = middle of the intersection, sigma_coarse = width/sqrt12, precise axes untouched. Truth: a_true = u_i.(sim_i - h_i) from the lower-sensor simhit. Pairs with a fitted track: 50,718 (34,355 tracks with >= 3 kept reco hits).

| class, subdet, type | pairs | empty | truth in cell i alone | truth in intersection | width median [cm] (p16, p84) | width / L | centre error: hit i own 1σ / rms [cm] | intersection centre 1σ / rms [cm] |
|---|---|---|---|---|---|---|---|---|
| coarse-class, barrel 2S | 2,134 | 0.2% | 99.9% | 98.2% | 0.561 (0.165, 0.731) | 0.11 | 2.411 / 2.250 | 0.172 / 0.240 |
| coarse-class, endcap 2S | 4,233 | 0.0% | 100% | 99.2% | 1.385 (0.570, 2.089) | 0.28 | 2.116 / 1.844 | 0.445 / 0.449 |
| coarse-class, barrel PS | 18,450 | 2.5% | 98.6% | 95.0% | 0.104 (0.060, 0.134) | 0.71 | 0.050 / 0.044 | 0.033 / 0.033 |
| coarse-class, endcap PS | 5,046 | 0.9% | 98.4% | 97.0% | 0.106 (0.059, 0.134) | 0.72 | 0.050 / 0.043 | 0.033 / 0.030 |
| precise-class, barrel 2S | 1,324 | 0.2% | 99.7% | 99.3% | 3.488 (2.022, 4.583) | 0.69 | 1.748 / 1.465 | 1.096 / 1.031 |
| precise-class, endcap 2S | 4,370 | 0.1% | 99.9% | 99.8% | 4.481 (4.171, 4.656) | 0.89 | 1.672 / 1.426 | 1.415 / 1.210 |

All pairs and the PS precise rows: `validate_b.log`. "Empty" = the two cells do not intersect after the track shift (inconsistent hits), "in intersection" is counted over the non-empty ones.

Findings.
1. The box is calibrated. In bins of width w, the rms of (centre - truth) matches w/sqrt12 for 2S (barrel: w 0.5-1.0 cm: rms 0.200 vs predicted 0.193; w 2-3 cm: 0.748 vs 0.729; w 4-6 cm: 1.320 vs 1.308; endcap similar). The Gaussian treatment assumes one sigma of 1.03 cm (two 5 cm cells combined) for every pair, while the real spread runs from 0.02 to 1.3 cm. Truth inside the box is 97-99.9% for 2S in every bin of width above 0.1 cm.
2. For two cells of equal length the inverse-variance mean of the two Gaussian hits and the box centre are the same point (validation columns "gauss" and "box" agree to three digits). The gain of the box is therefore not a better centre but the per-pair width: the weight in the fit follows w, not a fixed 1.03 cm. That also says why the ordinary Gaussian refit already captured most of the benefit and why precise-class pairs gain nothing: there the two cells are almost the same cell (width / L 0.69-0.89), and the Gaussian mean (sigma 1.03 cm) matches the observed spread (1.03 cm rms barrel 2S).
3. PS is the weak spot. The truth is outside the intersection for 3-5% of PS pairs (2% already outside the single own cell: the simhit position and the ph2 cell do not always agree within one 1.47 mm macro-pixel), and for w < 0.03 cm the observed rms (0.034 cm) is 5x the predicted w/sqrt12 (0.006 cm). I used a floor of 0.02 cm on w in the fit; a larger floor was not tried.
4. For a track at the observed width distribution the median 2S barrel intersection is 0.56 cm, which is the 0.7-1 cm overlap strip of the offset modules. The idea as stated in the brief ("a few mm instead of 5 cm") is right for the lower tail only (p16: 0.165 cm).

## C. Refit (W, mat = 0, prompt, 12,126 test tracks, same tracks in every row, 0 failed fits)
Score = (P84.13 - P15.87)/2 of (fit - truth); pT as 100 (|c_true/c_fit| - 1) [% of true pT]. Variants: 1 kept hits; 2 + all same-layer other-module hits as Gaussian measurements (reproduces reco-overlap exactly: 146.69/1.647, 139.02/1.483); 3a coarse-class pairs replaced by the box pseudo-measurement (kept hit moved to the intersection centre with sigma_coarse = w/sqrt12; the extra hit keeps only its precise axis, its coarse variance set to (50 cm)^2) and precise-class extras added as in 2; 3b the same for every extra whatever the direction; 3b+ = 3b with the intersection widened by 0.5 mm per side; 3a-2S / 3a-PS = 3a on 2S only / PS only. "Coarse-direction overlap" tracks = at least one extra of the coarse class (nu > nv).

| subset (N) | variant | d0 [um] | z0 [mm] | phi [mrad] | pT [% of true pT] | eta [1e-4] |
|---|---|---|---|---|---|---|
| all (12,126) | 1 kept | 146.69 | 1.647 | 0.669 | 3.730 | 21.83 |
| | 2 Gaussian overlap | 139.02 | 1.483 | 0.643 | 3.538 | 20.01 |
| | 3a coarse box | 138.67 | 1.468 | 0.640 | 3.543 | 19.69 |
| | 3b all box | 140.03 | 1.474 | 0.643 | 3.565 | 19.68 |
| | 3b+ (+0.5 mm) | 139.74 | 1.529 | 0.649 | 3.565 | 20.23 |
| | 3a-2S | 138.81 | 1.472 | 0.642 | 3.537 | 19.79 |
| | 3a-PS | 139.15 | 1.482 | 0.642 | 3.553 | 19.93 |
| barrel abs(eta) < 0.9 (4,532) | 1 | 63.28 | 0.962 | 0.235 | 2.085 | 21.99 |
| | 2 | 61.80 | 0.928 | 0.233 | 2.086 | 21.18 |
| | 3a | 61.75 | 0.915 | 0.232 | 2.090 | 20.82 |
| | 3b | 61.92 | 0.902 | 0.233 | 2.086 | 20.70 |
| | 3a-2S | 61.79 | 0.919 | 0.233 | 2.085 | 20.74 |
| coarse-direction overlap (4,692) | 1 | 146.41 | 1.678 | 0.664 | 3.663 | 20.49 |
| | 2 | 138.45 | 1.393 | 0.632 | 3.362 | 17.41 |
| | 3a | 137.30 | 1.368 | 0.627 | 3.395 | 16.61 |
| | 3b | 139.13 | 1.379 | 0.638 | 3.418 | 16.70 |
| | 3a-2S | 136.98 | 1.376 | 0.629 | 3.364 | 16.89 |
| same, barrel (1,140) | 1 | 66.13 | 0.994 | 0.248 | 2.114 | 21.45 |
| | 2 | 63.44 | 0.888 | 0.248 | 2.085 | 19.47 |
| | 3a | 65.05 | 0.823 | 0.249 | 2.097 | 18.10 |
| | 3b | 64.96 | 0.816 | 0.249 | 2.085 | 18.16 |
| | 3a-2S | 63.85 | 0.831 | 0.248 | 2.080 | 18.23 |
| | 3a-PS | 64.96 | 0.877 | 0.249 | 2.123 | 19.66 |
| same, with a 2S module in the pair (1,204) | 1 | 122.58 | 1.461 | 0.534 | 3.188 | 18.43 |
| | 2 | 110.89 | 1.215 | 0.492 | 2.908 | 14.80 |
| | 3a | 114.32 | 1.142 | 0.485 | 2.958 | 13.29 |
| | 3a-2S | 115.35 | 1.152 | 0.489 | 2.960 | 13.27 |
| coarse-direction overlap, endcap abs(eta) >= 0.9 (3,552) | 1 | 175.50 | 2.002 | 0.852 | 4.069 | 19.98 |
| | 2 | 163.33 | 1.659 | 0.799 | 3.631 | 16.50 |
| | 3a | 162.05 | 1.632 | 0.808 | 3.697 | 16.09 |

Paired bootstrap (300 resamples), 1σ ratio variant / variant 2 (`boot.log`):

| subset | variant | d0 | z0 | eta |
|---|---|---|---|---|
| all | 3a | 0.996 +- 0.006 | 0.991 +- 0.005 | 0.985 +- 0.004 |
| all | 3b+ (0.5 mm margin) | 1.006 +- 0.007 | 1.034 +- 0.008 | 1.013 +- 0.006 |
| barrel | 3a | 1.001 +- 0.005 | 0.985 +- 0.005 | 0.981 +- 0.006 |
| coarse-overlap | 3a | 0.995 +- 0.013 | 0.980 +- 0.012 | 0.957 +- 0.010 |
| coarse-overlap, barrel | 3a | 1.008 +- 0.018 | 0.920 +- 0.021 | 0.926 +- 0.020 |
| coarse-overlap, barrel | 3a-2S | 1.000 +- 0.010 | 0.942 +- 0.019 | 0.932 +- 0.018 |
| coarse-overlap, barrel | 3a-PS | 1.006 +- 0.017 | 0.986 +- 0.014 | 1.001 +- 0.014 |

Reading. The z0 and eta gain is real (several sigma) but is 1-2% overall and 7-8% only where a 2S coarse overlap exists in the barrel. It comes from 2S (3a-2S carries most of it; 3a-PS gives nothing). d0 does not improve and rises 2.5-3% on the tracks with a coarse overlap in the barrel / on 2S modules (63.44 -> 65.05 um barrel; 110.9 -> 114.3 um): not significant on the barrel subset alone (+0.8 +- 1.8%), but seen in both PS and 2S variants; I did not find its cause (candidates: the pseudo-hit is moved along a tilted or radial long axis, which couples into the bending plane; the hard box can be wrong for 1-5% of hits).

## D. Negative information (optional): not usable as built
`neg.py`: for each kept hit, neighbour modules of the same subdet, layer and side (centres within 14 cm, hit inside B's width) give an overlap strip along u (B's midrange rectangle). If the track has no simhit on B and the cell reaches into the strip, the allowed interval loses the strip.

| subdet / type | kept hits | cell reaches a neighbour strip | interval would shrink | mean shrink when applied | truth inside strip, B fired | truth inside strip, B NOT fired (should be 0) |
|---|---|---|---|---|---|---|
| barrel 2S | 83,411 | 51.4% | 48.8% | 13.9% of L | 96.7% | 6.9% |
| endcap 2S | 43,804 | 58.3% | 48.4% | 40.3% | 92.3% | 30.6% |
| barrel PS | 144,562 | 27.8% | 14.0% | 86% | 94.6% | 82.3% |
| endcap PS | 52,124 | 38.9% | 24.0% | 94% | 97.4% | 92.2% |

The right-hand column is the validity check and it fails: the rectangle edges from hit centres are not accurate enough (neighbour definition, tilted and rod-staggered modules, tracks whose B simhit lands in another radius slot are all candidates; not investigated). A hard exclusion with 7-92% wrong would bias the fit, so I did not run a refit. What the numbers allow: barrel 2S would touch about half of its hits with a 14% mean shrink of a 5 cm cell, and the upper bound of the gain follows from the positive-information result (the coarse part of the 2S hits is worth z0 -1% overall); I expect the same order or less. Not done: accurate edges (needs the CMSSW geometry, not the ntuple), the refit.

## E. FPGA side
- Data: an L1 candidate carries one stub per layer. The box needs the second stub of the overlapping module, i.e. its coarse coordinate (z in the barrel, r on disks, about 10-12 bits), its module id (to get the offset to the first module plane, a constant per module pair) and its cell length (a flag per module type). The track finder would have to keep both stubs of a layer. About half the hits (53,397 pairs / 323,901 kept hits = 16.5% of hits have a cat-(a) partner; 56% of test tracks have one).
- Cost of the intersection itself: the shift of cell j into plane i, D(u_j.t) with t = (cos, sin, cot(theta)) from the current fit, is one multiply by a per-pair constant times cot(theta) (about 1 DSP) plus constant offsets; interval ends: 4 adds, 2 compares and 2 muxes (max of lows, min of highs), width = 1 subtract, centre = 1 add and a shift, sigma = a table lookup of width (replaces the 1/12 factor). Roughly 100-200 LUTs and about 3 pipeline stages per overlapping pair, in parallel for the 6 layers. The pseudo-hit then needs one extra input to the fit or NN: a per-slot coarse sigma (width) next to the position. The existing 6-slot NN takes one position per slot; carrying the width needs a feature per slot (an input-size increase of 6).
- Verdict: the intersection is cheap, passing the second stub is the real cost; given a gain of z0 -1% overall (-7% for barrel 2S coarse-overlap tracks) it is not worth it unless the second stubs are already available for another reason (the Gaussian overlap hits alone give z0 -10%, d0 -5%, and are the larger lever).

## Caveats
- Truth is the first lower-sensor simhit per layer band; reco-hit link = first type-4 hitIdx (as reco-overlap). 2% of PS hits lie outside their own cell in truth.
- W fit without scattering (mat = 0), prompt tracks only, no NN. The tangent used for the plane shift comes from the W fit of the kept hits only; it was not iterated with the extras.
- Module rectangles and neighbour classes come from only 40 ttbar events (median 278 hits per module) and midranges of quantised cell centres; edge accuracy is ~ a cell for PS. The class (coarse/precise/diagonal) uses a 0.5 threshold; endcap modules are wedge shaped, so the projection on A's axes is approximate (|u_A.u_B| >= 0.945 for 99% of pairs).
- Extras are lower-sensor simhits in the same radius band as the kept hit; a neighbour hit that falls in another band is not an extra and not paired (relevant for disk ring neighbours near the band edges 45/60/80/100 cm).
- The box floor w >= 0.02 cm, the 0.5 mm margin and the (50 cm)^2 coarse variance of the extra are fixed choices; only the margin was varied. Uncertainties: bootstrap over the test tracks only (not over the simulated sample).
- Unexplained: the d0 loss of 2.5-3% on tracks with coarse overlaps (barrel or 2S).
- Cluster: load 5-14 on 192 CPUs, 24 processes, runs took under 30 s each; nothing outside `claude_autorun` touched; reco-wnets and fpga-config/data_recowf not used.

## Commands (lnx4555 from outerML; mirror /nfs/cms/tracktrigger/logan/claude_autorun/outerML)
```
export PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-edges RS_PROCS=24
../venv/bin/python hls4ml/reco/reco-edges/extract.py        # hits.npz, 34 s
../venv/bin/python hls4ml/reco/reco-edges/modules.py 40     # modules.npz, ttbar PU200 first 40 events
../venv/bin/python hls4ml/reco/reco-edges/analysis_a.py > hls4ml/reco/reco-edges/analysis_a.log
../venv/bin/python hls4ml/reco/reco-edges/analysis_b.py     # pairs_box.npz
../venv/bin/python hls4ml/reco/reco-edges/validate_b.py > hls4ml/reco/reco-edges/validate_b.log
../venv/bin/python hls4ml/reco/reco-edges/run_c.py > hls4ml/reco/reco-edges/run_c.log
../venv/bin/python hls4ml/reco/reco-edges/boot.py > hls4ml/reco/reco-edges/boot.log
../venv/bin/python hls4ml/reco/reco-edges/neg.py > hls4ml/reco/reco-edges/neg.log
```
Files: `ed.py` (cell frame, pair list), `core.py` (W fit with tangents, interval), `extract.py`, `modules.py`, `analysis_a.py`, `analysis_b.py`, `validate_b.py`, `run_c.py`, `boot.py`, `neg.py`, logs and jsons.
