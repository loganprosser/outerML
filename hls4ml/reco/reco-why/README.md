# Why are the reco hits "terrible"? Missing, merged, or something else

Muon gun (9,973 events, 93,359 muons pT >= 1.9 GeV), ttbar PU200 (37,033 tracks), test set = the 12,126 tracks of best_vs_sim (alignment asserted by
re-using reco-improve's jobs: the first lower clusters equal the reco CSV to 0.0 cm). 1 sigma = (P84.13 - P15.87)/2. Truth is used only for diagnosis (simhit residuals, smearing
reference), never as an input to the reco fits. No fit failed in any step (0 of 12,126 per step and set).

## Answer in one paragraph
Not missing hits (0.087% of OT simhits; none in the ladder), not merged hits (0.02% of clusters in the muon gun, 0.7% lower / 2.6% upper sensor in ttbar), and wrong
extra clusters cost only about 6%. The reco hits behave like an ideal Gaussian detector with the stated errors (step d is within 3% of step b for every parameter). What the
simhit nets had and the reco hits do not is the exact position: the binary strip readout (precise axis 17-29 um instead of 0) and, above all, no useful along-strip
coordinate: 97% of the z0 and eta information comes from the PS macro-pixel sensors (1.467 mm), 2S and PS-strip sensors add 0% (they only give a position uniform over 5.0 / 2.35 cm).

## Part 1: hit level (part1.json, simhits_mu.npz)
| quantity | muon gun | ttbar PU200 |
|---|---|---|
| OT simhits with no cluster of any type (all radii, both sensors) | 787 of 902,197 = 0.087% (lower 0.084%, upper 0.090%; flat in pT 0.076-0.120%, slot, PS/2S) | n/a (lower slots only) |
| tracks with >= 1 such simhit | 778 of 67,580 tracks with an OT simhit = 1.15% | n/a |
| OT simhit that is linked but has no type-4 cluster | 0 | |
| first cluster also holds another track's simhit, lower / upper sensor | 0.02% / 0.02% | 0.72% / 2.60% (upper slot 1: 6.1%; rises with pT: 0.7% (<5 GeV) to 2.8-5.6% above 65 GeV, few tracks) |
| simhits with > 1 cluster, lower / upper | 4.13% / 2.76% (flat in pT: 3.9-4.2% / 2.6-2.8%; barrel PS 4.9%, endcap PS 5.6%, 2S 2.7%) | 4.28% / 2.84% |
| first linked cluster is not the one nearest the simhit, lower / upper (all slots) | 2.06% / 1.36% (rises 1.9% to 2.3% with pT); 50% of the multi-cluster simhits | 2.19% / 1.44% |
| distance first cluster to simhit along the precise axis, multi-cluster slots, lower | median 35 um (nearest cluster 18 um), when wrong median 0.59 mm, P90 2.3 mm | similar |
| hits with the first cluster > 5 sigma (stated) off, lower / upper | 1.62% / 1.50%; 92% / 90% of them are multi-cluster simhits, 0.04% merged | 2.0% / 2.4%; merged 9% / 25% |

Facts that follow: (1) slots in hits_mu are exactly the slots with a cluster (checked), and the old sim-hit nets used the same rule (first OT simhit per radius bin
with hitType 4), so sim and reco inputs have the same slots; a lost simhit (missing: 0.087%) is invisible to both. Slot occupancy is a geometry effect shared by both: tracks have
on average 1.07 (pT < 5), 2.2 (5-30), 5.1 (30-65), 5.7 (65-100), 5.9, 6.0 (>= 135 GeV) lower slots; only 65% of all muons have >= 3, but 100% above 65 GeV.
(2) Merging is a ttbar effect (dense events) and is negligible for the muon gun the nets are tested on. (3) The outliers are almost all extra clusters of one simhit
(delta rays, split clusters): the extraction's "first cluster" is the nearest only half the time.

Residual reco - simhit, precise axis (module-normal-orthogonal eigenvector of the stated covariance, oriented along +phi), single-cluster unmerged hits, both sensors, muons:
| module | stated pitch/sqrt12 [um] | measured 1 sigma [um] | bias [um] | tail > 5 sigma | hits with > 100 um (all first clusters) |
|---|---|---|---|---|---|
| barrel PS-p / PS-s, L1-L3 | 28.9 | 23.3, 21.5, 20.4 (lower) | -0.1 to 0.2 | 0.1% | 1.5-2.1% |
| barrel 2S, L4-L6 | 26.0 | 17.3, 17.2, 16.8 | 0.1-0.5 | 0.2% | 1.5-2.2% |
| endcap PS (p and s), 5 disks | 28.9 | 28.8-29.5 | -0.4 to 0.3 | 0.1-0.2% | 1.2-1.9% |
| endcap 2S | 26.0 | 24.2-25.2 | 0.1-0.7 | 0.1-0.25% | 1.3-1.9% |
Barrel stated errors are 1.3-1.5x conservative (half-strip clusters from the Lorentz drift); endcap errors are right. Resolution improves slightly with pT in the barrel
(PS 24.0 to 19.3 um). Along the strip: PS-p 0.49 mm (stated 0.42), PS-s 0.78 cm (0.68), 2S 1.67 cm (1.45): uniform over the cell (0.34 x length), unbiased (< 0.2 mm / 0.2 mm / 0.2 mm).
Information from the fit (info.json, real robust fits on the prompt test tracks, along-strip variance of one sensor class set to (100 cm)^2):
| removed class | share of z0 information lost, barrel / 0.9-1.5 / >= 1.5 | share of eta information lost, barrel / 0.9-1.5 / >= 1.5 |
|---|---|---|
| PS macro-pixel | 98% / 78% / 99% (z0: 931 -> 6578 um barrel) | 97% / 76% / 98% |
| PS strip | 0.1% / -1% / 1% | 0.7% / -0.5% / -0.6% |
| 2S | 0% / -4% / 0.4% | -0.9% / -4% / 1.2% |
(Negative values are noise from robust hit removal; PS-p alone reproduces the full-fit z0 and eta within 0.6% / 1.8%.)

## Part 2: ladder (ladder.json; same robust weighted fit, stated ph2 covariance as weights at every step, no LUT)
d0, phi, pT, eta on test_disp; z0 on test_prompt. Groups: all, barrel |eta| < 0.9, pT 0-30, 30-65, 65-100, 100-135, >= 135 GeV.
Step a0 (simhits at slots whose simhit made no cluster) was dropped: those slots are not in hits_mu.npz by construction (identical to a), so the missing-hit cost cannot be put on the ladder;
it is bounded by the rates above (1.15% of tracks lose one OT simhit).
| step | d0 [um] all / barrel | z0 [um] all / barrel | phi [mrad] all / barrel | pT [%] all / barrel | eta [1e-4] all / barrel |
|---|---|---|---|---|---|
| a exact simhits (multiple scattering only) | 53.7 / 16.9 | 190 / 24 | 0.317 / 0.092 | 1.96 / 0.71 | 2.82 / 0.94 |
| b simhits + Gaussian noise, stated covariance | 113.5 / 56.0 | 1469 / 859 | 0.513 / 0.206 | 3.19 / 1.86 | 19.4 / 19.9 |
| c1 binary emulation: half-strip grid, along-strip = strip centre | 91.8 / 35.4 | 1332 / 879 | 0.430 / 0.140 | 2.57 / 1.18 | 18.5 / 19.9 |
| c2 same, full-strip grid | 100.5 / 40.5 | 1396 / 881 | 0.464 / 0.154 | 2.80 / 1.36 | 19.0 / 20.1 |
| d' reco, cluster nearest the simhit (oracle) | 103.3 / 42.3 | 1412 / 895 | 0.474 / 0.163 | 2.86 / 1.42 | 19.3 / 20.3 |
| d reco, first linked cluster | 110.5 / 44.9 | 1481 / 931 | 0.510 / 0.172 | 2.99 / 1.47 | 20.0 / 21.1 |
| e reco, chi2-chosen cluster | 104.5 / 42.8 | 1437 / 917 | 0.479 / 0.164 | 2.88 / 1.43 | 19.5 / 20.7 |
| d, lower sensor only | 123.3 / 54.6 | 1549 / 939 | 0.547 / 0.200 | 3.35 / 1.80 | 20.9 / 21.3 |
| e, lower sensor only | 121.3 / 54.3 | 1524 / 932 | 0.537 / 0.198 | 3.29 / 1.78 | 20.4 / 21.0 |
d and e reproduce reco-improve/results.json to 1e-9 (asserted); d recomputed here on 300 tracks equals the stored fit to 0.0.
95% half-width (P97.5-P2.5)/2, d0 all: a 309, b 525, c1 462, d 654, d' 525, e 534 um (d0 tail shrinks 654 to 534 um with the chi2 choice).
Tracks with an ambiguous (multi-cluster) slot: 3,222 of 12,126 (27%): d0 d 135 um vs e 106 um there; on the other 8,904 tracks d = e = 104 um.
Caveats: c1/c2 snap the exact simhit to a lattice anchored on the reco cluster of the same sensor (module frames not rebuilt; the grid phase, not the pitch, comes from the reco hit);
a has no scattering-aware weights, so it is not the exact-hit optimum (the old nets reached d0 35 um). Hits are displaced to d0 +-2 mm by the same re-propagation as the datasets.

## Part 3: for the professor
- Missing hits: 0.087% of OT simhits (1.15% of tracks lose one); the old sim-hit inputs had the same slots. Not a cause. Fix: none needed.
- Merged hits: 0.02% of clusters in the muon gun (0.7% / 2.6% in ttbar, rising with pT). Not a cause for muons; relevant for ttbar and for a real trigger, where the chi2 hit removal is the fix.
- Extra clusters of one simhit (delta rays, splits): 4.1% lower / 2.8% upper sensor of simhits; the first linked cluster is wrong for 2.1% / 1.4% of hits and gives 90% of all > 5 sigma outliers. Cost of the first-cluster choice (d vs d'): d0 +7%, phi +8%, pT +4%, z0 +5%, eta +4%; choosing by chi2 (e) recovers 85-95% of it.
  The FPGA must do this choice itself (the file links give it only the first one): fixable.
- Intrinsic binary resolution is the main cost: a to b is x2.1 (d0), x1.6 (phi), x1.6 (pT) and the reco hits sit at b (d within 3% of b for phi, pT, eta; d0 -3%, z0 +1%). Real clusters are 17-29 um, close to or better than the stated pitch/sqrt12.
- 2S and PS-strip sensors have no along-strip information: z0 1.47 mm and eta 20e-4 (vs 0.19 mm and 2.8e-4 for exact z, x7.8 and x7.1 worse); 97% of the z and eta information comes from the PS macro-pixel modules, 0% from 2S and PS strips.
  Not fixable at the hit level (hardware); only cluster-level features (PS pixel row positions, cluster width, charge) could add something.
- The room above the Gaussian detector is the half-strip lattice: the binary-ideal emulation c1 is 17% better than d for d0 (92 vs 110), 16% for phi, 14% for pT, 10% for z0, 8% for eta, all tracks; c2 (single strip) is 9% better. Using cluster width/parity,
  a Lorentz-drift correction and the bend (cluster widths of both sensors) is the candidate for "additional characteristics of the hits"; not tested here as network inputs.
- The lower sensor alone is 11-12% worse in d0 than both sensors (123 vs 110 um): using the upper hit already pays.

## Files (cluster /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/reco-why = this folder)
extract_all.py (all simhits -> simhits_mu.npz, cluster only, 65 s), part1.py -> part1.json, ladder.py -> ladder.npz (cluster only), score.py -> ladder.json, info.py -> info.json,
plots.py (Mac: SimToRecoDL/venv python) -> fig_ladder.png, fig_ladder_pt.png, fig_hit_widths.png, fig_rates_pt.png, fig_zinfo.png; run.sh, logs.
