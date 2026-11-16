"""report.md from results.json and premise.json (python3 make_report.py)"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
r, p = json.load(open(H / "results.json")), json.load(open(H / "premise.json"))
V = ("kept", "+a", "+b", "+b 1/layer", "+a+b")
LAB = {"kept": "kept (today)", "+a": "kept + (a)", "+b": "kept + (b)", "+b 1/layer": "kept + (b), one per layer/disk (L1-like)", "+a+b": "kept + (a) + (b)"}
PAR = ("d0 [um]", "z0 [mm]", "phi [mrad]", "pT [% of true pT]", "eta [1e-4]")
SC = "disp d0/phi/pT/eta + prompt z0"
G3 = ("all", "barrel |eta|<0.9", "endcap |eta|>=1.6")
f = lambda x: "%.4g" % x
def fit_table(t, groups=G3, ref="kept"):
    o = ["| subset (N tracks) | variant | " + " | ".join(PAR) + " |", "|---|---|" + "---|" * 5]
    for g in groups:
        for v in V:
            x = t[v][SC][g]
            o.append("| %s | %s | %s |" % (f"{g} ({x['N']:,})" if v == "kept" else "", LAB[v], " | ".join(f(x[q]) + ("" if v == ref else " (%+.1f %%)" % (100 * (x[q] / t[ref][SC][g][q] - 1))) for q in PAR)))
    return "\n".join(o)
def hits_table():
    o = ["| subset | variant | mean hits | max | tracks with n hits (3..13) |", "|---|---|---|---|---|"]
    for g, d in p["hits per test track"].items():
        for v in ("kept", "kept+(b)", "kept+(b) one per layer/disk", "kept+(a)+(b)"):
            x = d[v]; o.append("| %s | %s | %.2f | %d | %s |" % (f"{g} ({d['tracks']:,})" if v == "kept" else "", v, x["mean"], x["max"], ", ".join(f"{k}:{c}" for k, c in x["hist"].items())))
    return "\n".join(o)
def l1_table():
    o = ["| sample, collection | subset | L1 tracks | stubs per track | distinct radius bands | tracks with >= 2 stubs in one band | tracks with 2 stubs in one layer/disk |", "|---|---|---|---|---|---|---|"]
    for k, d in p["L1 tracks (gun17)"].items():
        for g in ("all", "barrel", "endcap"):
            x = d[g]; o.append("| %s | %s | %d | %.2f | %.2f | %.1f %% | %.1f %% |" % (k if g == "all" else "", g, x["tracks"], x["nstub (ntuple)"], x["distinct radius bands"], 100 * x["frac tracks with >=2 stubs in one band"], 100 * x["frac tracks with 2 stubs same layer"]))
    return "\n".join(o)
def boot_table(b):
    o = ["| subset | variant | " + " | ".join(q.split(" ")[0] for q in PAR) + " |", "|---|---|" + "---|" * 5]
    for g in G3:
        for v in ("+b 1/layer", "+b", "+a+b"):
            o.append("| %s | %s | %s |" % (g if v == "+b 1/layer" else "", LAB[v], " | ".join("%.3f [%.3f, %.3f]" % (b[g][v][q]["point"], b[g][v][q]["lo"], b[g][v][q]["hi"]) for q in PAR)))
    return "\n".join(o)
def crlb_table(k):
    o = ["| subset | variant | " + " | ".join(PAR) + " |", "|---|---|" + "---|" * 5]
    for g in G3:
        for v in V:
            x = r[k][v][g]; o.append("| %s | %s | %s |" % (g if v == "kept" else "", LAB[v], " | ".join(f(x[q]) + ("" if v == "kept" else " (%+.1f %%)" % (100 * (x[q] / r[k]["kept"][g][q] - 1))) for q in PAR)))
    return "\n".join(o)
def ptg(t):
    o = ["| pT group | N | kept d0 | + (b) 1/layer d0 | ratio | z0 ratio | phi ratio | pT ratio | eta ratio |", "|---|---|---|---|---|---|---|---|---|"]
    for g in t["kept"][SC]:
        if not g.startswith("pT"): continue
        a, b = t["kept"][SC][g], t["+b 1/layer"][SC][g]
        o.append("| %s | %d | %s | %s | %s |" % (g, a["N"], f(a[PAR[0]]), f(b[PAR[0]]), " | ".join("%.3f" % (b[q] / a[q]) for q in PAR)))
    return "\n".join(o)
c = r["cost"]; hp = r["hits_per_track"]
cost = ["| hit slots | lower sensor only: DSPs | both sensors (2 hits per slot): DSPs |", "|---|---|---|"] + [
    "| %s%s | %d | %d |" % (n, " (today)" if n == "6" else "", c["lower sensor only"][n], c["both sensors (2 hits per slot)"][n]) for n in ("6", "7", "8", "9", "10")]
cov = "; ".join("%s: mean %.2f, max %d, <=7 slots %.1f %%, <=8 slots %.1f %%" % (LAB[v], hp[v]["mean"], hp[v]["max"], 100 * hp[v]["frac <= 7"], 100 * hp[v]["frac <= 8"]) for v in V)
txt = f"""# More hits per track: what the fit gains from every layer/disk hit, and what it costs

Scripts: `hits_table.py` (per-hit table with layer/disk ids), `premise.py`, `allfits.py` (all fits, CRLB), `analyze_all.py` (tables, bootstrap, 2-fold LUT, cost), `make_report.py`. Logs: `hits_table.log`, `premise.log`, `allfits.log`, `analyze_all.log`. Raw numbers: `results.json`, `premise.json`; per-track fits `fits_test_prompt.npz`, `fits_test_disp.npz`.

## Short answer
- (b) alone, robust weighted fit (R), stated errors, lower sensor, 12,126 test tracks. "One per layer/disk" is the version an L1 track can carry; plain (b) is the earlier definition. All tracks: d0 {r['fits']['R']['kept'][SC]['all'][PAR[0]]:.1f} to {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[0]]:.1f} um, z0 {r['fits']['R']['kept'][SC]['all'][PAR[1]]:.3f} to {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[1]]:.3f} mm, phi {r['fits']['R']['kept'][SC]['all'][PAR[2]]:.3f} to {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[2]]:.3f} mrad, pT {r['fits']['R']['kept'][SC]['all'][PAR[3]]:.2f} to {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[3]]:.2f} %, eta {r['fits']['R']['kept'][SC]['all'][PAR[4]]:.2f} to {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[4]]:.2f} e-4 (about -9 to -13 %). Barrel |eta| < 0.9: 0 to -2.4 %, within the bootstrap noise for d0, phi, pT. Endcap |eta| >= 1.6: -24 to -34 %.
- The Cramer-Rao limit moves with the hits (stated errors, lower sensor, with scattering: d0 {r['crlb_ms']['kept']['all'][PAR[0]]:.1f} to {r['crlb_ms']['+b 1/layer']['all'][PAR[0]]:.1f} um all tracks, endcap {r['crlb_ms']['kept']['endcap |eta|>=1.6'][PAR[0]]:.1f} to {r['crlb_ms']['+b 1/layer']['endcap |eta|>=1.6'][PAR[0]]:.1f} um) and the fit follows it. The fit gain is not a fit artefact: the information is in the hits.
- Premise: partly wrong as stated. (b) is not always one new hit per new layer/disk: 513 of 13,792 (b) hits in the test set carry the id of a layer/disk already kept, and 2,706 repeat an id among the (b) hits of the same track. Keeping one per layer/disk removes 5 to 25 % of the (b) gain (all-track R: d0 -10.8 % to -10.2 %, z0 -11.6 % to -8.8 %, eta -14.7 % to -12.8 %; endcap pT -36.4 % to -34.3 %). Official L1 tracks do carry these disks (endcap: 5.80 stubs per track, 98.8 % have >= 2 stubs in one radius band).
- Cost: for the one-per-layer set, max 9 hits, 98.9 % of tracks <= 7, 99.8 % <= 8. DSPs (lin.py model): 8 slots x 2 sensors {c['both sensors (2 hits per slot)']['8']} versus {c['both sensors (2 hits per slot)']['6']} today (+{c['both sensors (2 hits per slot)']['8'] - c['both sensors (2 hits per slot)']['6']}, +{100 * (c['both sensors (2 hits per slot)']['8'] / c['both sensors (2 hits per slot)']['6'] - 1):.0f} %); lower sensor only {c['lower sensor only']['6']} (6 slots) to {c['lower sensor only']['8']} (8 slots).
- Not done: the full best fit (both sensors, class errors, best-cluster choice) on the new hits. See "What is missing" for why and a transfer estimate.

## 1. Premise check (`premise.py`, `premise.log`, `premise.json`; ids = (subdet, layer/disk, side) of the simhit)
Hit table: 450,135 lower-sensor OT simhits in a band over 93,359 muons; kind 0 kept 323,901, (a) 53,397, (b) 72,825, (c) 12: same counts as reco-overlap/report.md (`hits_table.log`). Kept reco hits are asserted equal to reco_hits.npz.

- Kept hits repeat a layer/disk id in 1 of 12,126 test tracks (so "one hit per band" is already one per layer/disk, up to that track).
- (b) with a reco hit in the test set: 13,792 hits on 6,222 tracks. **513 of them have the (subdet, layer/disk, side) of a hit that is already kept** (a disk crossed in two radius bands, e.g. two rings of the same disk), **and 2,706 repeat an id among the (b) hits of the same track** (my reading: modules of one disk that overlap; not checked module by module). Over all 93,359 muons, 2,504 (b) simhits have a kept id. So the earlier "(b) = different layer/disk" is relative to the kept hit of the band only. The plain "+ (b)" row below adds these second hits, which an L1 track would not carry. The "one per layer/disk" row keeps the first hit per id (kept hits first, then table order = simhit order) and drops the rest: that is the L1-like set.
- Hits per test track (reco hits only):

{hits_table()}

Barrel tracks gain almost nothing (6.00 to 6.13), endcap tracks go from 4.14 to 6.06 (one per layer/disk), close to a full set of 5 disks plus barrel layers.

- Official L1 tracks (gun17: official hybrid tracks, no pileup, pT 2-200 GeV, CMSSW_17_0_0, geometry D121; stubs of the best genuine track per muon from `l1-vs-offline/gun17/fits/jobs_{{A,B}}.pkl`, bands from the stub's inner-cluster r with extract.slot). The default L1 track keeps 5.74 stubs on average; endcap tracks 5.80 stubs but only 3.9 distinct radius bands, i.e. the L1 tracks do carry the disks that extract.py throws away; no L1 track has two stubs in one layer/disk:

{l1_table()}

Our one-per-layer set has 6.06 hits per endcap track versus 5.80 stubs of L1 tracks (different geometry, pT range and pT >= 1.9 selection, no stub-finding efficiency applied here), so the set is of the same size as what L1 carries but not the same hits.

## 2. Fits (1 sigma = (P84.13 - P15.87)/2; d0, phi, pT, eta on test_disp, z0 on test_prompt; pT in % of true pT)
Same tracks (12,126), 0 failed fits in any variant, hits ordered by distance from the origin, no scattering (mat = 0), stated 3x3 errors, lower sensor, first reco candidate. Baseline W reproduces reco-overlap (146.69 um, 1.647 mm, 0.669 mrad, 3.730 %, 21.83) and its (a) and (a)+(b) rows to the digits shown (`analyze_all.log`). Percentages in brackets are the change against kept. Prompt scoring of all five (the reco-overlap scoring) differs by <= 0.1 % (printed in `analyze_all.log`).

### W (weighted fit, no removal)
{fit_table(r['fits']['W'])}

### R (W + drop the worst hit: fitlib.robust, chi2 drop > 11)
Hits dropped: {100 * r['dropped_hit_fraction']['kept']:.1f} % of tracks (kept), {100 * r['dropped_hit_fraction']['+b 1/layer']:.1f} % (+ (b) 1/layer), {100 * r['dropped_hit_fraction']['+a+b']:.1f} % (+ (a) + (b)).
{fit_table(r['fits']['R'])}

### R + LUT (2-fold on the test tracks, NOT the training-set LUT of the best fit)
Median error per charge x |eta| (0.2 bins) x |c| octile, taken from the other half of the test tracks (twin tracks stay together), subtracted (pT multiplicatively). Shows that a bias table keeps the gain; the absolute numbers are not those of the best fit.
{fit_table(r['fits_lut2fold']['R + LUT'])}

### By pT group (R, kept versus (b) one per layer/disk; ratios)
{ptg(r['fits']['R'])}

The gain sits below 100 GeV (endcap tracks and scattering-dominated bins); above 100 GeV it is 0 to 4 %.

## 3. Cramer-Rao limit (`allfits.py`, fitlib.wfit sigma at the simhit positions, as reco-hitmodel/crlb.py)
Stated errors, lower sensor only, hits chosen as in each variant. Not the class-error limit of crlb_summary.json (92.98 / 1306 / 0.375 / 2.216 / 17.35): that needs class errors and both sensors for the added hits, which I do not have (see below). 1 sigma of 20 normal draws per track, as crlb.summary.

With scattering (Highland kinks, radL from ph2_radL):
{crlb_table('crlb_ms')}

Without scattering:
{crlb_table('crlb_both')}

The limit moves by about as much as the fit does: all tracks, fit R / limit with scattering for d0 is {r['fits']['R']['kept'][SC]['all'][PAR[0]] / r['crlb_ms']['kept']['all'][PAR[0]]:.2f} for kept and {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[0]] / r['crlb_ms']['+b 1/layer']['all'][PAR[0]]:.2f} with (b) one per layer/disk (limit and fit use the same hit set; the limit is at the simhit positions with no cluster noise, so the fit sits near it for both sets). Barrel: the limit does not move (d0 {r['crlb_ms']['kept']['barrel |eta|<0.9'][PAR[0]]:.1f} to {r['crlb_ms']['+b 1/layer']['barrel |eta|<0.9'][PAR[0]]:.1f} um); endcap: -26 % in d0, -23 % in z0, -31 % in phi (one per layer/disk, with scattering).

## 4. Paired bootstrap (1000 resamplings of tracks, ratio of 1 sigma, variant / kept, point [2.5 %, 97.5 %])
Same resampled tracks for numerator and denominator; the 0.7 % statistical error of one 1 sigma on 12k tracks quoted in reco-hitmodel is much smaller than the gaps below except in the barrel.

### W
{boot_table(r['bootstrap_W'])}

### R
{boot_table(r['bootstrap_R'])}

## 5. Cost (reco-study/lin.py model: 150 multiplications per hit and step + 60 per solve, DSP = mults x 22 / 108, 2 steps + removal)
{r['cost']['formula']}.
{chr(10).join(cost)}

Hits per track, test set: {cov}.
A fixed-slot design needs the worst case: 8 slots hold 99.8 % of tracks in the one-per-layer set (9 hold all); tracks with fewer hits leave slots unused. Whether truncation at 7 or 8 slots loses accuracy (which hits to drop) was not fitted. The extra 2 slots on 6 cost {c['lower sensor only']['8'] - c['lower sensor only']['6']} DSPs lower-only and {c['both sensors (2 hits per slot)']['8'] - c['both sensors (2 hits per slot)']['6']} with both sensors; the plain (b)+(a) set (max 16 hits) is not a fixed-slot candidate. A BDT/NN alternative is not costed here.

## What is missing for the full best fit, and a transfer estimate
Ingredients of the best fit (reco-hitmodel/README.md) and what exists for the added hits:
- both sensors: the upper-sensor reco hits are only extracted for the kept slots (stubs/upper_hits.npz); for the added hits they would need a new extraction (upper simhit of the same module, its reco candidates). Not done.
- best cluster among candidates: the added hits carry the first candidate only (as extras.npz); hits_mu.npz-style candidate lists do not exist for them.
- class errors: need module kind, geometry, width parity (hmfeat.npz) of each added hit; not built.
- bias LUT from training tracks: the training-set fits with extras were not run; the 2-fold test-set LUT above is a stand-in.
Transfer estimate (a ratio, not a measurement): apply the R ratios (one per layer/disk, all tracks: d0 {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[0]] / r['fits']['R']['kept'][SC]['all'][PAR[0]]:.3f}, z0 {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[1]] / r['fits']['R']['kept'][SC]['all'][PAR[1]]:.3f}, phi {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[2]] / r['fits']['R']['kept'][SC]['all'][PAR[2]]:.3f}, pT {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[3]] / r['fits']['R']['kept'][SC]['all'][PAR[3]]:.3f}, eta {r['fits']['R']['+b 1/layer'][SC]['all'][PAR[4]] / r['fits']['R']['kept'][SC]['all'][PAR[4]]:.3f}) to the best fit (94.85 um, 1435 um, 0.430 mrad, 2.298 %, 19.19e-4): about {94.85 * r['fits']['R']['+b 1/layer'][SC]['all'][PAR[0]] / r['fits']['R']['kept'][SC]['all'][PAR[0]]:.1f} um, {1435 * r['fits']['R']['+b 1/layer'][SC]['all'][PAR[1]] / r['fits']['R']['kept'][SC]['all'][PAR[1]]:.0f} um, {0.430 * r['fits']['R']['+b 1/layer'][SC]['all'][PAR[2]] / r['fits']['R']['kept'][SC]['all'][PAR[2]]:.3f} mrad, {2.298 * r['fits']['R']['+b 1/layer'][SC]['all'][PAR[3]] / r['fits']['R']['kept'][SC]['all'][PAR[3]]:.2f} %, {19.19 * r['fits']['R']['+b 1/layer'][SC]['all'][PAR[4]] / r['fits']['R']['kept'][SC]['all'][PAR[4]]:.2f}e-4. This is likely an upper bound on the gain: the best fit is already at 1.02 to 1.10 times its class-error limit, and the stated-error ratio carries more weight for the poorly measured endcap hits than the class errors do. Treat it as "up to about -10 %", not as a result.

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
FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve \\
  RS_PROCS=40 ../venv/bin/python hls4ml/reco/reco-allhits/allfits.py > hls4ml/reco/reco-allhits/allfits.log
```
Locally (numpy only, after copying fits_test_*.npz, premise.json back): `python3 analyze_all.py > analyze_all.log; python3 make_report.py`.
hits_table.npz stays on the cluster.
"""
(H / "report.md").write_text(txt)
