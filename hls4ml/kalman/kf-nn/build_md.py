"""kf-nn: results.json, fragments.md, sample_stats.json, ablation_d0.json, d0_hold.json -> report.md (numbers are read from the json files, text is fixed).  python3 build_md.py"""
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent
R = json.load(open(H / "results.json"))
S = json.load(open(H / "sample_stats.json"))
AB = json.load(open(H / "ablation_d0.json"))
DH = json.load(open(H / "d0_hold.json"))
G, P = R["gun17"], R["pu200"]
frag = open(H / "fragments.md").read()
sec = {m.group(1): m.group(2).strip() for m in re.finditer(r"### (.+?)\n(.*?)(?=\n### |\Z)", frag, re.S)}
PAR = ("pt", "z0", "phi", "eta", "d0")
NAME = {"pt": "pT [%]", "z0": "z0 [mm]", "phi": "phi [mrad]", "eta": "eta [1e-4]", "d0": "d0 [um]"}
MODE = dict(pt="beam", z0="beam", phi="beam", eta="beam", d0="free")


def wtl(T, mode, m, ref):
    c = T[mode]["wtl"].get(f"{m} vs {ref}")
    return "-" if c is None else f"{c['W']}/{c['T']}/{c['L']}"


def pcount(T, p, m):
    src = T[MODE[p]]["cells"].get(f"{m} vs improved KF + LUT")
    n = {"W": 0, "T": 0, "L": 0}
    for k, v in src.items():
        if k.split("|")[0] == p:
            n[v[0]] += 1
    return n


def sig(T, m, p, b):
    return T[MODE[p]]["rows"][m][f"{p}|all|{b}"]


def f(x, p):
    return f"{x:.1f}" if p in ("d0", "eta") and x >= 10 else f"{x:.3g}"


def fam_label(m):
    return {"a": "FastFit + net", "b_kf": "improved KF (params only) + net", "b": "Frankenstein b", "c": "Frankenstein c", "d": "official KF + chi2 + net"}[m.split(" ")[0]] + " " + m.split(" ")[-1]


NETS = [f"{fam} NN {sz}" for fam in ("a", "b_kf", "b", "c", "d") for sz in ("8x8", "16x16")]
# ---- best per parameter: most W minus L against improved KF + LUT, ties by fewer DSP
best_rows = []
for p in PAR:
    sc = []
    for m in NETS:
        n = pcount(G, p, m)
        dsp = G[MODE[p]]["info"][m][p]["dsp"] if p in G[MODE[p]]["info"][m] else 0
        sc.append((n["W"] - n["L"], -dsp, m, n, dsp))
    sc.sort(reverse=True)
    _, _, m, n, dsp = sc[0]
    npu = pcount(P, p, m)
    best_rows.append(f"| {NAME[p]} | {fam_label(m)} | {n['W']}/{n['T']}/{n['L']} | {npu['W']}/{npu['T']}/{npu['L']} | {f(sig(G, m, p, '2-5'), p)} / {f(sig(G, 'improved KF + LUT', p, '2-5'), p)} / {f(sig(G, 'official KF', p, '2-5'), p)} | "
                     f"{f(sig(G, m, p, '>=135'), p)} / {f(sig(G, 'improved KF + LUT', p, '>=135'), p)} / {f(sig(G, 'official KF', p, '>=135'), p)} | {dsp} |")
best_tab = "\n".join(["| parameter | best model | W/T/L vs improved KF + LUT, gun17 (28 cells) | same, PU200 frozen | 1 sigma 2-5 GeV: model / improved KF + LUT / official KF | 1 sigma >=135 GeV: same | net DSP |", "|---|---|---|---|---|---|---|"] + best_rows)

# ---- seed spread
def spread(T, fams):
    out = []
    for mode in ("beam", "free"):
        for m, u in T[mode]["info"].items():
            if m.split(" ")[0] in fams:
                for t, v in u.items():
                    x = v.get("seed_s68_all")
                    if x:
                        out.append(((max(x) - min(x)) / (sum(x) / len(x)), m, t))
    return max(out)
sp_kf, sp_a = spread(G, ("b_kf", "b", "c", "d")), spread(G, ("a",))
fxp = [v["fixed_over_float_s68"] for mode in ("beam", "free") for m, u in P[mode]["info"].items() for t, v in u.items() if "fixed_over_float_s68" in v]
fx = [v["fixed_over_float_s68"] for mode in ("beam", "free") for m, u in G[mode]["info"].items() for t, v in u.items() if "fixed_over_float_s68" in v]

# ---- cost table
FIT = {"official KF": "79 (4 par) / 111 (5 par)", "improved KF": "185 to 308"}
cost = {r["model"]: r for r in R["cost_nets"]}
EXTRA = {"b": 52, "c": 91}  # estimate of the KF-side feature extraction (chi2, sigma transform, correlations; residuals for c)
rows = ["| model | nets, 5 parameters [DSP] | extra inputs [DSP] | fit [DSP] | total [DSP] |", "|---|---|---|---|---|"]
for m in NETS:
    r = cost[m]
    fam = m.split(" ")[0]
    if fam == "a":
        fit, lo, hi = "FastFit not counted (0)", 0, 0
    elif fam == "d":
        fit, lo, hi = FIT["official KF"], 111, 111
    else:
        fit, lo, hi = FIT["improved KF"], 185, 308
    ex = r["extra_inputs_dsp"] + EXTRA.get(fam, 0)
    tot = f"{r['nets_total'] + ex + lo}" if lo == hi else f"{r['nets_total'] + ex + lo} to {r['nets_total'] + ex + hi}"
    exs = f"{r['extra_inputs_dsp']}" if fam == "a" else (f"about {EXTRA[fam]} (estimate)" if fam in EXTRA else "0")
    rows.append(f"| {fam_label(m)} | {r['nets_total']} (beam 4 nets {r['nets_beam']}, d0 net {r['net_d0']}) | {exs} | {fit} | {tot} |")
rows += ["| official KF + LUT | 0 | 0 | 79 (4 par) / 111 (5 par) | 79 to 111 |", "| improved KF + LUT | 0 | 0 | 185 to 308 | 185 to 308 |"]
cost_tab = "\n".join(rows)

# ---- ablation
ab_rows = ["| d0 net trained on | net | gun17 d0 1 sigma [um] 2-5 / 30-65 / >=135 GeV | slope of d0 estimate vs true d0 on its own holdout 2-5 / 30-65 / >=135 GeV |", "|---|---|---|---|"]
for k, v in AB.items():
    for m in ("b NN 16x16", "a NN 16x16"):
        r = v[m]
        sg = " / ".join(f"{r['gun17_d0_sigma_um'][b]:.0f}" for b in ("2-5", "30-65", ">=135"))
        sl = " / ".join("-" if r["own_holdout_slope"][b] is None else f"{r['own_holdout_slope'][b]:.2f}" for b in ("2-5", "30-65", ">=135"))
        ab_rows.append(f"| {k} | {fam_label(m)} | {sg} | {sl} |")
ab_tab = "\n".join(ab_rows)
dh = DH["rows"]
dh_rows = ["| model: d0 1 sigma [um] in pT bins [GeV] | " + " | ".join(next(iter(dh.values())).keys()) + " |", "|---|" + "---|" * 7]
for m in ("official KF", "official KF + LUT", "improved KF", "improved KF + LUT", "a NN 16x16", "d NN 16x16", "b_kf NN 16x16", "b NN 8x8", "b NN 16x16", "c NN 8x8", "c NN 16x16"):
    dh_rows.append(f"| {m} | " + " | ".join(f"{v:.0f}" for v in dh[m].values()) + " |")
dh_tab = "\n".join(dh_rows)

ct = lambda k: S[k]
gen_rows = ["| sample | generator | events | muons generated | muons with a track (prompt or extended) | muons fitted and used | CPU-h | note |", "|---|---|---|---|---|---|---|---|",
            f"| trA + trB | A: 5 mu pairs per event, flat pT 2-30 GeV, |eta| < 2.4, no pileup, seeds 1000-1079; B: 30-200 GeV, seeds 2000-2079 | {ct('trA')['events'] + ct('trB')['events']:,} | {ct('trA')['muons_generated'] + ct('trB')['muons_generated']:,} | 394,875 (genuine prompt track) | 394,678 (355,180 train + 39,498 holdout) | {round(ct('trA')['cpu_h']['total'] + ct('trB')['cpu_h']['total'], 1)} | beam-mode training |",
            f"| dA + dB | same, vertex flat in x, y +-1.4 mm, z +-10 cm | {ct('dA')['events'] + ct('dB')['events']:,} | {ct('dA')['muons_generated'] + ct('dB')['muons_generated']:,} | 98,788 (genuine extended track) | 98,742 | {round(ct('dA')['cpu_h']['total'] + ct('dB')['cpu_h']['total'], 1)} | narrow-box d0 sample (ablation only) |",
            f"| wA + wB | same, vertex flat in x, y +-1.4 cm, z +-10 cm | {ct('wA')['events'] + ct('wB')['events']:,} | {ct('wA')['muons_generated'] + ct('wB')['muons_generated']:,} | 185,855 (genuine extended track) | 185,750 (167,227 train + 18,523 holdout) | {round(ct('wA')['cpu_h']['total'] + ct('wB')['cpu_h']['total'], 1)} | d0 training |",
            "| gun17 | A 2-30 GeV, B 30-200 GeV, no pileup | 4,000 | 40,000 | 39,486 prompt / 39,616 extended (genuine) | 39,486 / 39,616 | - | test (unchanged) |",
            "| PU200 muons (kf-pileup puA + puB) | same pT ranges, PU200 | 4,000 | 40,000 | 39,287 prompt / 39,467 extended (loosely genuine) | 39,265 / 39,445 | - | second test, nothing retrained |"]
gen_tab = "\n".join(gen_rows)

c16 = "Frankenstein c 16x16"
gb = lambda m, ref, mode="beam": wtl(G, mode, m, ref)
pb = lambda m, ref, mode="beam": wtl(P, mode, m, ref)

txt = f"""# Improved KF, old FastFit + NN, or improved KF + correction NN (official L1 stubs, gun17 and PU200)

All numbers come from `results.json` (assembled by `make_report.py` and `build_md.py` from `res_g17.json`, `res_pu.json`, `ablation_d0.json`, `d0_hold.json`, `sample_stats.json`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); pT in % of the true pT, z0 mm, phi mrad, eta 1e-4, d0 um. Regions: barrel |eta| < 0.9, transition 0.9-1.6, endcap >= 1.6. Verdict per cell (parameter, pT bin, region): paired bootstrap over muons (B = 400, kf-holistic `report.py` code unchanged), W = better with 95 % confidence, T = tie, L = worse; cells with fewer than 20 muons count as T. Beam mode (z0, phi, pT, eta) = 112 cells, free mode (d0) = 28 cells. "improved KF" = K4c of `../kf-improve/report.md` (outside-in, Lorentz, bend, scattering process noise, pre-first-stub kink, beam line in beam mode). LUT = median error per (charge sign, |eta| bin 0.2, |c| octile), trained once on the new training sample and frozen (not fitted on any test muon). Nets are in fixed point (18/18/20 bits, as `fpga-config/train.py`).

## 1. Result in short

1. Best is the Frankenstein (improved KF followed by a small correction net), but only by a few percent over the improved KF with its 0-DSP LUT. {c16} vs improved KF + LUT: beam {gb('c NN 16x16', 'improved KF + LUT')}, d0 {gb('c NN 16x16', 'improved KF + LUT', 'free')} (W/T/L, gun17); PU200 frozen beam {pb('c NN 16x16', 'improved KF + LUT')}, d0 {pb('c NN 16x16', 'improved KF + LUT', 'free')}. Never a clear loss in beam mode.
2. The gain is in z0 and eta (3 to 6 % at 10 GeV and above), a little in pT and d0, none in phi (section 4.3).
3. Old method (FastFit on raw stubs + nets, inputs a) is far behind: vs the official KF {gb('a NN 8x8', 'official KF')} (8x8) and {gb('a NN 16x16', 'official KF')} (16x16) in beam mode, vs improved KF + LUT {gb('a NN 16x16', 'improved KF + LUT')}; its d0 is worse than the official KF (1 sigma 556 um vs 471 um at 2-5 GeV, 189 um vs 134 um at >= 135 GeV).
4. A net cannot rebuild the improved KF from the official KF outputs (d): vs improved KF + LUT {gb('d NN 16x16', 'improved KF + LUT')}; it gains only vs the official KF ({gb('d NN 16x16', 'official KF')}, beam), about what the official KF + LUT gains ({gb('official KF + LUT', 'official KF')}).
5. A net on the 5 KF parameters alone is about the LUT (b_kf 16x16 vs improved KF + LUT: gun17 {gb('b_kf NN 16x16', 'improved KF + LUT')}, PU200 {pb('b_kf NN 16x16', 'improved KF + LUT')}, mostly pT and d0); the covariance, chi2, layer pattern (b) and the per-stub residuals (c) carry the extra information.
6. Cost (section 6): nets of b_kf 125 (8x8) to 375 (16x16) DSP, b 360 to 850, c 655 to 1,435, on top of the KF (185 to 308 DSP; the LUT itself is free); the gain they buy over improved KF + LUT is 3 to 6 % in 1 sigma for z0 and eta (c only), at most 4 % in pT (b) and 5 % in d0 (b, c), none in phi.
7. d0 nets must be trained on a wide displaced-vertex sample: trained on prompt muons they give 10 um on gun17 (true d0 is 0), on a +-1.4 mm sample they shrink towards 0 (slope 0.80 at 2-5 GeV, 1 sigma 349 um on gun17 but only the prior), on a +-1.4 cm sample the slope is 0.994 to 0.999 for the KF-based nets and 0.97 to 1.02 for the FastFit nets (section 7). All d0 rows below use the +-1.4 cm sample.
8. The PU200 ordering is the same with nothing retrained (section 5).

## 2. Samples (CMSSW_17_0_0, D121, Phase2C22I13M9, setup of gun17, kf-pileup dump plugin `L1VPU`; no pileup in the new samples)

{gen_tab}

- Time: 70,000 events cost {S['cpu_h_total']} CPU-h ({min(S[k]['cpu_s_per_event'] for k in ('trA','trB','dA','dB','wA','wB'))} to {max(S[k]['cpu_s_per_event'] for k in ('trA','trB','dA','dB','wA','wB'))} CPU-s per event, step 2 with the L1 chains is about 80 %); the prompt + narrow-box samples ran as 200 single-thread jobs on lnx4555 (80 in parallel; launched 03:26, last dump 04:16), the wide sample as 80 jobs (launched 04:46, last dump about 05:11). Disk {S['disk_GB']} GB.
- Muon selection as gun17: signal muon = primary (event 0, bx 0) |pdg| 13, its best-chi2 genuine track per collection (prompt for beam mode, extended for d0); PU200 test uses loosely genuine tracks as kf-pileup.
- Holdout: events with (event number // 7) mod 10 = 0 (10 %), never used for training, used for the net choice. gun17 is the test; the PU200 muons are a second, frozen test.
- Vertex smearing of the displaced samples: `FlatEvtVtxGenerator` replaces the HLLHC smearing (`mkgen.sh`); true d0 sd 0.81 mm (narrow box) and 8.1 mm (wide box).

## 3. What was fitted and trained

- Fits per muon (`feat.py`), all from the official final stub list: FastFit on the raw stub positions (`hits-signal/data.py features`: unweighted algebraic circle fit + z(s) line; per-hit offsets of the first 6 stubs in radial order; 4 inner-hit fits of `fpga-config/classic.py`); improved KF K4c (code of `kf-improve/run_rows.py`; a copy with extra outputs, equal to `kfimp.run_kf` to 1e-9 on 120 tracks); official KF outputs (pT, eta, phi, z0, d0, chi2/dof, number of stubs of the stored track).
- Input sets: a_cl (FastFit 5 + inner-hit fits 4), a_local (FastFit + 24 offset inputs), a_local_cl (33); b_kf (5 KF parameters); b = b_cov (KF params, predicted sigma of the five output parameters, 10 correlations of the perigee state, chi2/ndf of the position and of the bend measurements, number of stubs, 11 layer-pattern bits = 34 inputs); c = b + per-stub residuals to the final KF track (6 stubs x (r, lower-hit residual in 2 directions, bend-hit residual in 2 directions) + 6 masks = 70 inputs); d (official params + chi2/dof + number of stubs = 7).
- Nets (`train_nn.py`, `fpga-config/train.py` protocol): 2 hidden layers 8x8 and 16x16, mean + sigma head, Gaussian NLL, AdamW, OneCycle, batch 512, 200k steps, best-holdout-NLL checkpoint, 3 learning rates (3e-3, 1e-3, 3e-4) x 3 seeds, fixed point. Beam nets 4 parameters x 7 sets x 9 runs x 2 sizes = 504, d0 nets 1 x 7 x 9 x 2 = 126, plus 36 direct-d0 nets; the two ablation d0 sets (prompt, narrow box) added 324 more. Per (parameter, set, size) the run with the lowest holdout NLL is used; for a, the best of its three sets.
- Targets: corrections to the base fit of the set (FastFit, improved KF or official KF) in um (d0, z0), urad (phi), % of pT (pT) and 1e-4 (eta); train.py's direct d0 target is also run for the FastFit sets (`a NN-direct-d0`, no better).
- Differences to train.py: inputs scaled by median / 1.4826 MAD and clipped to +-10 (fixed affine + clip, 0 DSP); training targets clipped at +-15 robust widths; 200k steps (not 300k); stub-level data without displaced copies.

## 4. gun17 (test, no pileup, {G['beam']['n_rows']:,} beam muons, {G['free']['n_rows']:,} free muons)

### 4.1 1 sigma, all |eta|

{sec['1 sigma, all |eta|, gun17 (test, no pileup)']}

### 4.2 W/T/L (all muons), against the official KF and against the improved KF + LUT

{sec['W/T/L, gun17 (test, no pileup)']}

### 4.3 W/T/L per parameter against the improved KF + LUT (28 cells each)

{sec['Per-parameter W/T/L (28 cells each) vs improved KF + LUT, gun17 (test, no pileup)']}

### 4.4 Best per parameter (most W minus L against the improved KF + LUT, ties by fewer DSP)

{best_tab}

- pT: b 16x16 adds up to 3.6 % (2.48 to 2.39 % at >= 135 GeV); z0: c 16x16 3.5 to 6.4 % and eta 3.6 to 4.4 % at >= 10 GeV (the residuals matter, b gives under 4 % in z0, under 3 % in eta); phi: nothing measurable; d0: 4.6 % at 2-5 GeV (387 vs 406 um), at >= 135 GeV the nets scatter between 61 and 71 um (net to net), see section 7.
- Fixed point costs almost nothing: fixed / float 1 sigma ratio of the chosen nets {min(fx):.4f} to {max(fx):.4f} on gun17 and {min(fxp):.4f} to {max(fxp):.4f} on PU200 (`results.json`, `fixed_over_float_s68`). Seed scatter (max - min over 3 seeds)/mean of the overall 1 sigma at the chosen set and learning rate: at most {100 * sp_kf[0]:.1f} % for nets on KF fits ({sp_kf[1]}, {sp_kf[2]}), at most {100 * sp_a[0]:.1f} % for FastFit nets ({sp_a[1]}, {sp_a[2]}) (`seed_s68_all`).

## 5. PU200 muons (frozen: nets, LUT, module table from the no-pileup training; nothing retrained)

### 5.1 1 sigma, all |eta|

{sec['1 sigma, all |eta|, PU200 muons (frozen)']}

### 5.2 W/T/L

{sec['W/T/L, PU200 muons (frozen)']}

### 5.3 W/T/L per parameter against the improved KF + LUT (28 cells each)

{sec['Per-parameter W/T/L (28 cells each) vs improved KF + LUT, PU200 muons (frozen)']}

- Same ordering as gun17. The PU200 test contains the 13 % of tracks with at least one wrong stub (kf-pileup report section 5) that the training never saw; no wrong-stub subset was evaluated separately here.

## 6. Cost (DSP = ceil(multiplies x 22 / 108), `fpga-config/train.py dsp()`; no synthesis)

{cost_tab}

- Net DSP: multiplies = n_in h1 + h1 h2 + 2 h2 per net, five nets (z0, phi, pT, eta in beam mode, d0 in free mode); the chosen input sets are in `results.json` (`info`).
- FastFit itself is not counted in `fpga-config` (0); its extra inputs cost 5 DSP (offsets) + 6 DSP (inner-hit fits). Official KF 79 DSP (4 par) / 111 DSP (5 par) and improved KF 185 DSP (outside-in only, stub list and pT known, K4') to 308 DSP (inside-out with smoother, K4) from `../kf-improve/cost.md`. This study ran an extra K3a filter pass for the pT of the process noise (kf-improve showed a fixed seed pT is equivalent), so the 185 DSP is the cost of the intended build, not of the code run here.
- "Extra inputs" for b and c: chi2 accumulation (about 15 DSP), conversion of the covariance to the output parameters and correlations (about 37 DSP), residuals to the final track for c (about 39 DSP). These are my estimates by multiply count, not in `cost.json`.
- The beam nets use the prompt-collection (4 par) fit and the d0 net the extended-collection (5 par) fit; the totals count one fit engine (official 111 DSP, improved KF 185 to 308 DSP with the beam row switched on or off). Two separate engines would add 79 DSP (official KF).
- Latency, LUT and memory use of the nets, of the scaling stage and of the log transforms are not costed.

## 7. d0: why the wide-vertex sample (prior ablation)

{ab_tab}

- Slope = linear fit of the d0 estimate on the true d0. Prompt muons: the nets learn d0 = 0 (10 um on gun17, impossible for a fit). Box +-1.4 mm: shrinkage to the prior centre (slope 0.80 at 2-5 GeV, 1 sigma 349 um vs 471 um of the KF on gun17, whose true d0 is the prior centre). Box +-1.4 cm: slope 0.994 to 0.999 for b and c, 0.97 to 1.02 for the FastFit nets, no shrinkage; the gun17 d0 1 sigma of b 16x16 is 389 um at 2-5 GeV (improved KF 471 um, improved KF + LUT 406 um).
- Prior-free cross-check: d0 1 sigma [um] on the holdout of the wide displaced sample (true d0 spread over +-2 cm, {DH['n_hold']:,} muons, LUT trained on the wide training sample):

{dh_tab}

- On the displaced holdout the nets are within about 5 % of improved KF + LUT at 2-135 GeV and from 10 % better to 3 % worse at >= 135 GeV, where net to net scatter (61 to 71 um on gun17, 67 to 77 um on the holdout) is as large as the effect. d0 is the weakest claim of this study.

## 8. Checked and not checked

Checked
- Reproduction: official KF 1 sigma equals the kf-holistic / kf-pileup tables (official pT 1.41 % at 2-5 GeV, 4.93 % at >= 135 GeV on gun17; 1.32 % and 5.10 % on PU200); improved KF + LUT agrees within 1 % with kf-holistic final + LUT (pT 1.04 % vs 1.04 % at 2-5 GeV, 2.48 % vs 2.50 % at >= 135 GeV; different LUT training sample); official d0 sign convention checked on displaced muons (official KF d0 1 sigma 555 um at 2-5 GeV on the displaced holdout; a wrong sign would give the 8 mm spread of the true d0).
- The K4c copy with extra outputs equals `kfimp.run_kf` (assert in `feat.py check=True`, 120 gun17 tracks).
- Fixed-point nets equal their float versions to 0.3 % (ratio {min(fx):.4f} to {max(fx):.4f} gun17, {min(fxp):.4f} to {max(fxp):.4f} PU200); 3 seeds x 3 learning rates per net; choice only on the holdout; LUT and nets never see gun17 or PU200 muons.
- Failures: 197 of 394,875 training tracks (0.05 %), 46 of 98,788 narrow-box, 105 of 185,855 wide-box and 22 of 39,287 PU200 prompt tracks were not featurised (unfittable or module missing from the table) and drop out of all rows alike.
- Leak ablation of d0 (section 7), displaced holdout, direct-d0 target.

Not checked
- No synthesis, no latency or LUT numbers; DSP counts are the formula of `train.py dsp()` and kf-improve's multiply counts, the extra inputs of b and c are my estimates.
- Learning rate 3e-3 (edge of the protocol grid) is chosen for most nets; a larger rate or 300k steps (train.py's original) was not tried.
- Only the prompt-trained z0, phi, pT, eta nets: they carry the flat-pT and flat-eta prior of the muon gun (the test samples have the same); other pT spectra were not tested. The beam-line constraint is part of beam mode by definition.
- PU200: pileup library reuse and the 1 GeV TP cut of kf-pileup apply; no pileup in the training set; no fakes or efficiency study; muon gun only (no ttbar).
- FastFit per-hit offsets use the first 6 stubs in radial order (slot = radial order, not detector layer group as in `hits-signal`); the deck's chosen sizes (16x16 for d0, 8x8 for the rest on ff_cl) were not imposed, the holdout chose among a_cl, a_local, a_local_cl.
- Firmware KF, hit removal, ttbar and the 2-10 GeV no-pileup sample of kf-pileup were not repeated; region tables (barrel, transition, endcap) are in `results.json` but not shown here.

## 9. Commands (cluster `claude_autorun/outerML/hls4ml/kalman/kf-nn`, `bash run.sh script.py ...` sets the environment)

```
bash sync.sh                                   # code up;  bash pull.sh   # results down
nohup bash launch_gen.sh 80 &                  # prompt (trA, trB) and narrow-box (dA, dB) samples, resumable
nohup bash launch_wide.sh 80 &                 # wide-box d0 sample (wA, wB)
bash prep_all.sh                               # dump trees -> npz -> fit products (data/f_tr.npz, f_d.npz)
bash run.sh run_feat.py gun17 data/f_gun17.npz colls=0,1
bash run.sh run_feat.py prep data/f_pu.npz kf-pileup/data/puA.npz,puB.npz colls=0,1 genuine=0
bash run.sh build_nn.py test nn_g17_c0.npz data/f_gun17.npz 0   # c1, and nn_pu_c0/1 likewise
bash train_all.sh                              # nets on the narrow-box d0 sample (ablation), beam nets on the prompt sample
bash wide_all.sh                               # wide d0 sample -> nets -> evaluate.py g17 / pu -> ablation_d0.py -> make_report.py
bash run.sh evaluate.py g17 res_g17.json 400 ; bash run.sh evaluate.py pu res_pu.json 400
bash run.sh d0_hold.py ; bash run.sh make_report.py res ; python3 build_md.py
```

Evidence: `results.json`, `res_g17.json`, `res_pu.json`, `fragments.md`, `ablation_d0.json`, `d0_hold.json`, `sample_stats.json`, `kf_nn.png`, `logs/`; per-net files `runs_beam/`, `runs_d0/` (narrow box), `runs_d0w/` (wide box), `runs_d0leak/` stay on the cluster. Nothing in the existing study folders was modified.
"""
(H / "report.md").write_text(txt)
R.pop("best", None)
R["best_per_parameter"] = {p: dict(model=row.split("|")[2].strip(), wtl_gun17=row.split("|")[3].strip(), wtl_pu200=row.split("|")[4].strip()) for p, row in zip(PAR, best_rows)}
R["criterion_best_per_parameter"] = "most W minus L over the 28 cells of the parameter against improved KF + LUT on gun17, ties by fewer net DSP"
json.dump(R, open(H / "results.json", "w"), default=float)
print(len(txt), "chars")
