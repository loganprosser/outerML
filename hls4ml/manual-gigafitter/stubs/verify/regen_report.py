"""manual-gigafitter/stubs: results_{g17,pu}.json + parity.json + cost_gf.json (+ results_nets_*.json when the nets are evaluated) -> report.md.  Local (stdlib only): python3 make_report.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
PN = dict(d0="d0", z0="z0", phi="phi", pt="pT", eta="eta")
ROWS = ["gigafit, raw stubs", "gigafit + Lorentz", "gigafit + Lorentz + LUT", "official KF", "official KF + LUT", "firmware KF", "improved KF", "improved KF + LUT", "kf-holistic final + LUT",
        "FastFit + net (old method) 16x16", "Frankenstein c 16x16", "Cramer-Rao limit (L4m)"]
DSP = {"gigafit, raw stubs": "265 (lin.py: 392)", "gigafit + Lorentz": "265 (lin.py: 392)", "gigafit + Lorentz + LUT": "265 (lin.py: 392)", "official KF": "79 (4 par) / 111 (5 par)", "official KF + LUT": "79 / 111",
       "firmware KF": "not available", "improved KF": "185 to 308", "improved KF + LUT": "185 to 308", "kf-holistic final + LUT": "683", "FastFit + net (old method) 16x16": "846",
       "Frankenstein c 16x16": "1,711 to 1,834", "Cramer-Rao limit (L4m)": "-"}
R = {t: json.load(open(H / f"results_{t}.json")) for t in ("g17", "pu")}
P = json.load(open(H / "parity.json"))
C = json.load(open(H / "cost_gf.json"))
f = lambda x: "-" if x is None or x != x else f"{x:.4g}"
cnt = lambda c: "{W}/{T}/{L}".format(**c)


def s(t, m, row, p, reg="all", b=None):
    return R[t][m]["sigma"].get(row, {}).get(f"{p}|{reg}|{b}")


def summary(t, rows):
    cols = [(p, b) for p in ("pt", "z0", "phi", "eta", "d0") for b in (BINS[0], BINS[-1])]
    L = ["| model | " + " | ".join(f"{PN[p]} {b} GeV [{UNIT[p]}]" for p, b in cols) + " |", "|---|" + "---|" * len(cols)]
    for nm in rows:
        L.append(f"| {nm} | " + " | ".join(f(s(t, "beam" if p != "d0" else "free", nm, p, "all", b)) for p, b in cols) + " |")
    return "\n".join(L)


def perbin(t, rows):
    L = []
    for p in ("z0", "phi", "pt", "eta", "d0"):
        m = "free" if p == "d0" else "beam"
        L += [f"\n{PN[p]} [{UNIT[p]}], {m} mode, all |eta|\n", "| model | " + " | ".join(f"{b} GeV" for b in BINS) + " |", "|---|" + "---|" * len(BINS)]
        for nm in rows:
            if nm in R[t][m]["sigma"]:
                L.append(f"| {nm} | " + " | ".join(f(s(t, m, nm, p, "all", b)) for b in BINS) + " |")
    return "\n".join(L)


def wtl(t, rows):
    L = ["| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT | DSP |", "|---|---|---|---|---|---|"]
    for nm in rows:
        v = []
        for m in ("beam", "free"):
            for ref in ("official KF", "improved KF + LUT"):
                k = f"{nm} vs {ref}"
                v.append("-" if nm == ref else (cnt(R[t][m]["wtl"][k]["count"]) if k in R[t][m]["wtl"] else "-"))
        L.append(f"| {nm} | " + " | ".join(v) + f" | {DSP[nm]} |")
    return "\n".join(L)


def perpar(t, rows, ref):
    L = [f"| model | z0 | phi | pT | eta | d0 |", "|---|---|---|---|---|---|"]
    for nm in rows:
        k = f"{nm} vs {ref}"
        if nm == ref or k not in R[t]["beam"]["wtl_param"]:
            continue
        v = [cnt(R[t]["beam"]["wtl_param"][k][p]) for p in ("z0", "phi", "pt", "eta")] + [cnt(R[t]["free"]["wtl_param"][k]["d0"]) if k in R[t]["free"]["wtl_param"] else "-"]
        L.append(f"| {nm} | " + " | ".join(v) + " |")
    return "\n".join(L)


def lcells(t, m, row, ref):
    c = R[t][m]["wtl"][f"{row} vs {ref}"]["cells"]
    return ", ".join(f"{k} ({v[1]})" for k, v in c.items() if v[0] == "L")


def par_tab():
    L = ["| mode, quantity | d0 [um] | z0 [mm] | phi [mrad] | pT [% of pT] | eta [1e-4] |", "|---|---|---|---|---|---|"]
    for mode, name in (("g17_0", "beam"), ("g17_1", "free")):
        a, c = P[mode]["A_converged_vs_kfholistic_wfit"], P[mode]["C_2steps_vs_converged"]
        L.append(f"| {name} A: max abs estimate difference, converged torch vs kf-holistic wfit | " + " | ".join(f"{v:.2g}" for v in a["max_abs_estimate_diff"].values()) + " |")
        L.append(f"| {name} A: max difference of the predicted sigma (same units) | " + " | ".join(f"{v:.2g}" for v in a["max_abs_sigma_diff"].values()) + " |")
        L.append(f"| {name} A: max relative difference of the predicted sigma | " + " | ".join(f"{v:.1e}" for v in a["max_rel_sigma_diff"]) + " |")
        L.append(f"| {name} A: max abs estimate difference in reference sigma | " + " | ".join(f"{v:.1e}" for v in a["max_estimate_diff_in_ref_sigma"]) + " |")
        L.append(f"| {name} C: 2 steps vs converged, max relative difference of the predicted sigma | " + " | ".join(f"{v:.1e}" for v in c["max_rel_sigma_diff"]) + " |")
        L.append(f"| {name} C: 2 steps vs converged, p99 / max abs estimate difference in sigma | " + " | ".join(f"{a_:.3f} / {b_:.3f}" for a_, b_ in zip(c["p99_estimate_diff_in_sigma"], c["max_estimate_diff_in_sigma"])) + " |")
        if "B_2steps_vs_lin_py" in P[mode]:
            b = P[mode]["B_2steps_vs_lin_py"]
            L.append(f"| {name} B: 2 steps vs lin.py numpy 'odr 2 steps', max abs perigee difference in sigma (order kappa, phi0, d, z0, tanl) | " + " | ".join(f"{v:.1e}" for v in b["max_diff_in_sigma"]) + " |")
    return "\n".join(L)


g, pu = R["g17"], R["pu"]
nb, nf = g["beam"]["notes"], g["free"]["notes"]
GR = ROWS[:3]
out = f"""# The gigafitter on CMS's official L1 stubs, against the L1 Kalman filters (Study A, 2026-12-02)

Folder: `hls4ml/manual-gigafitter/stubs` (cluster mirror `$O/hls4ml/manual-gigafitter/stubs`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth); d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4.
W/T/L = better / tie / worse in a paired bootstrap 95 % interval (B = {g['B']} resamples, kf-holistic `report.boot` / `verdict` unchanged), cells = parameter x 7 pT bins x 4 |eta| regions (all, barrel, transition, endcap): beam 112 cells, d0 28 cells.

## 1. Result in short (gun17, no pileup)

- Gigafit on stubs (lower-sensor hit, geometric stub errors, no bend, no scattering kinks) + Lorentz + LUT vs official KF: beam {cnt(g['beam']['wtl']['gigafit + Lorentz + LUT vs official KF']['count'])}, d0 {cnt(g['free']['wtl']['gigafit + Lorentz + LUT vs official KF']['count'])}.
- Same row vs improved KF + LUT: beam {cnt(g['beam']['wtl']['gigafit + Lorentz + LUT vs improved KF + LUT']['count'])}, d0 {cnt(g['free']['wtl']['gigafit + Lorentz + LUT vs improved KF + LUT']['count'])}. The improved KF (scattering process noise, bend, pre-first-stub kink) is better in 110 of 112 beam cells and in all 28 d0 cells.
- Where the gigafit loses to the official KF (beam, + Lorentz + LUT): {lcells('g17', 'beam', 'gigafit + Lorentz + LUT', 'official KF')} (cell = parameter|region|pT bin [GeV], ratio of 1 sigma gigafit / official KF in brackets). All at 2-10 GeV, in z0, phi and eta (consistent with scattering, which the gigafit has no term for; not tested by an ablation). pT: no cell worse. d0: no cell worse.
- Lorentz shift (0 DSP) is worth much at high pT: pT >= 135 GeV {f(s('g17','beam','gigafit, raw stubs','pt','all','>=135'))} % raw, {f(s('g17','beam','gigafit + Lorentz','pt','all','>=135'))} % with the shift, {f(s('g17','beam','gigafit + Lorentz + LUT','pt','all','>=135'))} % with the LUT (improved KF + LUT {f(s('g17','beam','improved KF + LUT','pt','all','>=135'))} %, official KF {f(s('g17','beam','official KF','pt','all','>=135'))} %).
- Cost: {C['beam']['dsp_2steps']} DSP for the 2-step gigafit on stubs counted as `kf-improve/cost.py` counts (FastFit seed not counted; lin.py's own model: 392 DSP); improved KF 185 to 308 DSP, official KF 79 / 111 DSP.
- PU200 muons, nothing refitted: gigafit + Lorentz + LUT vs official KF beam {cnt(pu['beam']['wtl']['gigafit + Lorentz + LUT vs official KF']['count'])}, d0 {cnt(pu['free']['wtl']['gigafit + Lorentz + LUT vs official KF']['count'])}; vs improved KF + LUT beam {cnt(pu['beam']['wtl']['gigafit + Lorentz + LUT vs improved KF + LUT']['count'])}, d0 {cnt(pu['free']['wtl']['gigafit + Lorentz + LUT vs improved KF + LUT']['count'])}.
- Neural nets: jobs only (75 runs, `jobs.txt`), smoke test passed (section 7). Net rows are added by `evaluate_nets.py` once `runs/` is filled.

## 2. What was done

| file | does |
|---|---|
| `dump_stubs.py`, `dump_all.sh` | official final stub list of every muon as gigafitter arrays (raw hit `hr`, Lorentz-shifted hit `hl`, error-ellipse axes `U`, variances `lam`, `radl`, mask, truth) -> `data/{{g17_0,g17_1,pu_0,pu_1,tr_0,w_1}}.npz` (cluster) |
| `gfs.py` | imports `../gf.py` and replaces `errors` (kf-holistic conventions, global frame), `normal` (beam line row) and `NS`; `load`, `run_fit`, `plain_n` |
| `run_gigafit.py` | gigafit on all dumps -> `data/rows_*.npz` (cluster); `--ns` writes `ns.json` |
| `parity.py` | parity of the torch fit with kf-holistic `fitlib.wfit` and lin.py on the same stubs -> `parity.json` |
| `cost_gf.py` | multiply / DSP count as `kf-improve/cost.py` -> `cost_gf.json` |
| `evaluate_stubs.py` | 1 sigma tables, W/T/L, limit, other filters' per-muon outputs -> `results_{{g17,pu}}.json`, `tables_{{g17,pu}}.md` (all four eta regions, all bins) |
| `mkjobs.py`, `jobs.txt`, `queue_claim.sh`, `launch.sh`, `train_nets.py` | 75-run net grid (not started), own `claims/` and `runs/` |
| `evaluate_nets.py` | adds the nets to the tables and W/T/L, with DSP |
| `run.sh`, `sync.sh`, `pull.sh`, `make_report.py` | environment, code up, results down, this report |

- Samples (counts equal kf-nn's): gun17 {nb['n_base']:,} beam muons (prompt track) and {nf['n_base']:,} free muons (extended track); trA+trB 394,678 prompt muons ({nb['lut_training_tracks']:,} in the training part, hold = (evt // 7) mod 10 = 0, 39,498 in the holdout); wA+wB 185,750 wide-vertex muons ({nf['lut_training_tracks']:,} in the training part); PU200 muons {pu['beam']['notes']['n_base']:,} beam / {pu['free']['notes']['n_base']:,} free (loosely genuine tracks, as kf-nn).
- Hit = lower-sensor stub position (`common.assemble`, bend = False), covariance = pitch/sqrt12 across the strip, length/sqrt12 along, rotated by the module axes (kf-holistic), + (5 um)^2 floor on the normal (`dump.axes`, as lin.py). Raw = Pin as L1 sees it; Lorentz = Pin + per-module shift of the module table (0 DSP). No bend pseudo-hit, no scattering kinks.
- NS = 6 (largest stub count of every sample, `ns.json`); 4 to 6 stubs per track, mean {C['beam']['mean_stubs']:.2f} (beam) / {C['free']['mean_stubs']:.2f} (free) on gun17.
- Fit = FastFit seed (Kasa circle + z line) + 2 weighted Gauss-Newton steps (`gf.plain`, float64), as `../gf.py`.
- Beam mode (z0, phi, pT, eta cells): the d0 treatment of kf-holistic / kf-nn K4c: the beam line as one more measurement, perigee d = 0 +- 10 um (`fitlib.BS` = 1e-3 cm), added to the normal equations of each Gauss-Newton step (`gfs.normal`). Free mode (d0 cells): no beam line, 5 free parameters, extended-track stubs.
- LUT = kf-nn `lut_err`: median error per (charge sign of c, |eta| bin 0.2, |c| octile) of the fit's own c and eta, from the training part of trA+trB (beam) / wA+wB (d0), frozen, applied to gun17 and PU200 (never fitted on test muons); on top of the Lorentz hits.
- Other rows: official KF, improved KF K4c, FastFit + net 16x16 and Frankenstein c 16x16 from kf-nn (`evaluate.models`, d0 nets from the wide-box runs `runs_d0w`); firmware KF as `kf-limit/report_limit.firmware`; kf-holistic final ("P2 pre-kink 0.08 at 8cm") + parity cross-fitted LUT as kf-limit; Cramer-Rao limit = L4m of `kf-limit/lim_{{A,B}}.npz`, 1 sigma of the Gaussian mixture of the per-muon limits (`mix1s`). Muons matched by (event, pT, eta, phi).
- Common muons: beam {nb['n_common']:,} of {nb['n_base']:,} (the 39 muons without a firmware track drop out, so firmware, limit and all other rows share the same muons), free {nf['n_common']:,} of {nf['n_base']:,} (firmware has no d0). PU200: {pu['beam']['notes']['n_common']:,} beam, {pu['free']['notes']['n_common']:,} free.

## 3. 1 sigma, gun17 (all |eta|)

{summary('g17', ROWS)}

Every pT bin, all |eta| (regions barrel, transition, endcap in `tables_g17.md`):
{perbin('g17', ROWS)}

## 4. W/T/L, gun17

{wtl('g17', [r for r in ROWS if r != 'Cramer-Rao limit (L4m)'])}

- DSP: gigafit rows = 2 Gauss-Newton steps x (hits x 88 + 80) + 2 x hits x 11 multiplies at {C['beam']['mean_stubs']:.2f} hits = {C['beam']['mults_2steps']:.0f} multiplies, ceil(x 22/108) = {C['beam']['dsp_2steps']} DSP (3 steps: {C['beam']['dsp_3steps']}); beam line row adds 1 multiply per step; FastFit seed, Lorentz table and LUT not counted (0). lin.py 'odr 2 steps' on reco hits: 392 DSP (a different, rougher model: 150 multiplies per measurement per step + 60 per solve). Other rows: kf-nn report section 6 and `kf-improve/cost.md`; firmware KF: no number exists.
- Net DSP and totals: `evaluate_nets.py` (DSP = fit + nets).

W/T/L per parameter against improved KF + LUT (28 cells each, gun17):

{perpar('g17', ROWS, 'improved KF + LUT')}

W/T/L per parameter against official KF (28 cells each, gun17):

{perpar('g17', ROWS, 'official KF')}

## 5. PU200 muons (nothing refitted: LUT from the no-pileup training, module table frozen)

{summary('pu', [r for r in ROWS if r not in ('firmware KF', 'kf-holistic final + LUT', 'Cramer-Rao limit (L4m)')])}

{wtl('pu', [r for r in ROWS if r not in ('firmware KF', 'kf-holistic final + LUT', 'Cramer-Rao limit (L4m)')])}

Per parameter vs improved KF + LUT (PU200):

{perpar('pu', [r for r in ROWS if r not in ('firmware KF', 'kf-holistic final + LUT', 'Cramer-Rao limit (L4m)')], 'improved KF + LUT')}

- Every pT bin and region: `tables_pu.md`. Firmware KF, kf-holistic final and the limit exist for gun17 only.

## 6. Parity of the torch gigafit on stubs (first 2,000 tracks of g17_0 and g17_1, raw stub hits)

{par_tab()}

- A: independent reference = kf-holistic `fitlib.wfit` (scipy Levenberg-Marquardt to convergence on the whitened 3D residuals, one arc length per hit, beam line in beam mode), no kinks, no bend. The torch fit run for 12 Gauss-Newton steps agrees to 1e-5 sigma in the estimates and 1.6e-4 (relative) in the predicted sigmas. The remaining difference in the sigma is the finite-difference propagation of `fitlib.sigma` against the analytic one of `gf.sigmas`.
- B: lin.py is the numpy 'odr 2 steps' (no beam row, so free mode only): agreement 3e-5 sigma on 2,000 tracks, 0 failures.
- C: the 2 steps used by the gigafit are not fully converged for a few tracks: the p99 of abs(estimate(2 steps) - estimate(12 steps)) is 0.02 sigma at most, the maximum 0.17 sigma (d0, beam). The rows of the tables use 2 steps.
- D: torch `params(p)` equals `fitlib.params(hits, p)` to 7e-13 (conversion of kappa, tanl, d to c, eta, d0 and the pT / phi / d0 / eta error conventions).

## 7. Neural nets (job list only)

- `jobs.txt`: 75 runs = cfg 2 (NN2), 3 (NN3), 123 (all three) x targets z0, phi, pt, eta (beam mode, trA+trB) and d0 (free mode, wA+wB) x seeds 1 to 5; 16x16, lr 3e-3, 8000 steps, batch 2048 (`gf.py` defaults), base = Lorentz-shifted hits, loss, optimiser, schedule, checkpoint rule as `gf.py`. Format `cfg target hidden seed lr name`, claims in `claims/`, outputs in `runs/NAME.{{json,npz,pt,sc.pt}}`. `launch.sh` (8 workers on the L40, 4 on the L4) was not run.
- Each run also writes its errors on the gun17 test set (`test_e`), the holdout and the PU200 muons (`pu_e`, nothing refitted).
- Smoke test (GPU 0 of lnx4555, `CUDA_VISIBLE_DEVICES=0`, cfg 123, target z0, seed 1, 300 steps, ~1 min of GPU time in all): trains without NaN (0 skipped steps, train loss 0.595 / 0.579 / 0.543 at steps 100 / 200 / 300, hold loss 0.578 / 0.558 / 0.556, hold 1 sigma of z0 1.334 / 1.310 / 1.307 mm). 145 s per 1000 steps (8000 steps = about 19 min) while 24 evaluation processes shared the machine; torch peak GPU memory 1.55 GB allocated / 1.78 GB reserved (nvidia-smi: 2.2 GB for the process). 354,973 training tracks, 39,498 holdout tracks.
- CPU runs of the other code paths (30,000 training tracks, 20 steps each; cfg 3 d0 free mode, cfg 2 pt, cfg 123 d0): all run to the end with 0 skipped steps and finite losses (cfg 2 pt starts at a loss of 9.9 because the plain fit's predicted pT sigma is much smaller than its pT error, an rms pull of about 4: no scattering term; the sigma head learns this).
- After 300 steps the net already moves the gun17 z0 1 sigma over all pT from 1.369 mm (plain gigafit + Lorentz) to 1.311 mm; this is a smoke test, not a result (no learning-rate schedule length, one seed).
- `evaluate_nets.py g17|pu [B]` was tested on the smoke run (partial: only the z0 net, the other parameters keep the gigafit + Lorentz value and are flagged incomplete); the real call is `bash run.sh evaluate_nets.py g17 400; bash run.sh evaluate_nets.py pu 400`. It reports one net = mean over the 5 seeds of the per-seed 1 sigma and W/T/L (min and max in the json), the 5-seed mean prediction (mean of the seeds' errors per muon), W/T/L vs official KF, improved KF + LUT and the gigafit + Lorentz, and DSP = fit (265, or 392 with lin.py) + nets by the `make_table.py nets_dsp` rule (5-seed mean prediction = 5 x nets).

## 8. Checks and their outcome

| check | outcome |
|---|---|
| dump counts equal kf-nn's fitted muons (gun17 39,486 / 39,616; trA+trB 394,678; wA+wB 185,750; PU200 39,265 / 39,445) | all equal |
| every muon of the base set found once in my dump, in kf-holistic and in the limit files (key = event, pT, eta, phi) | 0 missing, 0 duplicate keys (PU200 needs the event number: first attempt without it matched wrong muons, found by 25,270 duplicate keys, fixed and rerun) |
| gigafit non-finite fits | 0 of every set |
| official KF, improved KF + LUT, FastFit + net 1 sigma equal kf-nn report 4.1 (pT 2-5 / >=135 GeV: official {f(s('g17','beam','official KF','pt','all','2-5'))} / {f(s('g17','beam','official KF','pt','all','>=135'))} %, improved KF + LUT {f(s('g17','beam','improved KF + LUT','pt','all','2-5'))} / {f(s('g17','beam','improved KF + LUT','pt','all','>=135'))} %, FastFit + net {f(s('g17','beam','FastFit + net (old method) 16x16','pt','all','2-5'))} / {f(s('g17','beam','FastFit + net (old method) 16x16','pt','all','>=135'))} %) | equal to the 3 digits of the report; kf-holistic final + LUT 1.04 / 2.50 % as kf-limit; limit L4m pT >= 135 GeV 2.486 % (kf-limit 2.49 %) |
| W/T/L of the existing rows against kf-nn report 4.2 / 5.2 | improved KF + LUT vs official 107/5/0 (kf-nn 108/4/0), FastFit + net vs official 9/37/66 (11/33/68), Frankenstein c vs improved KF + LUT 44/68/0 (40/72/0), PU200 105/7/0, 10/40/62, 37/75/0 identical; gun17 differences from the 39 muons dropped for the firmware common set and the bootstrap draws |
| parity of the fit (section 6) | 1e-5 sigma in the estimates, 1.6e-4 relative in predicted sigmas (kf-holistic wfit); 3e-5 sigma (lin.py) |
| LUT and nets never see test muons | LUT trained on the training parts of trA+trB / wA+wB only; PU200 uses the same frozen LUT |
| smoke test of the net training (section 7) | no NaN, 0 skipped steps |

## 9. Not done, and caveats

- Net runs: not started (job list only), so no net rows in the tables above; `evaluate_nets.py` is tested on the smoke run only, not on a full set of 5 seeds x 15 configurations.
- No bend pseudo-hit and no scattering kinks in the gigafit, by the brief; the gap to the improved KF at 2-10 GeV is consistent with missing scattering but no ablation that adds a kink term was run.
- The gigafit uses 2 Gauss-Newton steps from the FastFit seed; a 3-step variant (397 DSP) was counted but not evaluated.
- Firmware KF DSP: no number exists. The bias LUT, module table and Lorentz shifts are costed as 0 DSP (tables), as in kf-improve.
- The kf-holistic final row's LUT is cross-fitted on the kf-holistic muons with a finite fit, not on the common set of this study (differences are in the LUT training only; the 1 sigma agrees with kf-limit).
- Hit errors are the geometric stub errors (the 5 um floor on the normal is a convention of the reco-hit fit); the measured stub errors of kf-limit are not used.
- W/T/L use B = {g['B']} resamples (kf-nn), not the 2,000 of the reco-hit gigafitter study; cells at the 95 % boundary can flip between runs.
- No synthesis, latency or fixed-point study of the gigafit on stubs.
"""
(Path(__file__).resolve().parent / "report_regen.md").write_text(out)
print(len(out), "chars")
