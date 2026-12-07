import json
G, P = json.load(open("results_boxfast_g17.json")), json.load(open("results_boxfast_pu.json"))
C = json.load(open("cost_boxfast.json"))
PRI = "bf ep/tab/both/lut0.25 it1 + LUT"
KEY = ["official KF", "gigafit + Lorentz + LUT", "improved KF + LUT", "kf-holistic final + test-fitted LUT", "holistic Gaussian (rerun) + LUT", "box sampler eps0.1 + LUT",
       "bf ep/tab/both it1 + LUT", "bf ep/tab/both/lut0.25 it1 + LUT", "bf ep/tab/both/lut0.25 it2 + LUT", "bf ep/tab/both/lut0.25 it3 + LUT", "bf ep/exact/both it1 + LUT", "Cramer-Rao limit (L4m)"]
NAME = {PRI: "**boxfast primary** (ep/tab/both/lut0.25 it1 + LUT)"}
B3 = ("2-5", "10-30", ">=135")


def tab(R, mode, p, regs, rows):
    s = R[mode]["sigma"]
    L = ["| row | " + " | ".join(f"{g} {b}" for g in regs for b in B3) + " |", "|---|" + "---|" * (len(regs) * len(B3))]
    for r in rows:
        if r in s:
            L.append(f"| {NAME.get(r, r)} | " + " | ".join(f"{s[r][f'{p}|{g}|{b}']:.4g}" for g in regs for b in B3) + " |")
    return "\n".join(L)


def wtl(R, mode, rows, refs):
    L = ["| row | " + " | ".join(f"vs {r}" for r in refs) + " |", "|---|" + "---|" * len(refs)]
    for r in rows:
        L.append(f"| {NAME.get(r, r)} | " + " | ".join("{W}/{T}/{L}".format(**R[mode]["wtl"][f"{r} vs {f}"]["count"]) if f"{r} vs {f}" in R[mode]["wtl"] else "-" for f in refs) + " |")
    return "\n".join(L)


REFS = ["improved KF + LUT", "kf-holistic final + test-fitted LUT", "box sampler eps0.1 + LUT"]
WROWS = [PRI, "bf ep/tab/both it1 + LUT", "bf ep/tab/both/lut0.25 it2 + LUT", "bf ep/tab/both/lut0.25 it3 + LUT", "bf ep/tab/ps it1 + LUT", "bf ep/tab/2s it1 + LUT", "bf ep/exact/both it1 + LUT", "bf naive/tab/both it1 + LUT", "bf naive/full/both it1 + LUT"]
wp = G["beam"]["wtl_param"]
pp = lambda ref: " | ".join("{W}/{T}/{L}".format(**wp[f"{PRI} vs {ref}"][q]) for q in ("z0", "phi", "pt", "eta"))
T = open("tables_boxfast.md").read()
d = C["rows"]
txt = f"""# boxfast: a cheap approximation of the box posterior mean (gun17 official stubs)

## Result in short
- It works: one moment-matching step (truncated Gaussian, EP/assumed-density) plus one extra weighted Gauss-Newton step on top of the Gaussian holistic fit recovers essentially the whole z0/eta gain of the box sampler. Primary row (cavity variance from a table, moment table 0.25 x 0.25, 1 iteration, + LUT): z0 1.695 / 1.181 / 1.021 mm (2-5 / 10-30 / >=135 GeV, all |eta|) vs holistic Gaussian + LUT 1.734 / 1.239 / 1.098 mm and box sampler + LUT 1.684 / 1.179 / 1.021 mm; eta 29.32 / 15.97 / 13.64 (1e-4) vs 29.50 / 16.77 / 14.58 and 29.17 / 15.91 / 13.71.
- W/T/L of the primary row (paired bootstrap 95 %, beam 112 cells; d0 28 cells): vs improved KF + LUT 40/72/0 (d0 5/23/0), vs holistic final + test-fitted LUT 45/67/0 (d0 7/21/0), vs the box sampler + LUT 4/106/2 (d0 0/27/1: statistically the same; the two L cells are pT >=135 GeV all |eta| and z0 barrel 10-30 GeV, 1.8 % and 1.1 % worse). PU200 (nothing refitted): vs improved KF + LUT 44/65/3 (d0 5/23/0), vs holistic Gaussian + LUT 46/65/1.
- The key ingredient is the cavity variance of each along-strip coordinate (what the other hits predict). The exact one needs the covariance of all 41 fit parameters (about 7,000 DSP, as in the box experiment). A table of it, indexed by the hit pattern of the track (which module classes are present), pT bin (4) and position in the track, costs no resolution (z0, eta within noise of the exact-covariance row) and 0 DSP.
- Cost (lin.py model as kf-holistic/cost.py): moment step {C['moment_step_dsp_it1']} DSP + one extra Gauss-Newton step {C['gn_step_dsp_12_meas']} DSP on top of the holistic base 758 DSP = {d['tab, 1 iteration(s)']['total_lin_model']} DSP (box sampler: about 11,000 DSP for the sampler alone). With kink priors counted as measurements the same pipeline is {d['tab, 1 iteration(s)']['total_kink_priors_as_meas']} DSP (base 1430). The improved KF + LUT it is compared with costs 185-308 DSP: the correction is not cheap relative to that base; relative to the holistic fit it is +395 DSP (+52 %).
- Not gained: 2-5 GeV (z0 -2.2 %, eta -0.6 % vs Gaussian), and phi, pT unchanged within 1 % (pT >=135 GeV 2.490 -> 2.506 %). Iterations 2 and 3 buy nothing measurable (beam z0 1.695 / 1.697 / 1.697 mm at 2-5 GeV; W/T/L vs improved KF 40/72/0, 41/71/0, 41/71/0). Item 2 (the same correction in Kalman-filter form on the improved KF) was NOT done.

## Method
- Base: kf-holistic final fit exactly as in box/boxlib.py (LM, bend pseudo-hit, Highland kinks, pre-first-stub kink 0.08 x/X0 at 8 cm, beam line 10 um in beam mode). Row 0 of every run is that Gaussian fit; reproduced exactly: max |difference| 0 in all five parameters on 494 (beam) / 495 (free) of the first 500 gun17 muons against both box's row and the stored kf-holistic hol_A_final.npz (repro.txt).
- z_i = whitened along-strip residual of real hit i (unit variance = sigma_v = length/sqrt12, true crossing in |z| <= sqrt3 w, w = 1). Per real hit, from the Gaussian solution: posterior variance p_i = J_i Sigma J_i^T of z_i, cavity (all other information) variance c_i = p_i/(1 - p_i), cavity mean z_c = z_i/(1 - p_i) (first iteration). Truncating N(z_c, c_i) to the box gives mean m_t and variance v_t. EP site: precision lam' = 1/v_t - 1/c_i, site mean s' = (m_t/v_t - z_c/c_i)/lam' (the cavity is not counted twice). Then one weighted Gauss-Newton step with the along rows replaced by sqrt(lam') (z - s') (J of the LM solution, residuals re-evaluated nonlinearly). Iterating: cavity from the current sites, repeat. All 8 variants emit iterations 1-3 from one LM fit.
- Variants (names in the tables, prefix bf): mode ep (as above) or naive (replace the hit's measurement and variance by m_t, v_t: counts the cavity twice); cavity exact (p_i from the 41-parameter covariance), tab (table), full (naive with the full posterior as predictive, the literal reading of the task text); sel both / ps / 2s (which hits are corrected); lut0.25 / lut0.5 = truncated-Gaussian moments from a 2-d table with bilinear interpolation (variables beta = sqrt3 w / sigma_c and e = |z_c|/sigma_c - beta; outputs q = (m_t - h)/sigma_c and rho = c/v_t - 1) instead of the exact function. "+ LUT" in a row name is the usual charge/eta/curvature error-calibration LUT (ES.my_lut, fitted on non-holdout training muons), unrelated to the moment table.
- Cavity table (cavtab_0.json beam, cavtab_1.json free): median c over non-holdout training muons (28,936 beam, 27,201 free), keys pattern|pT bin|position (618 / 537 entries), pattern|position, class|pT bin, class (1010 / 912 entries in all), lookup falls back through the levels. Rms scatter of ln(c/table): 0.56 (pattern|pT|position) vs 0.92 (class only); the resolution result does not need it to be tighter.

## What was tuned on what
- Training holdout only ((evt // 7) % 10 == 0 of trA/trB, 5,966 muons with a fit, beam mode): holdout_tune.txt. ep vs naive (ep better by about 1 % in eta above 10 GeV, z0 equal; larger on the test sample), cavity exact vs table (equal within noise, ~1 %), sel both vs ps vs 2s (both best), iterations 1-3 (no gain), moment table grid 0.25 vs 0.5 (equal), width scale w = 0.9 (5-12 % worse than the Gaussian fit), 1.0, 1.1 (z0 up to 1 % better, eta 2 % worse: not adopted, the physical width is kept). The first holdout run "tune1" had an empty cavity table (c = 1 for every hit): its tab rows are not meaningful and were redone (tune2).
- Declared before the test run: primary row = ep/tab/both/lut0.25 it1 (cheapest variant within noise of the best). Cavity tables from non-holdout training muons; calibration LUT from the 40,000 non-holdout muons per mode (same muons as box); box width scale 1.0.
- gun17 and PU200 each evaluated once with all 8 variants x 3 iterations (the specs of out/bf_test_fin.npz); no gun17 muon was looked at beyond the 500-muon reproduction check of the Gaussian row 0.

## 1 sigma, gun17, beam mode (pT bins in GeV; z0 mm, eta 1e-4)

z0, all |eta|

{tab(G, 'beam', 'z0', ('all',), KEY)}

z0 per region

{tab(G, 'beam', 'z0', ('barrel', 'transition', 'endcap'), KEY)}

eta, all |eta|

{tab(G, 'beam', 'eta', ('all',), KEY)}

eta per region

{tab(G, 'beam', 'eta', ('barrel', 'transition', 'endcap'), KEY)}

pT [% of pT], phi [mrad], d0 [um] (all |eta|): see tables_boxfast.md (2-5 GeV: pT 1.042 -> 1.036 %, phi 1.041 -> 1.038 mrad; >=135 GeV: pT 2.490 -> 2.506 %, phi 0.06644 -> 0.06602 mrad; d0 free mode 10-30 GeV 111.1 -> 109.0 um, >=135 GeV 68.95 -> 67.22 um, 2-5 GeV 403.5 -> 405.3 um, i.e. 2 % better at 10-30 GeV, rest unchanged).

All variants x iterations, with and without the calibration LUT, all five parameters: results_boxfast_g17.json (tables_boxfast.md for z0, eta, pT, phi, d0, PU200).

## W/T/L (paired bootstrap 95 %, B = 400, seed 7; W = row better; beam 112 cells)

{wtl(G, 'beam', WROWS, REFS)}

d0 (free mode, 28 cells)

{wtl(G, 'free', WROWS, REFS)}

Primary row per parameter (28 cells each; z0 / phi / pT / eta): vs improved KF + LUT {pp('improved KF + LUT')}; vs kf-holistic final {pp('kf-holistic final + test-fitted LUT')}; vs box sampler {pp('box sampler eps0.1 + LUT')}.

## PU200 (muons of the harness pu dump, nothing refitted: cavity tables, calibration LUT, module table frozen from the no-pileup training)

z0, all |eta|

{tab(P, 'beam', 'z0', ('all',), [r for r in KEY if r in P['beam']['sigma']])}

eta, all |eta|

{tab(P, 'beam', 'eta', ('all',), [r for r in KEY if r in P['beam']['sigma']])}

W/T/L beam (112 cells) / d0 (28 cells)

{wtl(P, 'beam', WROWS[:1] + ['bf ep/tab/both it1 + LUT', 'bf ep/exact/both it1 + LUT'], ['improved KF + LUT', 'holistic Gaussian (rerun) + LUT'])}

{wtl(P, 'free', WROWS[:1] + ['bf ep/tab/both it1 + LUT', 'bf ep/exact/both it1 + LUT'], ['improved KF + LUT', 'holistic Gaussian (rerun) + LUT'])}

PU200 gain is as large as without pileup (z0 >=135 GeV 1.185 -> 1.103 mm, eta 15.46 -> 14.53). Not compared with the box sampler (never run on PU200). 3 of 112 beam cells are worse than the improved KF + LUT (pT all 10-30 GeV 1.1 %, pT barrel 100-135 GeV 3.7 %, pT transition 10-30 GeV 2.7 %).

## DSP (estimate, multiplications x 22/108 rounded up; lin.py model as kf-holistic/cost.py, item list as kf-improve/cost.py; cost_boxfast.json, cost_bf.py)

| step | multiplications per track | DSP |
|---|---|---|
| Gauss-Newton step of the holistic fit, 12 measurements (150 x 12 + 60) | 1,860 | {C['gn_step_dsp_12_meas']} |
| holistic base, 2 steps (kf-holistic cost.json) | 3,720 | {C['base_2_steps_12_meas']} |
| moment step, iteration 1, 6 real hits x 13 (cavity table + moment table) | 78 | {C['moment_step_dsp_it1']} |
| extra weighted Gauss-Newton step | 1,860 | {C['gn_step_dsp_12_meas']} |
| **boxfast, 1 iteration, total** | 5,658 | **{d['tab, 1 iteration(s)']['total_lin_model']}** |
| boxfast, 2 iterations / 3 iterations | | {d['tab, 2 iteration(s)']['total_lin_model']} / {d['tab, 3 iteration(s)']['total_lin_model']} |
| same, kink priors counted as measurements (23): base / boxfast 1 iteration | | 1430 / {d['tab, 1 iteration(s)']['total_kink_priors_as_meas']} |
| exact cavity variance instead of the table (11,562 + about 23,000 mults) | about 34,600 | about 7,053 more |
| box sampler (box/report.md) | | about 11,000 |
| improved KF + LUT (kf-improve/cost.md) | | 185-308 |

Per real hit (13 mults): z_c = z0 (1 + c) 1; zeta = |z_c| / sigma_c 1; bilinear lookup of q and rho 6 (2 outputs x 3 interpolations); m_t = h + sigma_c q 1; lam' = rho / c 1; lam' s' = (m_t (1 + rho) - z_c) / c 2; row term lam' z0 1. Reciprocals 1/c, 1/sigma_c and beta = sqrt3 w / sigma_c are table entries (0 mults). Later iterations add about 9 mults per hit (p = 1/(1/c + lam), cavity mean from the current site).
Tables (0 DSP): cavity table 1010 keys (beam) / 912 (free), each with c, 1/c, 1/sigma_c, beta; moment table 24 x 57 x 2 = 2,736 entries (0.25 grid) or 12 x 29 x 2 = 696 entries (0.5 grid, equal resolution within noise).
Open: the extra Gauss-Newton step (379 DSP) is 96 % of the increment. If the moment step could sit between the two steps of the base fit (second step with the corrected weights) the increment would be 16 DSP; this is not tested (the emulation starts from the converged LM solution).

## Checked
- Row 0 reproduces kf-holistic final exactly (0 difference, 494 + 495 muons). Test and PU200 on the harness common muons (beam 39,447, free 39,616 gun17; 39,001 / 39,173 PU200), W/T/L with the harness code, box rows re-evaluated from box/out with the same function.
- Holdout tuning and declaration of the primary row before the test run; calibration LUT and cavity tables only on non-holdout training muons.
- Exact vs table cavity: z0/eta equal within noise on the holdout and on gun17 (all |eta| >= 135 GeV z0 1.025 vs 1.019 mm exact vs table).

## Not checked
- Item 2: no Kalman-filter version on the improved KF (kfimp.py works on 2-d projected measurements in a track frame, so the along-strip axis would need to be added; not started). The smoothed covariance of an RTS smoother would give p_i cheaply, untested.
- Fixed Jacobian: iterations reuse the Jacobian of the converged LM solution (residuals re-evaluated exactly); a full re-linearisation per iteration, and a 2-step Gauss-Newton base instead of the converged LM fit, were not tested. DSP numbers are the lin.py model, not a firmware count (division, sqrt-free by construction via the tables; table address computation and sign muxes counted as 0).
- The cavity table for free mode comes from free-mode training muons, but d0 is only a side check. Table indexed by finer pT, eta or tilt not tried. Along error assumed uniform (as in the box experiment; kf-limit measured it 4-12 % below length/sqrt12; w = 1.1 and 0.9 tried on the holdout only).
- The box-sampler comparison on PU200 (never run). Stat. significance of the cells where boxfast is below the L4m limit was not tested. Seeds: the method is deterministic; B = 400 bootstrap, one seed.
- The 2-5 GeV bin shows the smallest gain and the sampler's 3 % there is not fully reached (1.695 vs 1.684 mm); no check of why.

## Files
- Code: bflib.py (fit, moments, moment table, EP step), run_bf.py (runs), mk_cavtab.py (cavity table), eval_bf.py (harness evaluation), make_tables.py, make_report.py, cost_bf.py, repro.py, ana_hold_bf.py, run.sh, chain.sh. Results: results_boxfast_g17.json, results_boxfast_pu.json, tables_boxfast.md, cost_boxfast.json, cavtab_0.json, cavtab_1.json, holdout_tune.txt, repro.txt, logs/.
- Cluster: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/boxfast (out/*.npz: fits per muon; hold, train, test, pu).
"""
open("report.md", "w").write(txt)
