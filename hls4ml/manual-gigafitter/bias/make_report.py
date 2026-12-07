"""bias/report.md from bias.json, hyp.json, eloss.json, pt_hi_eta.json (local, numpy-free).  python3 make_report.py"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
B, Hy, EL, HI = (json.load(open(H / f)) for f in ("bias.json", "hyp.json", "eloss.json", "pt_hi_eta.json"))
P = B["params"]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
NM = dict(d0="d0", z0="z0", phi="phi", pt="pT", eta="eta")
DIG = dict(d0=1, z0=3, phi=4, pt=3, eta=2)
f = lambda x, n: "n/a" if x is None else f"{x:.{n}f}"
L = []
w = L.append
EB = ["0-0.3", "0.3-0.6", "0.6-0.9", "0.9-1.2", "1.2-1.6", "1.6-2.0", "2.0-2.4"]

w("# Study D: where the biases NN3 learned come from, and what a fix inside the fit recovers")
w("")
w("Date 2026-12-02. Folder `hls4ml/manual-gigafitter/bias` (cluster mirror `$O/hls4ml/manual-gigafitter/bias`). Numbers: `bias.json` (everything), `hyp.json` (hypotheses a to e), `eloss.json`, `field_table.json`, `pt_hi_eta.json`; plots `plots/profiles.pdf`, `plots/codd.pdf`, `plots/hyp.pdf` (made on the cluster).")
w("")
w("## Verdicts")
w("")
w("| hypothesis | verdict | deciding numbers |")
w("|---|---|---|")
a = Hy["a_field"]; td = a["test_disp"]
w(f"| (a) the real field weakens toward the solenoid ends | **confirmed**, it is the source of the pT over-estimate and of the forward curvature-odd d0 / phi bias | gigafit on SIM hits of the same test_disp tracks: median pT error at |eta| 2.0-2.4 {f(td['pt_median_err_sim_plain'][6],2)} % of pT (reco hits {f(td['pt_median_err_reco_plain'][6],2)}); 1.6-2.0 {f(td['pt_median_err_sim_plain'][5],2)} ({f(td['pt_median_err_reco_plain'][5],2)}); below |eta| 0.6 within +-0.2. Curvature of consecutive sim-hit triples (pT >= 15 GeV): B_eff {f(a['triples_B_eff']['B_eff_T'][0],3)} T at |z| 10 cm, {f(a['triples_B_eff']['B_eff_T'][5],3)} at 115 cm, {f(a['triples_B_eff']['B_eff_T'][9],3)} at 222 cm. Curvature-odd slope at |eta| > 1.6 (sim hits, plain fit): phi {f(td['codd_slope_sim_plain_forward_abseta_gt_1.6']['phi_mrad_per_GeVinv'],2)} mrad per GeV^-1, d0 {f(td['codd_slope_sim_plain_forward_abseta_gt_1.6']['d0_um_per_GeVinv'],0)} um per GeV^-1; at |eta| < 0.6 {f(td['codd_slope_sim_plain_barrel_abseta_lt_0.6']['phi_mrad_per_GeVinv'],2)} and {f(td['codd_slope_sim_plain_barrel_abseta_lt_0.6']['d0_um_per_GeVinv'],0)} (n = 523 tracks, noise about 0.5 mrad). Field fix: pT median error -0.35 to -0.11 % of pT in every |eta| bin, forward phi slope {f(td['codd_slope_reco_fix_forward_abseta_gt_1.6']['phi_mrad_per_GeVinv'],2)} (reco) |")
e0 = EL
w(f"| (b) energy loss | **real but small, not the source**: wrong sign for the pT bias, mostly below about 8 GeV, no 1 sigma effect | simhit_eloss summed over the track (sensors only): median {f(Hy['b_eloss']['simhit_eloss_all_MeV']['median'],2)} MeV. Sim-hit plain fit, |eta| < 0.6: median pT error = {f(e0['plain']['pt_err_a'],3)} + ({f(e0['plain']['pt_err_b_pct_GeV'],2)} +- {f(e0['plain']['pt_err_b_se'],2)}) % GeV / pT, i.e. the fit UNDER-estimates pT ({e0['plain']['pt_median_err_by_bin']['1.9-3']:.2f} % at 1.9-3 GeV, {e0['plain']['pt_median_err_by_bin']['8-14']:.2f} at 8-14 GeV, {e0['plain']['pt_median_err_by_bin']['25-50']:.2f} at 25-50 GeV), implied loss {f(e0['plain']['implied_dE_MeV'],1)} MeV. The observed bias is positive and grows with |eta|. An energy-loss term in the fit (calibrated e0 = {B['field_table']['e0_GeV_per_cm']:.2e} GeV/cm, {1e3*110*B['field_table']['e0_GeV_per_cm']:.1f} MeV over 110 cm) cuts the barrel c^2-odd phi term from {f(e0['fix']['phi_odd_A_B'][1],2)} to {f(e0['fixE']['phi_odd_A_B'][1],2)} mrad per GeV^-2 and d0 from {f(e0['fix']['d0_odd_A_B'][1],0)} to {f(e0['fixE']['d0_odd_A_B'][1],0)} um per GeV^-2; 1 sigma changes by < 0.1 % |")
c = Hy["c_truth"]
w(f"| (c) truth definition / data preparation | **refuted for d0, phi, pT**; **one definition offset found for z0** (no 1 sigma effect) | Mirrored vs unmirrored copy of the same 43,658 training tracks, sim hits, |eta| > 1.6: median pT error {f(c['mirrored_copy_sim_fit_forward']['pt_median_err_abseta_gt_1p6_mirrored'],3)} vs {f(c['mirrored_copy_sim_fit_forward']['pt_median_err_abseta_gt_1p6_not_mirrored'],3)} %, phi slope {f(c['mirrored_copy_sim_fit_forward']['phi_slope_mrad_per_GeVinv_mirrored'],2)} vs {f(c['mirrored_copy_sim_fit_forward']['phi_slope_mrad_per_GeVinv_not_mirrored'],2)} mrad per GeV^-1. test_prompt vs test_disp, sim hits: d0 1 sigma {f(c['displaced_vs_prompt_sim_fit']['test_prompt']['d0_s68_um'],2)} vs {f(c['displaced_vs_prompt_sim_fit']['test_disp']['d0_s68_um'],2)} um, forward phi slope {f(c['displaced_vs_prompt_sim_fit']['test_prompt']['codd_phi_slope_fwd']['phi_mrad_per_GeVinv'],2)} vs {f(c['displaced_vs_prompt_sim_fit']['test_disp']['codd_phi_slope_fwd']['phi_mrad_per_GeVinv'],2)}. sim_pca_dxy vs d0 from the production vertex and momentum direction: median |difference| {f(c['pca_dxy_vs_vertex_d0_um']['median_abs_diff'],2)} um (median |d0| {f(c['pca_dxy_vs_vertex_d0_um']['median_abs_pca_dxy'],1)} um); beam spot at the origin. z0: sim_pca_dz - production-vertex z = {f(c['sim_pca_dz_minus_production_vertex_z_um']['median'],0)} um (constant, robust spread {f(c['sim_pca_dz_minus_production_vertex_z_um']['std_robust'],0)} um), the fit's z0 equals the vertex z (median {f(c['sim_fit_z0_minus_vertex_z_um_test_prompt']['median'],1)} um); median z0 error {f(c['median_z0_error_mm']['sim_fit'],3)} mm (sim hits), {f(c['median_z0_error_mm']['reco_fit'],3)} mm (reco hits) |")
d = Hy["d_hits"]["plain_fit_with_class_median_hit_offset_removed_test_prompt"]
w(f"| (d) hit level (sensor plane, along-strip offset) | **refuted** for pT, d0, phi, eta; z0 median shift reco vs sim not explained | reco-hit and sim-hit fits have the same pT bias (above). Subtracting the per-class median of (reco - sim) across and along the strips (measured on these same tracks, an upper bound) changes 1 sigma by: d0 {f(d['s68_plain'][0],1)} -> {f(d['s68_corrected'][0],1)} um, z0 {f(d['s68_plain'][1],3)} -> {f(d['s68_corrected'][1],3)} mm, phi {f(d['s68_plain'][2],3)} -> {f(d['s68_corrected'][2],3)} mrad, pT {f(d['s68_plain'][3],2)} -> {f(d['s68_corrected'][3],2)} %, eta {f(d['s68_plain'][4],2)} -> {f(d['s68_corrected'][4],2)} e-4 (n = {d['n']}); 1 sigma change phi {100*(d['s68_corrected'][2]/d['s68_plain'][2]-1):+.2f} %, z0 {100*(d['s68_corrected'][1]/d['s68_plain'][1]-1):+.2f} %, d0 {100*(d['s68_corrected'][0]/d['s68_plain'][0]-1):+.2f} %, pT {100*(d['s68_corrected'][3]/d['s68_plain'][3]-1):+.2f} %, eta {100*(d['s68_corrected'][4]/d['s68_plain'][4]-1):+.2f} %; median z0 {f(d['median_plain'][1],3)} -> {f(d['median_corrected'][1],3)} mm (sim hits {f(d['median_sim'][1],3)}) |")
e = Hy["e_outliers"]; s = e["s68_by_subset"]; o = e["oracle_outlier_removal_all_tracks"]
w(f"| (e) eta / z0: outlier hits are wrong clusters, one chi2 removal takes most of NN3's gain | **confirmed**, but not all of it | test_prompt, 12,126 tracks: a hit beyond 3 sigma of its sim hit (across or along the strip) in {100*e['frac_tracks_with_outlier_hit']:.1f} % of tracks ({100*e['frac_tracks_with_a_hit_beyond_5_sigma']:.1f} % beyond 5 sigma, {100*e['frac_tracks_with_a_hit_beyond_10_sigma']:.1f} % beyond 10 sigma; P99.9 of the across-strip pull {f(e['pull_P50_P99_P99.9_of_all_hits_across_along'][0][2],0)}). eta 1 sigma {f(s['tracks_with_outlier_hit']['plain'][4],1)} e-4 on the {s['tracks_with_outlier_hit']['n']} tracks with an outlier vs {f(s['tracks_without_outlier_hit']['plain'][4],1)} without (sim hits on the same outlier tracks {f(s['tracks_with_outlier_hit']['sim_hits'][4],1)}); z0 {f(s['tracks_with_outlier_hit']['plain'][1],2)} vs {f(s['tracks_without_outlier_hit']['plain'][1],2)} mm. The chi2 rule flags {100*e['chi2_rule_flags_tracks_frac']:.1f} % of tracks, the removed hit is an outlier in {100*e['of_flagged_tracks_the_removed_hit_is_an_outlier_frac']:.0f} % of them, and it removes an outlier in {100*e['of_outlier_tracks_chi2_rule_removes_an_outlier_hit_frac']:.0f} % of the outlier tracks. Share of NN3's gain from one removal (half B): eta {100*P['eta']['rows']['removal']['share_of_nn3_gain_halfB']:.0f} %, z0 {100*P['z0']['rows']['removal']['share_of_nn3_gain_halfB']:.0f} % |")
w("")
w("Also tested: the simhit momenta do not exist in the ntuple (`sim_px/py/pz` only at the production vertex; `simhit_*` has x, y, z, eloss, tof), so the local field B = (dphi/ds) pT / (0.3 q) between consecutive simhits could not be formed. The curvature of consecutive sim-hit triples against the true curvature replaces it.")
w("")
w("## What was built")
w("")
w("- Fixed fit (`field.py`, `fixed_fit.py`): same FastFit seed and same 2 weighted Gauss-Newton steps (`gf.seed`, `gf.gn`); each step fits the hits minus the first-order field displacement of the helix it starts from. No parameter is added, no net.")
ft = B["field_table"]
w(f"  - Field model: transverse curvature along the track kappa(s) = kappa0 (1 + beta(|z|)), z = z0 + tanl s, beta = a1 u^2 + a2 u^4 + a3 u^6, u = min(|z|, 270 cm) / 100 cm, a = ({ft['coef'][0]:.5f}, {ft['coef'][1]:.5f}, {ft['coef'][2]:.5f}). B_eff = 3.811 T (1 + beta): {ft['B_eff_T_at_knots'][0]:.3f} T at z = 0, {ft['B_eff_T_at_knots'][5]:.3f} at 100 cm, {ft['B_eff_T_at_knots'][10]:.3f} at 200 cm, {ft['B_eff_T_at_knots'][11]:.3f} at 220 cm (beyond about 225 cm no calibration hits: extrapolation).")
w(f"  - Closed form per hit: displacement kappa0 G n, G = [Gam(z) - Gam(z0) - tanl s F(z0)] / tanl^2, F = int beta dz, Gam = int F dz (two 1D tables); agrees with quadrature to {f(Hy['a_field']['closed_vs_quad_um']['median'],3)} um median, {f(Hy['a_field']['closed_vs_quad_um']['P99'],1)} um P99.")
w(f"  - Calibration: least squares of the sim-hit residuals to the TRUE helix on the first 43,658 train_disp rows (one copy of each training track), pT >= 15 GeV, {ft['calibration']['n_tracks']} tracks, {ft['calibration']['n_hits_used']} hits within the robust cut. 3 coefficients; no test track, no reco hit, no net. On the train tracks the fix gives the same gain as on test (reco pT 1 sigma {3.7913:.3f} -> {3.3691:.3f} % of pT, test_disp {3.7223:.3f} -> {3.2994:.3f}).")
w(f"- Variants: `fix` (both steps), `fix_last` (step 2 only), `fixE` (+ energy-loss term, e0 calibrated the same way on 1.9 <= pT < 12 GeV hits after the field displacement), `fixrm` (fix + lin.py's one-hit removal: largest per-hit chi2 above 11, at least 5 hits, one more step; the field displacement recomputed after the removal).")
dsp = B["dsp"]
w(f"- DSP (multiplication estimates x 22 / 108, not synthesised): plain fit 392; field fix +{dsp['field_fix_two_steps_extra_estimate']} (both steps, 42 multiplications per step) or +{dsp['field_fix_step2_only_extra_estimate']} (step 2 only); one-hit removal +{dsp['one_hit_removal_extra']} (lin.py: 587 vs 392); NN3 16x16 {dsp['nn3_16x16']} ({B['params']['pt']['nn3_mults']['nn3']} multiplications). Fixed fit + removal about {392+dsp['one_hit_removal_extra']+dsp['field_fix_two_steps_extra_estimate']} DSP, plain fit + NN3 {392+dsp['nn3_16x16']}.")
w("- Sim-hit data (`sim_dump.py`): the dump of `dump.py` with SIM hit positions in the same slots, mirrors, displacements and error matrices (same 12,126 / 4,850 / 1,397,056 rows). `extract_truth.py`: per-track simhit eloss, production vertex, vertex momentum (row order checked against `reco_hits.npz` truth: max difference 0).")
w("- `fit_all.py`: plain fit and plain + removal on reco and sim hits for test_prompt, test_disp, hold_disp, train_disp (first 43,658 rows).")
w("")
w("## Comparison on the test tracks")
w("")
w("Same tracks in every row of a table: the 6,063 tracks of held-out half B (all 12,126 in the `all` column). z0 on test_prompt, the others on test_disp (`evaluate.SET`). 1 sigma = (P84.13 - P15.87)/2 of (estimate - truth). Share = (1 sigma plain - 1 sigma row) / (1 sigma plain - 1 sigma NN3) on half B, with the 95 % interval of 1,000 paired bootstrap resamples. W/T/L: cells of 4 |eta| regions x 5 true-pT groups on half B, paired bootstrap 95 % interval of 1 sigma(row) - 1 sigma(plain), 400 resamples (20 cells, so most are ties at 6,063 tracks).")
w("Deviation from the brief: it asks for the same held-out half as each learn_*.json. Only learn_d0.json (rng 11) and learn_phi.json use the half used here (half B = `permutation(rng 11)[6063:]`; plain d0 139.5 um and NN3 123.5 um reproduced); learn_pt (2-fold cross-fit), learn_eta (permutation of the ok tracks) and learn_z0 (split seed 7) use other splits, so the pT, eta and z0 rows are NOT on those files' tracks. Half B is used for all five parameters and the all-track numbers (12,126 tracks, a valid sample because nothing is fitted on test tracks) are shown next to it; the per-parameter learn_* halves were not rebuilt. No LUT, table or parameter is fitted on a test track.")
w("")
for t in ("pt", "phi", "d0", "z0", "eta"):
    r = P[t]["rows"]
    w(f"### {NM[t]} ({UNIT[t]}), {P[t]['dataset']}, n = {P[t]['n_tracks_halfB']} (half B), {P[t]['n_tracks_all']} (all)")
    w("")
    w("| row | 1 sigma half B | 1 sigma all | median half B | share of NN3's gain, half B | share of NN3's gain, all tracks | W/T/L (half B) |")
    w("|---|---|---|---|---|---|---|")
    for k in ("plain", "removal", "lut_eta", "lut_eta_c", "fix", "fix_last", "fixE", "fixrm", "nn3"):
        x = r[k]
        sh = "" if k in ("plain",) else (f"{100*x['share_of_nn3_gain_halfB']:.0f} % [{100*x['share_of_nn3_gain_halfB_ci95'][0]:.0f}, {100*x['share_of_nn3_gain_halfB_ci95'][1]:.0f}]" if k != "nn3" else "100 %")
        sa = "" if k == "plain" else ("100 %" if k == "nn3" else f"{100*x['share_of_nn3_gain_all']:.0f} % [{100*x['share_of_nn3_gain_all_ci95'][0]:.0f}, {100*x['share_of_nn3_gain_all_ci95'][1]:.0f}]")
        wt = "" if x["WTL"] is None else f"{x['WTL']['W']}/{x['WTL']['T']}/{x['WTL']['L']}"
        w(f"| {x['label']} | {f(x['s68_halfB'], DIG[t])} | {f(x['s68_all'], DIG[t])} | {f(x['median_halfB'], DIG[t]+1)} | {sh} | {sa} | {wt} |")
    ss = P[t]["nn3_single_seed_s68_halfB"]
    w("")
    w(f"NN3 single seeds, half B: {', '.join(f(v, DIG[t]) for v in ss)} (the NN3 row is the mean correction of the 5 seeds).")
    w("")

w("### Share of NN3's gain recovered, summary: all 12,126 test tracks (headline) and half B (6,063)")
w("")
w("Nothing is fitted on a test track (LUT, field table and e0 on train tracks, NN3 on train tracks), so all 12,126 are a valid sample; half B is one random half and its shares differ from the all-track shares and from half A by more than the interval in several cells, so the verdicts use the all-track rows.")
w("")
w("All 12,126 test tracks (95 % bootstrap interval, 1,000 resamples):")
w("")
w("| parameter | NN3 gain (1 sigma, unit) | |eta| LUT | field fix | 1 hit removed | field fix + 1 hit removed |")
w("|---|---|---|---|---|---|")
for t in ("pt", "phi", "d0", "z0", "eta"):
    r = P[t]["rows"]
    g = r["plain"]["s68_all"] - r["nn3"]["s68_all"]
    cell = lambda k: f"{100*r[k]['share_of_nn3_gain_all']:.0f} % [{100*r[k]['share_of_nn3_gain_all_ci95'][0]:.0f}, {100*r[k]['share_of_nn3_gain_all_ci95'][1]:.0f}]"
    w(f"| {NM[t]} | {f(g, DIG[t])} {UNIT[t]} | {cell('lut_eta')} | {cell('fix')} | {cell('removal')} | {cell('fixrm')} |")
w("")
w("Half B (6,063 tracks):")
w("")
w("| parameter | NN3 gain (1 sigma, unit) | |eta| LUT | field fix | 1 hit removed | field fix + 1 hit removed |")
w("|---|---|---|---|---|---|")
for t in ("pt", "phi", "d0", "z0", "eta"):
    r = P[t]["rows"]
    g = r["plain"]["s68_halfB"] - r["nn3"]["s68_halfB"]
    cell = lambda k: f"{100*r[k]['share_of_nn3_gain_halfB']:.0f} % [{100*r[k]['share_of_nn3_gain_halfB_ci95'][0]:.0f}, {100*r[k]['share_of_nn3_gain_halfB_ci95'][1]:.0f}]"
    w(f"| {NM[t]} | {f(g, DIG[t])} {UNIT[t]} | {cell('lut_eta')} | {cell('fix')} | {cell('removal')} | {cell('fixrm')} |")
w("")
ra = lambda t, k: P[t]["rows"][k]
pc = lambda t, k, key="share_of_nn3_gain_all": f"{100*ra(t,k)[key]:.0f} %"
ci = lambda t, k, key="share_of_nn3_gain_all_ci95": f"[{100*ra(t,k)[key][0]:.0f}, {100*ra(t,k)[key][1]:.0f}]"
w(f"- Shares above 100 % mean the row has a smaller 1 sigma than NN3. pT: field fix + removal {pc('pt','fixrm')} {ci('pt','fixrm')} (all tracks), {pc('pt','fixrm','share_of_nn3_gain_halfB')} {ci('pt','fixrm','share_of_nn3_gain_halfB_ci95')} (half B): beats NN3 on both. phi: half B {pc('phi','fixrm','share_of_nn3_gain_halfB')} {ci('phi','fixrm','share_of_nn3_gain_halfB_ci95')} contains 100 %, a tie on half B ({f(ra('phi','fixrm')['s68_halfB'],4)} vs NN3 {f(ra('phi','nn3')['s68_halfB'],4)} mrad); on all 12,126 tracks {pc('phi','fixrm')} {ci('phi','fixrm')} excludes 100 % ({100*ra('phi','fixrm')['share_of_nn3_gain_all_frac_resamples_beating_nn3']:.0f} % of resamples below NN3), so phi beats NN3 only with the doubled sample. d0: {pc('d0','fixrm')} {ci('d0','fixrm')}, a tie. z0 and eta: NN3 better ({pc('z0','fixrm')} {ci('z0','fixrm')} and {pc('eta','fixrm')} {ci('eta','fixrm')}).")
w(f"- d0 (all tracks): the field fix alone gives {pc('d0','fix')} {ci('d0','fix')} (half B {pc('d0','fix','share_of_nn3_gain_halfB')} {ci('d0','fix','share_of_nn3_gain_halfB_ci95')}); one removal alone {pc('d0','removal')} {ci('d0','removal')}; both {pc('d0','fixrm')} {ci('d0','fixrm')}.")
w(f"- eta / z0 (all tracks): one chi2 removal takes {pc('eta','removal')} {ci('eta','removal')} (half B {pc('eta','removal','share_of_nn3_gain_halfB')}) of NN3's eta gain and {pc('z0','removal')} {ci('z0','removal')} of z0; the field fix and the |eta| LUT take about 0.")
w("")
w("## Median-bias profiles (half B)")
w("")
w("Median pT error (% of pT) per true |eta| bin:")
w("")
w("| row | " + " | ".join(EB) + " |")
w("|---|" + "---|" * 7)
pr = B["profiles"]["pt"]
w("| n tracks | " + " | ".join(str(n) for n in pr["n"]) + " |")
for k in ("plain", "lut_eta", "fix", "fixrm", "nn3"):
    w(f"| {B['meta']['rows'][k]} | " + " | ".join(f(v, 2) for v in pr[k]["median"]) + " |")
w("")
w("1 sigma of the pT error (% of pT) per true |eta| bin:")
w("")
w("| row | " + " | ".join(EB) + " |")
w("|---|" + "---|" * 7)
for k in ("plain", "lut_eta", "fix", "fixrm", "nn3"):
    w(f"| {B['meta']['rows'][k]} | " + " | ".join(f(v, 2) for v in pr[k]["s68"]) + " |")
w("")
for t, un in (("d0", "um"), ("phi", "mrad")):
    p = B["profiles"][t]["c_forward_abseta_gt_1.6"]
    w(f"Median {NM[t]} error ({un}) per true curvature c (1/GeV), true |eta| > 1.6:")
    w("")
    w("| row | " + " | ".join(f"c {x:+.2f} (n {n})" for x, n in zip(p["c_mean"], p["n"])) + " |")
    w("|---|" + "---|" * len(p["c_mean"]))
    for k in ("plain", "lut_eta_c", "fix", "fixE", "nn3"):
        w(f"| {B['meta']['rows'][k]} | " + " | ".join(f(v, 0 if t == "d0" else 2) for v in p[k]) + " |")
    w("")
for t, un in (("d0", "um"), ("phi", "mrad")):
    cr = B["c_odd_by_eta_region"][t]["regions"]
    w(f"Median {NM[t]} error ({un}) for true c below -0.043 / above +0.043 GeV^-1 by true |eta| region (all valid test_disp tracks; sim = gigafit on sim hits, same tracks):")
    w("")
    w("| row | " + " | ".join(f"{k} (n {v['n_c_below']} / {v['n_c_above']})" for k, v in cr.items()) + " |")
    w("|---|" + "---|" * 4)
    for k in ("plain", "fix", "fixrm", "nn3", "sim_plain", "sim_fix"):
        nm_ = B["meta"]["rows"].get(k, {"sim_plain": "plain fit on sim hits", "sim_fix": "fixed fit on sim hits"}.get(k))
        w(f"| {nm_} | " + " | ".join((f"{f(v[k][0], 0 if t == 'd0' else 2)} / {f(v[k][1], 0 if t == 'd0' else 2)}" if k in v else "n/a") for v in cr.values()) + " |")
    w("")
w("- The curvature-odd d0 / phi bias is present at 0.6 <= |eta| < 1.6 (917 tracks; plain d0 -51 / +39 um, phi +0.24 / -0.20 mrad; sim hits the same sign and size), is removed by the field fix there, and NN3 corrects it; only below |eta| 0.6 is it absent. The field explains the curvature-odd bias in every region outside |eta| < 0.6.")
w("- The residual after the field fix at |c| above 0.2 GeV^-1 (pT below 5 GeV) is consistent with energy loss (see (b): the energy-loss term removes about 45 % of the barrel c^2-odd terms); the forward region was not tested separately.")
w("- Median pT error at 2.0 <= |eta| < 2.4 by TRUE pT (all 12,126 test_disp tracks): plain " + ", ".join(f"{k.split('_')[-1]} GeV: {v['plain']:.2f}" for k, v in HI.items() if k.startswith("true") and v["n"] > 50) + " % of pT; fixed fit " + ", ".join(f"{v['fix']:.2f}" for k, v in HI.items() if k.startswith("true") and v["n"] > 50) + ". By FITTED pT the plain-fit median grows (" + ", ".join(f"{v['plain']:.1f}" for k, v in HI.items() if k.startswith("fitted") and v["n"] > 50) + " % for fitted pT 0-10, 10-30, 30-65 GeV): conditioning on the noisy estimate, not a field effect; the fixed fit leaves " + ", ".join(f"{v['fix']:.1f}" for k, v in HI.items() if k.startswith("fitted") and v["n"] > 50) + " % there, NN3 removes it (plain + NN3 " + ", ".join(f"{v['plain_plus_nn3']:.1f}" for k, v in HI.items() if k.startswith("fitted") and v["n"] > 50) + " %). This is part of the 7 % of NN3's pT gain the field fix does not recover.")
w("")
w("## Revision 2026-12-02 after verification (what was done per problem)")
w("")
w("| problem | severity | outcome |")
w("|---|---|---|")
w("| 1. `sim_dump.py` used the rot of the first SIM hit with phi_t of the first RECO hit | high | real, confirmed (rot sim - reco: median abs 0.094 mrad, max 94 mrad test, 269 mrad train). Fixed: `sim_dump.py` copies rot from the reco rows; `patch_rot.py` patched rot in the four existing sim files (only rot differs; the fixed `sim_dump.py` rerun on both test sets gives arrays identical to the patched files). Rerun: field.py (coefficients and e0), fit_all.py, fixed_fit.py (test, hold, train), hyp.py, eloss.py, pt_hi_eta.py, compare.py, this report, gf_fixed.py --check. Coefficients (-0.01326, 0.00221, -0.00040) -> (-0.01224, 0.00139, -0.00028); sim-hit phi 1 sigma plain 0.383 -> 0.314 mrad (test_disp); the verifier's downstream numbers reproduced (headline 1 sigma moved by 0.2 % or less, e.g. fixed fit pT 3.238 -> 3.241 % of pT on half B). e0 was recalibrated too (5.49e-05 -> 4.19e-05 GeV/cm). |")
w("| 2. headline shares on half B only | medium | real. Half B and all 12,126 test tracks are both reported (per-parameter tables, summary tables); the verdict text uses the all-track shares. Examples: field fix d0 13 % (half B) vs 35 % (all); removal eta 81 % vs 60 %. |")
w("| 3. phi beats NN3 not significant | medium | real for half B (phi 125 % [95, 155] contains 100 %): stated as a tie there. On all 12,126 tracks phi is 118 % [106, 140] and does beat NN3; both are reported, pT beats NN3 on both. |")
w("| 4. curvature-odd bias 'only above |eta| 1.6' | medium | real. The 0.6-1.6 region is now reported (tables above): bias present, removed by the field fix, corrected by NN3; absent only below |eta| 0.6. |")
w("| 5. hit-offset 1 sigma change '< 0.2 %' | medium | real (the '< 0.2 %' was in my summary, not in the report). The (d) row now lists the changes: phi +0.52 %, z0 -0.23 %, others <= 0.25 %; the verdict (refuted as a source) stands. |")
w("| 6. same half for all parameters, not each learn_*.json half | medium | real deviation from the brief, now stated at the top of the comparison section; all-track numbers added. The per-parameter learn_* halves were not rebuilt. |")
w("")
w("## Checks")
w("")
w("| check | outcome |")
w("|---|---|")
w("| my plain-fit errors vs `runs/0_*_s1.npz` test_e, all five parameters | max |difference| / 1 sigma: " + ", ".join(f"{t} {P[t]['parity_plain_vs_run_max_abs_over_s68']:.1e}" for t in ("d0", "z0", "phi", "pt", "eta")) + " (pass) |")
w("| learn_d0.json half: plain 139.5 um, NN3 123.5 um | reproduced on half B: " + f"{P['d0']['rows']['plain']['s68_halfB']:.1f} and {P['d0']['rows']['nn3']['s68_halfB']:.1f} (5 seeds vs 3) (pass) |")
w("| learn_pt.json: a 20-bin |eta| table gets 80 % of NN3's pT gain | mine (table fitted on train): " + f"{100*P['pt']['rows']['lut_eta']['share_of_nn3_gain_halfB']:.0f} % (pass) |")
w("| sim-hit data rows = reco-hit data rows | hit masks identical (assert), truth arrays copied; slot k of `reco_hits.npz` equals the row's hit k (assert per hit) (pass) |")
w("| ntuple track order = `reco_hits.npz` truth | max |difference| of pca_c, dxy, dz = 0 (pass) |")
w("| closed-form field displacement vs quadrature | median 0.009 um, P99 15.3 um; 1 sigma of the two variants differ by < 0.2 % (`fix` vs `quad`, reco test_disp d0 140.54 vs 140.39, pT 3.2994 vs 3.2995) (pass) |")
w("| fix on sim hits of the test tracks | sim-hit gigafit: pT 1.946 -> 1.072 %, d0 53.3 -> 41.0 um; the field fix works on hits without reco noise too (pass) |")
w("| field fix not overfitted | 3 coefficients; train tracks (used for the calibration) pT 3.791 -> 3.369, test 3.722 -> 3.299 (pass) |")
w("| `gf_fixed.py --check` reproduces `fixed_fit.py` | fix: d0 140.5392, z0 1.6465, phi 0.6225, pT 3.2994, eta 21.827; fixrm: 128.3771, 1.5881, 0.5633, 3.0821, 21.2523 (identical to 4 digits, rerun after the rot fix) (pass) |")
w("| `gf_fixed.py` trains | 30 steps of NN3 on the fixed fit with removal, CPU, 4,000-row data (`mk_small.py`): finished, wrote json/npz/pt (pass; not a result) |")
w("| fix + removal first version | a bug (field correction not applied inside the steps, `use` list) gave pT 3.81 %; found by comparing with the removal-only fit, fixed, rerun (the numbers here are from the fixed code) |")
w("")
w("## Not done, and why")
w("")
w("- No network trained on top of the fixed fit (the job list is written, not launched, as instructed): `jobs_fixed.txt`, 60 lines = {fix, fixrm} x ({no net, seed 1} x 5 parameters + NN3 16x16 x 5 seeds x 5 parameters), format of `queue_claim.sh` plus a mode column; runner `queue_claim_fix.sh`, trainer `gf_fixed.py` (imports `gf.py`, replaces `plain` and `frame_res`, same options). It answers what is left for a net after the physics fix; not known.")
w("- No GPU on my side; no fixed-point or firmware synthesis; the DSP numbers are multiplication estimates.")
w("- The field is an effective table in |z| calibrated on sim hits, first order in beta, r dependence ignored (median curvature at fixed |z| differs by 0.1 to 0.2 % between r < 60 and r > 75 cm: 3.780 vs 3.788 T at |z| 80-100 cm). It was not compared with the CMS field map. The extrapolation beyond |z| about 225 cm (hits exist to 270 cm) is not constrained by data.")
w("- Energy loss: one constant e0 (per 3D path length), no |eta| dependence of the material; it recovers about 20 % of the pT 1/pT slope (14.7 to 11.9 MeV implied) and about 45 % of the c^2-odd phi and d0 terms in the barrel. The sensor-only simhit eloss is a lower bound of the real loss. The source of the remaining low-pT odd bias (|c| above 0.2 GeV^-1, 2 % of tracks) is not identified.")
w("- z0: the constant 196 um between sim_pca_dz and the production vertex z is not explained (it is not the beam-spot z, 9e-6 cm). Redefining the truth removes the median offset (median reco z0 error 0.128 -> -0.068 mm) and does not change any 1 sigma. The reco-minus-sim z0 median (-0.066 mm) is not explained by the along-strip hit offsets.")
w("- The LUT rows for z0 are fitted on displaced training tracks, whose z0 truth is not updated by the displacement (z0 is evaluated on test_prompt): the (|eta|, c) LUT is 35 % worse than no LUT there; an artefact of the training set, not a property of the method.")
w("- (d) uses medians of (reco - sim) measured on the test_prompt tracks themselves: an upper bound for a hit calibration, not a calibration. Across-strip stated errors too large by a factor (summary.tex) were not touched: a common factor does not change a weighted fit.")
w("- The pull of a hit uses the stated error; the 3 sigma outlier definition is mine (5 sigma and 10 sigma fractions are in `hyp.json`). Of the 12,126 tracks the 29 whose plain fit is unusable stay in every 1 sigma; no row has a non-finite error.")
w("- NN3 here = mean correction of 5 seeds (learn_* used seeds 1 to 3), so NN3 rows are slightly better than the single nets (NN3 single seeds are listed under each table).")
w("- Not checked: pileup, tracks with fewer than 3 hits, the displaced-track range beyond +-2 mm, the Kalman fit, deck Step 5 nets.")
w("")
w("## Files")
w("")
w("`field.py` (field model, calibration), `fixed_fit.py` (fixed fits), `fit_all.py`, `sim_dump.py`, `extract_truth.py`, `hyp.py`, `eloss.py`, `pt_hi_eta.py`, `compare.py`, `make_report.py`; `gf_fixed.py`, `queue_claim_fix.sh`, `jobs_fixed.txt`, `mk_small.py`; `run.sh`, `sync.sh`, `pull.sh`, `cl.sh` (retrying ssh). Per-track arrays (`data/`) stay on the cluster.")
txt = "\n".join(L) + "\n"
for a_, b_ in (("|eta|", "abs(eta)"), ("|z|", "abs(z)"), ("|c|", "abs(c)"), ("|d0|", "abs(d0)"), ("|difference|", "abs(difference)")):
    txt = txt.replace(a_, b_)
open(H / "report.md", "w").write(txt)
print("report.md", len(L), "lines")
