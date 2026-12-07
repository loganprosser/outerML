"""DSP of the boxfast moment step, counted as kf-holistic/cost.py (lin.py model: 150 mults per measurement + 60 per solve per Gauss-Newton step) and kf-improve/cost.py (every datapath
multiply of the new step listed, table lookups / additions / comparisons / sign muxes = 0, reciprocal = 4), DSP = ceil(mults x 22 / 108).  -> cost_boxfast.json"""
import json, math
dsp = lambda m: math.ceil(m * 22 / 108)
GN = lambda nm: 150 * nm + 60
NM, NMK, NREAL = 12, 23, 6  # measurements (6 stubs x (lower hit + bend pseudo-hit)); with kink priors as measurements (kf-holistic cost.json); real hits (stubs_p95 = max = 6; mean 5.75)
item = {
    "z_c = z0 (1 + c)  [first iteration, lam = 1: 1/(1-p) = 1 + c]": 1,
    "zeta = |z_c| * (1/sigma_c)   [1/sigma_c from the cavity table]": 1,
    "e = zeta - beta   [beta = sqrt3 w / sigma_c from the table]": 0,
    "bilinear lookup of q and rho in the moment table (2 outputs x 3 lerps)": 6,
    "m_t = h + sigma_c q  (sign by mux)": 1,
    "lam' = rho * (1/c)  [1/c from the table]": 1,
    "lam' s' = (m_t (1 + rho) - z_c) * (1/c)": 2,
    "lam' z0 (row term of the Gauss-Newton step)": 1,
}
per_hit = sum(item.values())
later = per_hit + 9  # p = 1/(1/c + lam) (4), z_c = c (z/p - lam s) (3 + 1), lam s (1)  -> about 9 more
out = dict(items_per_real_hit=item, mults_per_hit_it1=per_hit, mults_per_hit_later_iteration=later, real_hits=NREAL)
out["moment_step_mults_it1"] = per_hit * NREAL
out["moment_step_dsp_it1"] = dsp(per_hit * NREAL)
out["moment_step_dsp_later_iteration"] = dsp(later * NREAL)
out["gn_step_dsp_12_meas"] = dsp(GN(NM))
out["gn_step_dsp_23_meas_kink_priors_as_measurements"] = dsp(GN(NMK))
out["base_2_steps_12_meas"] = dsp(2 * GN(NM))
out["base_2_steps_23_meas"] = dsp(2 * GN(NMK))
rows = {}
for it in (1, 2, 3):
    m = per_hit * NREAL + (it - 1) * later * NREAL
    rows[f"tab, {it} iteration(s)"] = dict(
        moment_dsp=dsp(m), extra_gn_dsp=it * dsp(GN(NM)) if False else dsp(it * GN(NM)), total_lin_model=dsp(2 * GN(NM) + it * GN(NM) + m),
        total_kink_priors_as_meas=dsp(2 * GN(NMK) + it * GN(NMK) + m))
out["rows"] = rows
out["exact_cavity_extra"] = "p_i = J_i (J^T J)^-1 J_i^T over 41 parameters: 11,562 mults (box/report.md) + inverse about 41^3/3 = 23,000 mults -> about 34,600 mults = 7,053 DSP, on top of the above; not an option"
out["tables"] = "cavity table: see cavtab_*.json entries (c, 1/c, 1/sigma_c, beta per key, 0 DSP); moment table 0.25 x 0.25 grid: 24 x 57 x 2 = 2,736 entries, 0.5 grid: 12 x 29 x 2 = 696 entries"
json.dump(out, open("cost_boxfast.json", "w"), indent=1)
print(json.dumps(out, indent=1))
