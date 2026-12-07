"""DSP of boxcheap in ONE model: kf-improve/cost.py's every-multiply model (read from kf-improve/cost.json, which cost.py wrote; not re-run: importing it would rewrite files there).
DSP = ceil(mults x 22 / 108); table lookups, additions, comparisons, sign muxes = 0; reciprocal / reciprocal square root = 4 mults.  Real hits per track: 5.74 (kf-improve/stubstats.json, beam).  -> cost_boxcheap.json
Items per real hit are listed below; they are counted conservatively (every product of the datapath, no sharing between items)."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
KI = json.load(open(HERE.parent.parent / "kf-improve" / "cost.json"))
dsp = lambda m: math.ceil(m * 22 / 108)
NB = json.load(open(HERE.parent.parent / "kf-improve" / "stubstats.json"))["beam"]["mean_stubs"]
GN2 = KI["holistic"]["GN with kink priors (banded), 2 steps"]["mults"]  # 3352.3 mults, 683 DSP
GN1 = GN2 / 2
K3a = KI["improved"]["K3a"]["mults_per_track"]
K4p = KI["improved"]["K4_outside_in_only"]["mults_per_track"]
K4r = KI["improved"]["K4_rts"]["mults_per_track"]
K3b = KI["improved"]["K3b"]["mults_per_track"]
out = dict(model="kf-improve/cost.py every-multiply, DSP = ceil(mults x 22/108)", real_hits=NB)

# ---------------- part A: EP moment step per real hit (items as boxfast/cost_bf.py, row weighting counted per element instead of 1)
moment = {"z_c = z (1 + c)": 1, "zeta = |z_c| (1/sigma_c) [1/sigma_c, beta from the cavity table]": 1, "bilinear lookup of q and rho in the moment table (2 outputs x 3 lerps)": 6, "m_t = h + sigma_c q": 1,
          "lam' = rho (1/c)": 1, "lam' s' = (m_t (1 + rho) - z_c) (1/c)": 2}
weight = {"scale the along row of the Jacobian by lam' (5 perigee + 1 arc length + 4 banded kink entries)": 10, "lam' (z - s') in the gradient": 1}
mom, wgt = sum(moment.values()), sum(weight.values())
A = dict(items_moment=moment, items_weighting=weight, mults_per_hit=mom + wgt)
A["moment_dsp_boxfast_count_6_hits_13_mults"] = dsp(13 * 6)
A["ep_increment_mults"] = (mom + wgt) * NB
A["ep_increment_dsp"] = dsp((mom + wgt) * NB)
A["base_2_gn_dsp"] = dsp(GN2)
A["A1_dsp"] = dsp(GN2 + (mom + wgt) * NB)
A["A2_dsp"] = dsp(GN2 + GN1 + (mom + wgt) * NB)
A["boxfast_primary_dsp_this_model"] = dsp(GN2 + GN1 + 13 * 6)
# 'pred' = EP uses z after the plain Gaussian step: plain solve first, weighted system formed and solved again (banded kink elimination 80 x nb, solve 80, normal matrix + gradient of the along rows (35 + 16) x nb)
pred = 80 * NB + 80 + (35 + 16) * NB
A["pred_extra_mults"] = pred
A["A1pred_dsp"] = dsp(GN2 + (mom + wgt) * NB + pred)
A["note"] = "FastFit seed (closed form) not counted for any holistic row (same in 683); table memory 24 x 57 x 2 = 2736 moment entries + cavity table (1010 keys), 0 DSP"
out["A"] = A

# ---------------- part B: Kalman-filter form
K4c = K3a + K4p  # emulated K4c: forward filter K3a gives the pT of the process noise, then the outside-in filter with pre-kink and beam row
hv = 4  # h_v = b Hm (b from a module table, Hm has 4-5 nonzeros)
inv5 = 85  # 5x5 symmetric inverse (LDL ~35 + inverse from the factors ~50)
mv = 25  # dense 5x5 matrix-vector
upd1 = 64  # scalar update of a 5-state, dense h (kfimp cost.py scalar(5, 5))
bi = {
    "h_v = b Hm": hv,
    "invert C_forward, C_outsidein": 2 * inv5,
    "invert the sum (cavity covariance before the module's own measurements)": inv5,
    "x_c = C_c (I_f x_f + I_b x_b)": 3 * mv,
    "module's own measurements without the along term: across update + bend update": 2 * upd1,
    "zeta = b (m - Hm x_c) (2 + 5), var = h_v C_c h_v (25 + 5)": 7 + 30,
    "whitening zc = zeta / sv, c = var / sv^2": 2,
    "1/sigma_c and 1/c from c (rsqrt 4, square 1) + 1/sigma_c products": 9,
    "moment step (zeta..lam' s', as part A without the row weighting)": mom,
    "1/lam' = c (1/rho): 4 + 1; s' = (lam' s') (1/lam'): 1; m' = m - (a sv) s': 2; R' = R + sv^2 (1/lam' - 1) a a^T: 1 + 3 + 3": 15,
}
sc = {"zf, vf, zb, vb scalar predictions (forward + outside-in): h_v x (5) x 2, h_v C h_v (30) x 2, b m (2)": 72, "scalar fusion (1 reciprocal 4, 5 products)": 9, "whitening": 2, "1/sigma_c, 1/c": 9, "moment step": mom, "apply site": 15}
B = dict(K3a_dsp=dsp(K3a), K4prime_outside_in_dsp=dsp(K4p), K4c_two_pass_dsp=dsp(K4c), K4c_two_pass_mults=K4c, K4_rts_dsp=dsp(K4r), improved_KF_range_quoted="185-308 (kf-improve/cost.md: K4' 185, K4 RTS 308)",
         items_5d_own=bi, per_hit_5d_own=sum(bi.values()), items_scalar=sc, per_hit_scalar=sum(sc.values()))
B["inline_5d_own_dsp"] = dsp(K4c + sum(bi.values()) * NB)
B["pass2_5d_own_dsp"] = dsp(K4c + sum(bi.values()) * NB + K4p)
B["inline_scalar_dsp"] = dsp(K4c + sum(sc.values()) * NB)
rt = {"z_post = b (m - Hm x_s) (h_v 4 + 2 + 5), whitening 1": 12, "zc = z (1 + c)": 1, "moment step without zc (cavity c from the table)": mom - 1, "1/lam' etc. + apply site": 15}
B["rts_tab_items"] = rt
B["rts_tab_per_hit"] = sum(rt.values())
B["rts_tab_two_passes_dsp"] = dsp(2 * K4r + sum(rt.values()) * NB)
out["B"] = B
json.dump(out, open(HERE / "cost_boxcheap.json", "w"), indent=1)
print(json.dumps(out, indent=1))
B["rts_oi_B1_dsp"] = dsp(K4r + K4p + sum(rt.values()) * NB)
B["rts_oi_B1_mults"] = K4r + K4p + sum(rt.values()) * NB
json.dump(out, open(HERE / "cost_boxcheap.json", "w"), indent=1)
print("B1 rts+oi", B["rts_oi_B1_dsp"])
