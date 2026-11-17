"""Honest multiply count of the default KF and the improved KFs (reco-cheapfit method: every multiply of the datapath counted, structural zeros and unit entries of H
skipped, division/reciprocal = 4 multiplies, table lookups, additions, comparisons = 0).  DSP = ceil(multiplies x 22 / 108)  (22 tracks per 108 clocks, 1 multiply per DSP per clock).
Stub statistics from stubstats.json (gun17: 5.74 / 5.75 stubs per track, 14 % of stubs in 2S disks, 29 % tilted barrel).  Writes cost.json and cost.md."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ST = json.load(open(HERE / "stubstats.json"))
dsp = lambda m: math.ceil(m * 22 / 108)


def scalar(n, u):
    """sequential scalar update of an n-parameter state, H row with u non-unit entries:
    w = C h^T (n*u) + S = h w (u) + 1/S (4) + K = w/S (n) + innovation h x (u) + x += K y (n) + C -= K w^T (n(n+1)/2)"""
    return n * u + u + 4 + n + u + n + n * (n + 1) // 2


LINES = {}


def upd(n, bend=False, exact_cov=False, pn=False, ho=True, f2s=0.143):
    """one stub update, items listed"""
    it = {}
    it["phi row (scalar update)"] = scalar(n, 2 if n == 5 else 1)
    it["z row (scalar update)"] = scalar(n, 1)
    if bend:
        it["bend row (scalar update)"] = scalar(n, 1)
        it["bend prediction (-2 r inv2R + phi0 - phi_module, gain)"] = 2
    if ho:
        it["higher-order residual terms (corr, corr^2, corr^3, deltaS, tanl*deltaS)"] = 7 + (4 if n == 5 else 0)
        it["2S-disk shift terms (1/tanL, rShift, 2 products), x fraction of 2S-disk stubs"] = round(7 * f2s, 2)
    it["variance terms (tanl^2 b, tilted scale)"] = 2
    if exact_cov:
        it["exact (phi,z) covariance from module tables: 3 products"] = 4
    if pn:
        it["process noise: theta0^2 (inv2R^2, table), Q_phi 3 entries, Q_theta 3 entries ((1+t^2)^2)"] = 14
    return it


def total(it):
    return sum(it.values())


R = {}
f2s = ST["beam"]["frac_2S_disk"]
nb, nf = ST["beam"]["mean_stubs"], ST["free"]["mean_stubs"]
per_track_const = 5  # sigma_scat^2 from the seed pT (2), output conversions (3)


def entry(name, per_update, n_upd, extra_per_track=0, extra_note="", seq_steps=None, passes=1):
    m = per_update * n_upd * passes + extra_per_track + per_track_const
    return dict(name=name, mults_per_update=per_update, updates_per_track=n_upd, extra_per_track=extra_per_track, mults_per_track=round(m, 1), dsp=dsp(m), note=extra_note, sequential_steps=seq_steps)


# ---- default KF (CMSSW float KF): 4 parameters beam (prompt), 5 parameters free (extended)
d4, d5 = total(upd(4, f2s=f2s)), total(upd(5, f2s=f2s))
R["default KF, 4 par (beam)"] = entry("default KF, 4 par (beam)", d4, nb, seq_steps=nb)
R["default KF, 5 par (free)"] = entry("default KF, 5 par (free)", d5, nf, seq_steps=nf)
R["default KF items 4 par"] = upd(4, f2s=f2s)
R["default KF items 5 par"] = upd(5, f2s=f2s)
# published FPGA state updater, one update per clock: 52 DSP (4 par), 67 DSP (5 par); our rate = 22 tracks x n_upd updates per 108 clocks
for tag, d, n, pub in (("4 par", d4, nb, 52), ("5 par", d5, nf, 67)):
    R[f"calibration {tag}"] = dict(our_mults_per_update=d, published_updater_dsp=pub, ratio_published_over_ours=round(pub / d, 3), updates_per_clock_needed=round(22 * n / 108, 3),
                                   published_scaled_dsp=math.ceil(pub * 22 * n / 108), ours_dsp=R[f"default KF, {tag.split()[0]} par ({'beam' if tag[0]=='4' else 'free'})"]["dsp"])
cal5 = 67 / d5
# ---- improved KFs (sparse FPGA form: phi, z, bend scalar rows with module tables); improvements that need a 5-parameter state use n = 5 in both modes
K0 = dict(beam=entry("K0 exact module covariance (4 par)", total(upd(4, exact_cov=True, f2s=f2s)), nb), free=entry("K0 exact module covariance (5 par)", total(upd(5, exact_cov=True, f2s=f2s)), nf))
K1 = dict(beam=dict(K0["beam"], name="K1 +Lorentz (table add)"), free=dict(K0["free"], name="K1 +Lorentz (table add)"))
K2 = dict(beam=entry("K2 +bend (4 par)", total(upd(4, bend=True, exact_cov=True, f2s=f2s)), nb), free=entry("K2 +bend (5 par)", total(upd(5, bend=True, exact_cov=True, f2s=f2s)), nf))
u5 = total(upd(5, bend=True, exact_cov=True, pn=True, f2s=f2s))
K3a = entry("K3a +process noise, filter only (5 par both modes)", u5, nb)
smoother_step = 80 + 10  # LDL solve 5x5 vs a vector (reco-cheapfit: 80 per solve) + G Sigma G^T y (10)
K3b = entry("K3b +process noise + RTS smoother", u5, nb, extra_per_track=smoother_step * nb, extra_note="RTS: one 5x5 LDL solve + kink algebra per module, stores C_f and Q per module", seq_steps=2 * nb)
K3c = entry("K3c inside-out default KF (stub choice, free anyway) + outside-in refit with process noise", u5, nb, extra_per_track=R["default KF, 4 par (beam)"]["mults_per_track"] - per_track_const, seq_steps=2 * nb)
K3d = entry("K3d outside-in refit only (stub list known, no combinatorics)", u5, nb, seq_steps=nb)
pre_cost = 14 + scalar(5, 0)  # pre-kink Q + beam-line d0 row (h = (0,0,1,0,0): no non-unit entry)
K4b = entry("K4 = K3b + material before first stub + beam row", u5, nb, extra_per_track=smoother_step * nb + pre_cost + smoother_step, seq_steps=2 * nb + 2)
K4d = entry("K4' = outside-in only + pre-kink + beam row", u5, nb, extra_per_track=pre_cost, seq_steps=nb + 1)
R["improved"] = {k: v for k, v in dict(K0=K0, K1=K1, K2=K2, K3a=K3a, K3b=K3b, K3c=K3c, K3d=K3d, K4_rts=K4b, K4_outside_in_only=K4d).items()}
for v in (K3a, K3b, K3c, K3d, K4b, K4d):
    v["dsp_scaled_to_published_updater"] = math.ceil(v["dsp"] * cal5)
# ---- our kf-holistic G pipeline, reco-cheapfit counting (per hit per linearisation: position 5, Jacobian 7, arc-length elimination 25, normal matrix 35, gradient 16 = 88;
# arc-length update 11; 5x5 solve 80); 11.5 measurements (stub hits + bend pseudo-hits), 5.74 modules with one 2-angle kink each
nm_ = 2 * nb
hit, alu, solve = 88, 11, 80
kink_elim = 80  # banded (broken-line) elimination of one module's two kink parameters into the 5x5 system: 2x2 block, Schur updates
gn = lambda steps, kinks: steps * (nm_ * hit + (nb * kink_elim if kinks else 0) + solve) + steps * nm_ * alu
R["holistic"] = {
    "GN without kink priors, 2 steps (W + Lorentz + bend)": dict(mults=gn(2, False), dsp=dsp(gn(2, False))),
    "GN with kink priors (banded), 2 steps": dict(mults=gn(2, True), dsp=dsp(gn(2, True))),
    "GN with kink priors (banded), 3 steps": dict(mults=gn(3, True), dsp=dsp(gn(3, True))),
    "rough lin.py model, kink priors as extra measurements, 2 steps (kf-holistic report)": dict(mults=None, dsp=1430),
    "rough lin.py model, 2 steps, 12 measurements (kf-holistic report)": dict(mults=None, dsp=758),
}
R["holistic"]["GN with kink priors (banded), 2 steps"]["sequential_steps"] = 2 * (1 + 2 * nb)
R["holistic"]["GN with kink priors (banded), 3 steps"]["sequential_steps"] = 3 * (1 + 2 * nb)
# KF + smoother in the same 3D-hit form as the G fit (per hit: position/Jacobian/elimination 37, two dense scalar updates 2 x (n*5+5+4+n+5+n+15 = 64)), one linearisation
hit3d = 37 + 2 * scalar(5, 5)
mod3d = 2 * hit3d + 14 + smoother_step
R["KF + RTS in 3D-hit form (what the python engine does)"] = dict(mults=round(nb * mod3d + 5), dsp=dsp(nb * mod3d + 5), sequential_steps=2 * nb)
json.dump(R, open(HERE / "cost.json", "w"), indent=1)
lines = ["| variant | mults per update | updates per track | mults per track | DSP | sequential steps |", "|---|---|---|---|---|---|"]
for k in ("default KF, 4 par (beam)", "default KF, 5 par (free)"):
    v = R[k]
    lines.append(f"| {k} | {v['mults_per_update']} | {v['updates_per_track']:.2f} | {v['mults_per_track']:.0f} | {v['dsp']} | {v['sequential_steps']:.2f} |")
for k, v in R["improved"].items():
    for m in (("beam", "free") if k in ("K0", "K1", "K2") else (None,)):
        w = v[m] if m else v
        lines.append(f"| {w['name']}{' [' + m + ']' if m else ''} | {w['mults_per_update']} | {w['updates_per_track']:.2f} | {w['mults_per_track']:.0f} | {w['dsp']} | {w['sequential_steps'] if w['sequential_steps'] else '-'} |")
for k, v in R["holistic"].items():
    lines.append(f"| holistic: {k} | - | - | {v['mults'] if v['mults'] else '-'} | {v['dsp']} | {v.get('sequential_steps', '-')} |")
v = R["KF + RTS in 3D-hit form (what the python engine does)"]
lines.append(f"| KF + RTS in 3D-hit form | - | - | {v['mults']} | {v['dsp']} | {v['sequential_steps']:.1f} |")
(HERE / "cost.md").write_text("\n".join(lines))
print("\n".join(lines))
print(json.dumps({k: R[k] for k in R if k.startswith("calibration")}, indent=1))
print("update items 4 par", R["default KF items 4 par"])
