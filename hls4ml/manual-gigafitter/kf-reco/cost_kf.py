"""kf-reco: multiply / DSP count of each filter with kalman/kf-improve/cost.py's counting (copied, since importing cost.py would rewrite its json): every multiply of the
datapath, structural zeros and unit entries of H skipped, division = 4 multiplies, tables / adds / compares = 0, DSP = ceil(mults x 22 / 108).
Per update: two scalar rows (r-phi, z) of an n-parameter state (scalar(); n = 5 free, 4 with d0 = 0), the higher-order residual terms of the official filter, the exact (phi, z) covariance
products (3 + 1) for the improved filter, process noise (14) for the improved filter; NO bend row (no stubs), no pre-kink, no beam row. Hits per track = the test set's mean (5.203).
The 2S-disk shift terms use the stub fraction of gun17 (0.143, kf-improve stubstats.json; the share of 2S-disk hits here was not measured).
Not counted for any row: the FastFit seed (shared with the gigafit); a second linearisation is counted as a second full pass.

Revision 2026-12-02 (verifier): one counting for every row, cost.py's. The filters as run (kfr.lin_improved: dense 2x5 H, correlated 2x2 R) are counted in cost.py's "KF in 3D-hit form":
per hit 37 (position / Jacobian / elimination) + 2 dense scalar updates scalar(5,5) = 165, + 14 process noise (improved only). The gigafit is counted with cost.py's GN counting
(88 per hit, 11 alu per hit, 80 per solve) at the same 5.203 hits, and also with lin.py's counting (150 per hit + 60 per step, the origin of the 392 DSP) at 5.203 hits and at the 6 hits lin.json used.
The official rows (O5, O4) are also given in cost.py's sparse stub form (the official firmware's form, kept from the first version): that form is NOT comparable with the gigafit's dense form."""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NH = 5.203365  # mean hits per track, test sets
F2S = 0.14296111365962103
PER_TRACK_CONST = 5
dsp = lambda m: math.ceil(m * 22 / 108)


def scalar(n, u):
    return n * u + u + 4 + n + u + n + n * (n + 1) // 2


def upd(n, exact_cov=False, pn=False):
    it = scalar(n, 2 if n == 5 else 1) + scalar(n, 1)  # r-phi row, z row
    it += 7 + (4 if n == 5 else 0)  # higher-order residual terms
    it += round(7 * F2S, 2)  # 2S-disk shift terms
    it += 2  # variance terms
    if exact_cov:
        it += 4
    if pn:
        it += 14
    return it


sc = scalar
hit3d = lambda n: 37 + 2 * sc(n, 5 if n == 5 else 4)
R = {}
def row(mults_hit, n_pass, extra=0, nh=NH):
    m = mults_hit * nh * n_pass + extra
    return dict(mults=round(m, 1), dsp=dsp(m))
# filters as run, 3D-hit form
R["O5 (official model, 5 par), 3D-hit form, 2 linearisations"] = dict(per_hit=hit3d(5), **row(hit3d(5), 2, PER_TRACK_CONST))
R["O4 (official model, 4 par), 3D-hit form, 2 linearisations"] = dict(per_hit=hit3d(4), **row(hit3d(4), 2, PER_TRACK_CONST))
R["I1 (improved, 1 linearisation), 3D-hit form"] = dict(per_hit=hit3d(5) + 14, **row(hit3d(5) + 14, 1, PER_TRACK_CONST))
R["I2 (improved, 2 linearisations), 3D-hit form"] = dict(per_hit=hit3d(5) + 14, **row(hit3d(5) + 14, 2, PER_TRACK_CONST))
# gigafit
gn = lambda steps, nh: steps * (nh * 88 + 80) + steps * nh * 11
R["gigafit fit 2 (2 GN steps), cost.py counting (88 + 11 per hit, 80 per solve), 5.203 hits"] = dict(mults=round(gn(2, NH), 1), dsp=dsp(gn(2, NH)))
R["gigafit 1 GN step, cost.py counting, 5.203 hits"] = dict(mults=round(gn(1, NH), 1), dsp=dsp(gn(1, NH)))
lin = lambda steps, nh: steps * (150 * nh + 60)
R["gigafit fit 2 (2 GN steps), lin.py counting (150 per hit, 60 per solve), 5.203 hits"] = dict(mults=round(lin(2, NH), 1), dsp=dsp(lin(2, NH)))
R["gigafit fit 2 (2 GN steps), lin.py counting, 6 hits (lin.json: 392 DSP, the figure in the paper tables)"] = dict(mults=lin(2, 6), dsp=dsp(lin(2, 6)))
R["gigafit 1 GN step, lin.py counting, 5.203 hits"] = dict(mults=round(lin(1, NH), 1), dsp=dsp(lin(1, NH)))
# like for like, filters at 6 hits (lin.py's hit count)
R["I2, 3D-hit form, 6 hits"] = dict(**row(hit3d(5) + 14, 2, PER_TRACK_CONST, 6))
# official rows in cost.py's sparse stub form (the first version's counting, not comparable with the dense forms above)
for name, n in (("O5 sparse stub form, 2 linearisations", 5), ("O4 sparse stub form, 2 linearisations", 4)):
    u = upd(n); m = u * NH * 2 + PER_TRACK_CONST
    R[name] = dict(mults_per_update=u, mults=round(m, 1), dsp=dsp(m))
json.dump(R, open(f"{HERE}/cost_kf.json", "w"), indent=1)
for k, v in R.items():
    print(k, v)
