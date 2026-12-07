"""check of the linearisation: along residuals of the box sampler vs the exact nonlinear ones, and ESS, on a few muons"""
import pickle, sys, numpy as np
import run_box as RB, boxlib as B, common as K, fitlib as FL
from scipy.optimize import least_squares
jobs = RB.jobs_for("test", 40)
bad = []
for j in jobs[:25]:
    S = j["off"][0]["stubs"] if 0 in j["off"] else []
    if len(S) < 3: continue
    H, C, R, *_ = K.assemble(S, RB.T, lorentz=True, bend=True, bend_w=1.0, bend_quant=True, rd=1.0)
    out, chi2, ess = B.fit_all(H, C, R, FL.BS, [dict(w=1.0, eps=0.0)])
    print(f"pt {j['pt']:7.1f} eta {j['eta']:5.2f} nhit {len(H)} ESS {ess[0]:7.1f} gauss z0-z0h {10*(out[0,4]-j['z0h']):6.2f} mm  box {10*(out[1,4]-j['z0h']):6.2f} mm  eta g {1e4*(out[0,1]-j['eta']):6.1f} b {1e4*(out[1,1]-j['eta']):6.1f}")
