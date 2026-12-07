"""manual-gigafitter/stubs: multiply count of the gigafit on stubs, counted as kf-improve/cost.py counts its 'holistic' Gauss-Newton rows (constants copied, cost.py writes files when imported):
per hit per linearisation 88 multiplies (position 5, Jacobian 7, arc-length elimination 25, normal matrix 35, gradient 16), arc-length update 11 per hit per step, one 5x5 solve 80 per step;
mults = steps x (n_hits x 88 + 80) + steps x n_hits x 11; DSP = ceil(mults x 22 / 108).  n_hits = mean stubs per track (kf-improve/stubstats.json: 5.74 beam, 5.75 free), lower hit only (no bend pseudo-hit, no kinks).
The beam line row: one diagonal add (constant 1/BS^2) and one gradient term (1 multiply) per step.  The FastFit seed is not counted, as in kf-improve's holistic rows and fpga-config.
lin.py 'odr 2 steps' on the 5.19 reco hits: 392 DSP (reco-study lin.json), for comparison."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ST = json.load(open(HERE.parents[1] / "reco" / "kf-improve" / "stubstats.json")) if (HERE.parents[1] / "reco" / "kf-improve" / "stubstats.json").exists() else None
dsp = lambda m: math.ceil(m * 22 / 108)
HIT, ALU, SOLVE = 88, 11, 80


def gn(n, steps=2, beam=False):
    return steps * (n * HIT + SOLVE + (1 if beam else 0)) + steps * n * ALU


R = {}
if ST:
    for mode, key in (("beam", "beam"), ("free", "free")):
        n = ST[key]["mean_stubs"]
        R[mode] = dict(mean_stubs=n, mults_2steps=gn(n, 2, mode == "beam"), dsp_2steps=dsp(gn(n, 2, mode == "beam")), mults_3steps=gn(n, 3, mode == "beam"), dsp_3steps=dsp(gn(n, 3, mode == "beam")))
R["lin_py_odr_2steps_dsp"] = 392
R["kf_improve_reference_dsp"] = {"improved KF (K4', outside-in only)": 185, "improved KF (K4, with smoother)": 308, "holistic GN with kink priors, 2 steps": 683, "GN without kink priors, 2 steps (W + Lorentz + bend)": 496}
json.dump(R, open(HERE / "cost_gf.json", "w"), indent=1)
print(json.dumps(R, indent=1))
