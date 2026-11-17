"""Frozen gun17 reference for the generalization test: training data of the bias LUT from ALL gun17 muons (A+B, final row 'P2 pre-kink 0.08 at 8cm' = kf-holistic final pipeline; official KF errors),
saved as gun17_lut.pkl: per mode (0 beam, 1 free): errors/params of ours and of the official KF. The LUT built from it is applied unchanged to new samples (no retraining, no cross-fitting).
Module tables (modtab.pkl), radiation lengths, pre-kink (x/X0 0.08 at 8 cm, disk x1) are code constants of the final pipeline and are unchanged."""
import pickle
from pathlib import Path

import numpy as np

import common as K
import report as R

D, rows = R.load(["final"], "all")
name = "P2 pre-kink 0.08 at 8cm"
names = [k for k in rows if not k.startswith(("nh|", "drop|"))]
out = {}
for mode, c in (("beam", 0), ("free", 1)):
    S = np.isfinite(D[f"off{c}_pt"])
    P = {nm: rows[nm][:, c] for nm in names}
    common = S & np.all([np.isfinite(P[nm]).all(1) for nm in names], axis=0)
    E = R.errs(D, P[name])
    Eo = R.off_err(D, c)
    po = np.stack([np.sign(P[name][:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(len(S)), np.zeros(len(S)), np.zeros(len(S))], 1)
    out[mode] = dict(ours={t: E[t][common] for t in K.PAR}, p_ours=P[name][common], off={t: Eo[t][common] for t in K.PAR}, p_off=po[common], n=int(common.sum()))
    print(mode, "gun17 training muons", int(common.sum()))
pickle.dump(out, open(Path(__file__).resolve().parent / "gun17_lut.pkl", "wb"))
