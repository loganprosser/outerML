"""Scores of the hit-model fits (fits_hm/*.npz) with reco-improve/evaluate.py's definitions: 1 sigma = (P84.13 - P15.87)/2 of estimate - truth;
units d0 um, z0 um, phi mrad, pT % (pT_est/pT_true - 1), eta 1e-4.  Groups: all, barrel |eta| < 0.9, pT 0-30,30-65,65-100,100-135,>=135 GeV.
usage: evalhm.py <split> <model> [<model> ...]   (prints a table of the 'R2 chosen' variant, no LUT)"""
import sys
from pathlib import Path
import numpy as np
import hmfit as HF
import evaluate as EV

HERE = HF.HERE
FC = EV.FC
T5 = EV.TARGETS


def load(model, split):
    f = np.load(HERE / "fits_hm" / f"{model}_{split}.npz")
    return dict(out=f["out"], V=list(f["variants"]), rows=f["rows"])


def errors(model, split):
    f = load(model, split)
    d = dict(np.load(FC / "data_reco" / f"{split}.npz"))
    return EV.mu_errors(f, d), d


def table(split, models, var="R2 chosen"):
    rows = {}
    for m in models:
        E, d = errors(m, split)
        reg = EV.regions(d["eta"], d["pt"])
        rows[m] = {t: EV.scores(E[var][t], reg) for t in T5}
    return rows, list(reg)


if __name__ == "__main__":
    split, models = sys.argv[1], sys.argv[2:]
    rows, cols = table(split, models)
    for t in T5:
        print(t, "| " + " | ".join(cols))
        for m in models:
            print(f"  {m:24s}", " ".join(f"{rows[m][t][c]:9.4g}" for c in cols))


def charge_bias(split, model, var="R2 chosen"):
    """median error of d0 [um], phi [mrad], pT [%], eta [1e-4] by charge and |eta| bin (the charge-odd systematics the LUT removes)"""
    E, d = errors(model, split)
    q = np.sign(d["c_t"])
    out = {}
    for lo, hi in ((0, 0.9), (0.9, 1.5), (1.5, 2.4)):
        m = (d["eta"] >= lo) & (d["eta"] < hi)
        out[f"{lo}-{hi}"] = {t: (float(np.median(E[var][t][m & (q > 0)])), float(np.median(E[var][t][m & (q < 0)])), float(EV.s68(E[var][t][m]))) for t in T5}
    return out
