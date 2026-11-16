"""Scoring harness: variant function -> fit params on train_disp (48k, for the LUT) and the test sets -> errors (evaluate.py definitions) ->
bias LUT (median error per charge x |eta| bin x |c| octile of the training fits, reco-improve evaluate.lut) -> 1 sigma = (P84.13-P15.87)/2.
d0, phi, pT, eta on test_disp; z0 on test_prompt.  Per-track errors are kept for the paired bootstrap."""
import sys
from pathlib import Path
import numpy as np
import engine as E
import evaluate as EV

HERE = Path(__file__).resolve().parent
FC, T, TARGETS = EV.FC, EV.T, EV.TARGETS
_cache = {}


def data(split):
    if split not in _cache:
        Z = dict(np.load(HERE / f"cache_{split}.npz"))
        n = Z["n"]
        Z["valid"] = n[:, None] > np.arange(12)
        Z["W"] = E.whitener(Z["C"]) * Z["valid"][..., None, None]
        _cache[split] = Z
    return _cache[split]


def truth(split):
    if ("t", split) not in _cache:
        d = dict(np.load(FC / "data_reco" / f"{split}.npz"))
        _cache[("t", split)] = d
    return _cache[("t", split)]


def train_meta():
    if "tm" not in _cache:
        rows = data("train_disp")["rows"]
        tr = dict(np.load(FC / "data_reco" / "train_disp.npz"))
        n_tr = len(tr["d0"])
        _cache["tm"] = ({k: v[rows] for k, v in tr.items()}, (rows // (n_tr // T.K_COPIES)) % 2 == 1)
    return _cache["tm"]


def errors(par, ff, d):
    off = E.offsets(par, ff)
    out = np.full((len(par), 1, 18), np.nan)
    out[:, 0, :5], out[:, 0, 5:10] = par, off
    return EV.mu_errors(dict(out=out, V=["v"]), d)["v"]


def score(fn, tr=None, te=None):
    """fn(train, apply) -> perigee p [N,5] (NaN rows = failed); returns dict target -> per-track error after the LUT (test), s68, failures"""
    D = {s: data(s) for s in ("train_disp", "test_disp", "test_prompt")}
    P = {s: fn(D["train_disp"], D[s]) for s in D}
    par = {s: E.to_params(P[s], D[s]["H"], D[s]["valid"]) for s in D}
    trd, mirrored = train_meta()
    E_tr = errors(par["train_disp"], D["train_disp"]["ff"], trd)
    res, err, fails = {}, {}, {}
    for s in ("test_disp", "test_prompt"):
        e = errors(par[s], D[s]["ff"], truth(s))
        fails[s] = int((~np.isfinite(par[s]).all(1)).sum())
        for t in TARGETS:
            if (t == "z0") != (s == "test_prompt"):
                continue
            rows = ~mirrored if t == "z0" else np.ones(len(mirrored), bool)
            m = EV.lut(np.where(rows, E_tr[t], np.nan), par["train_disp"], par[s])
            raw = e[t]
            cor = EV.corrected(raw, m, t)
            err[t] = cor.astype(np.float32)
            res[t] = dict(lut=EV.s68(cor), raw=EV.s68(raw))
    return dict(sigma=res, err=err, failed=fails)
