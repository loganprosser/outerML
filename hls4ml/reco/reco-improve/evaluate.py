"""Scores of every fit variant (run_fits.py), as reco-study/analyze.py: 1 sigma resolution (P84.13 - P15.87) / 2 of estimate - truth;
d0, phi, pT, eta on the displaced muon test copies, z0 on the prompt ones; all tracks, barrel (|eta| < 0.9), endcap, 5 true-pT groups.
Units: d0, z0 um; phi mrad; pT: pT_pred / pT_true - 1 in %; eta 1e-4.
  + LUT        : the median error per (charge, |eta| bin of 0.2, |c| octile) of the base fit on 200k muon training rows, subtracted (0 DSP)
  beam if fits : the beam-line fit where it raises chi2 by less than CUT_BEAM, else R2 chosen
  expected     : the 1 sigma resolution if every track's error were Gaussian with the fit's own predicted sigma (one draw per track)
  pull         : error / predicted sigma, its 1 sigma width (1: the fit is as good as the hit errors allow)
  hit pulls    : (cluster - simhit) along each cluster's two measured error axes / their sigma, PS and 2S, barrel and disks
ttbar PU200 (all tracks, pT >= 1.9 GeV, bunch crossing 0): errors against the truth directly; the muon tables applied, and tables
trained on the even events applied to the odd ones. Writes results.json.

Run on lnx4555 from outerML:  ../venv/bin/python hls4ml/reco/reco-improve/evaluate.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FC = HERE.parents[1] / "fpga-config"
sys.path.insert(0, str(FC))
import train as T  # noqa: E402  target(), K_COPIES

s68 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [15.87, 84.13]))[0] / 2) if np.isfinite(e).sum() > 20 else np.nan
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
TARGETS = ("d0", "z0", "phi", "pt", "eta")
SAMPLE = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
CUT_BEAM, BEAM = 9.0, "R2 chosen, beam if it fits"
LUT_BASES = ("R2 first", "R2 oracle", "R2 chosen", BEAM, "FPGA first", "FPGA chosen")
SIG = ("W2 first", "R2 first", "W2 oracle", "R2 oracle", "W2 chosen", "R2 chosen", "R2 chosen + beam")
EPS = (5e-4) ** 2


def load(name):
    f = np.load(HERE / f"fits_{name}.npz")
    V, out = list(f["variants"]), f["out"]
    b, r = V.index("R2 chosen + beam"), V.index("R2 chosen")
    use = out[:, b, 17] < CUT_BEAM
    out = np.concatenate([out, np.where(use[:, None], out[:, b], out[:, r])[:, None]], 1)
    return dict(out=out, V=V + [BEAM], info=f["info"], info_names=list(f["info_names"]), rows=f["rows"], beam_used=use)


def regions(abs_eta, pt):
    g = {"all": np.ones(len(pt), bool), "barrel": abs_eta < 0.9, "endcap": abs_eta >= 0.9}
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        g[f"pT {lo:g}-{hi:g}"] = (pt >= lo) & (pt < hi)
    return g


def mu_errors(f, d):
    """variant -> target -> error (as reco-study: the offsets from FastFit against train.py's targets)"""
    E = {}
    for v, name in enumerate(f["V"]):
        o, E[name] = f["out"][:, v, 5:10], {}
        for i, t in enumerate(TARGETS):
            y = T.target(d, t)
            E[name][t] = 100 * ((1 + y / 100) / (1 + o[:, i] / 100) - 1) if t == "pt" else \
                ((1e4 * d["X"][:, 3] if t == "d0" else 0.0) + o[:, i] - y) * (1e-3 if t == "phi" else 1.0)
    return E


def tt_errors(f, truth):
    E = {}
    for v, name in enumerate(f["V"]):
        p = f["out"][:, v, :5]
        E[name] = dict(d0=1e4 * (p[:, 3] - truth[:, 3]), z0=1e4 * (p[:, 4] - truth[:, 4]), phi=1e3 * wrap(p[:, 2] - truth[:, 2]),
                       pt=100 * (np.abs(truth[:, 0] / p[:, 0]) - 1), eta=1e4 * (p[:, 1] - truth[:, 1]))
    return E


def lut(e_tr, p_tr, p_te):
    """median error per (charge, |eta| bin, |c| octile) of the training rows -> per test row (as reco-study/analyze.lut)"""
    ok = np.isfinite(e_tr) & np.isfinite(p_tr).all(1)
    edges = np.quantile(np.abs(p_tr[ok, 0]), np.linspace(0, 1, 9)[1:-1])
    key = lambda p: (np.nan_to_num(p[:, 0]) > 0) * 1000 + np.minimum(np.nan_to_num(np.abs(p[:, 1])) // 0.2, 13).astype(int) * 10 + \
        np.searchsorted(edges, np.nan_to_num(np.abs(p[:, 0])))
    k, y = key(p_tr[ok]), e_tr[ok]
    m = {u: float(np.median(y[k == u])) for u in np.unique(k)}
    return np.array([m.get(u, 0.0) for u in key(p_te)])


def corrected(e, m, t):
    return 100 * ((1 + e / 100) / (1 + m / 100) - 1) if t == "pt" else e - m


def scores(e, reg):
    return {k: s68(e[m]) for k, m in reg.items()}


def add_luts(E, f, E_tr, f_tr, mirrored):
    """E[base + ' + LUT'] from the muon training rows"""
    for base in LUT_BASES:
        v, vt = f["V"].index(base), f_tr["V"].index(base)
        E[f"{base} + LUT"] = {}
        for t in TARGETS:
            rows = ~mirrored if t == "z0" else np.ones(len(mirrored), bool)  # as reco-study: un-mirrored rows for z0
            m = lut(np.where(rows, E_tr[base][t], np.nan), f_tr["out"][:, vt, :5], f["out"][:, v, :5])
            E[f"{base} + LUT"][t] = corrected(E[base][t], m, t)


def floor(E, f, reg, rng):
    """pull widths and the expected resolution from the predicted sigma"""
    out = {}
    for name in SIG:
        sig = f["out"][:, f["V"].index(name), 10:15]
        out[name] = {}
        for i, t in enumerate(TARGETS):
            e, s = E[name][t], sig[:, i]
            draw = rng.normal(size=len(s)) * s
            out[name][t] = {k: dict(pull=s68(e[m] / s[m]), expected=s68(draw[m]), observed=s68(e[m])) for k, m in reg.items()}
    return out


def hit_pulls(H, oracle=False):
    """(cluster - simhit) / sigma along the two measured axes; PS / 2S by the long axis (> 5 mm: 2S), barrel |z| < 120 cm"""
    out = {}
    for s, sensor in enumerate(("lower", "upper")):
        P, C, S, n = H["cand"][:, s], H["cov"][:, s], H["sim"][:, s], H["ncand"][:, s]
        ok = ~np.isnan(P[:, :, 0, 0]) & ~np.isnan(S[:, :, 0])
        P, C, S, n = P[ok], C[ok], S[ok], n[ok]  # [hits, K, ...]
        cov = np.stack([np.stack([C[..., 0], C[..., 1], C[..., 5]], -1), np.stack([C[..., 1], C[..., 2], C[..., 4]], -1),
                        np.stack([C[..., 5], C[..., 4], C[..., 3]], -1)], -2) + EPS * np.eye(3)
        cov[np.isnan(P[..., 0])] = np.eye(3)  # padding
        r = P - S[:, None]
        if oracle:  # the cluster nearest the simhit in its own error metric
            d2 = np.einsum("hki,hkij,hkj->hk", np.nan_to_num(r), np.linalg.inv(cov), np.nan_to_num(r))
            j = np.nanargmin(np.where(np.isnan(P[..., 0]), np.inf, d2), 1)
        else:
            j = np.zeros(len(P), int)
        k = np.arange(len(P))
        lam, U = np.linalg.eigh(cov[k, j])
        pull = np.einsum("hij,hi->hj", U, r[k, j]) / np.sqrt(lam)  # along the eigen axes, smallest first
        ps, barrel = np.sqrt(lam[:, 2]) < 0.5, np.abs(S[:, 2]) < 120
        for lab, m in (("PS barrel", ps & barrel), ("PS disk", ps & ~barrel), ("2S barrel", ~ps & barrel), ("2S disk", ~ps & ~barrel)):
            if m.sum() < 50:
                continue
            out[f"{sensor} {lab}"] = dict(hits=int(m.sum()), multi=float(np.mean(n[m] > 1)),
                                          precise=dict(s68=s68(pull[m, 1]), rms=float(np.std(pull[m, 1])), out5=float(np.mean(np.abs(pull[m, 1]) > 5))),
                                          coarse=dict(s68=s68(pull[m, 2]), rms=float(np.std(pull[m, 2])), out5=float(np.mean(np.abs(pull[m, 2]) > 5))))
    return out


def info(g):
    """per-track counts: mean and fraction of tracks with any; how often the beam-line fit is used"""
    return {n: dict(mean=float(np.mean(g["info"][:, i])), any=float(np.mean(g["info"][:, i] > 0))) for i, n in enumerate(g["info_names"])} | \
        {"beam used": float(np.mean(g["beam_used"]))}


def main():
    rng = np.random.default_rng(0)
    res = dict(mu={}, floor={}, info={})
    f = {k: load(k) for k in ("test_prompt", "test_disp", "train")}
    dd = {k: dict(np.load(FC / "data_reco" / f"{k}.npz")) for k in ("test_prompt", "test_disp")}
    tr = dict(np.load(FC / "data_reco" / "train_disp.npz"))
    n_tr = len(tr["d0"])
    tr = {k: v[f["train"]["rows"]] for k, v in tr.items()}
    mirrored = (f["train"]["rows"] // (n_tr // T.K_COPIES)) % 2 == 1
    E_tr = mu_errors(f["train"], tr)
    for k in ("test_prompt", "test_disp"):
        d, g = dd[k], f[k]
        dev = np.abs(g["out"][:, 0, [0, 1, 3, 4]] - d["X"][:, [0, 1, 3, 4]]).max(0)
        print(f"{k}: FastFit here vs the dataset, max |diff| c, eta, d0, z0: {dev}", flush=True)
        E = mu_errors(g, d)
        add_luts(E, g, E_tr, f["train"], mirrored)
        reg = regions(d["eta"], d["pt"])
        res["mu"][k] = {v: {t: scores(e[t], reg) for t in TARGETS} for v, e in E.items()}
        res["floor"][k] = floor(E, g, reg, rng)
        res["info"][k] = info(g)
    Hm = dict(np.load(HERE / "hits_mu.npz"))
    res["hits_mu"] = dict(first=hit_pulls(Hm), oracle=hit_pulls(Hm, oracle=True))
    # ttbar
    Ht = dict(np.load(HERE / "hits_tt.npz"))
    g = load("tt")
    truth, pt, pdg, ev = (Ht[k][g["rows"]] for k in ("truth", "pt", "pdg", "event"))
    E = tt_errors(g, truth)
    for base in LUT_BASES:  # tables from the muon training rows, and from the even ttbar events applied to the odd ones
        v, vt = g["V"].index(base), f["train"]["V"].index(base)
        E[f"{base} + muon LUT"], E[f"{base} + ttbar LUT"] = {}, {}
        for t in TARGETS:
            rows = ~mirrored if t == "z0" else np.ones(len(mirrored), bool)
            m = lut(np.where(rows, E_tr[base][t], np.nan), f["train"]["out"][:, vt, :5], g["out"][:, v, :5])
            E[f"{base} + muon LUT"][t] = corrected(E[base][t], m, t)
            even = ev % 2 == 0
            m = lut(np.where(even, E[base][t], np.nan), g["out"][:, v, :5], g["out"][:, v, :5])
            E[f"{base} + ttbar LUT"][t] = np.where(even, np.nan, corrected(E[base][t], m, t))
    reg = regions(np.abs(truth[:, 1]), pt)
    a = np.abs(pdg)
    reg |= {"muons": a == 13, "pions": a == 211, "kaons": a == 321, "protons": a == 2212, "electrons": a == 11,
            "prompt (|d0| < 100 um)": np.abs(truth[:, 3]) < 0.01, "no merged cluster": g["info"][:, 2] == 0,
            "a merged cluster": g["info"][:, 2] > 0}
    res["tt"] = {v: {t: scores(e[t], reg) for t in TARGETS} for v, e in E.items()}
    res["floor"]["tt"] = floor(E, g, reg, rng)
    res["info"]["tt"] = info(g) | {"tracks": len(truth), "per region": {k: int(m.sum()) for k, m in reg.items()}}
    res["hits_tt"] = dict(first=hit_pulls(Ht), oracle=hit_pulls(Ht, oracle=True))
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    for t in TARGETS:
        r = res["mu"][SAMPLE[t]]
        print(f"{t:4s} ({SAMPLE[t]}): " + " | ".join(f"{v} {r[v][t]['all']:.3g} ({r[v][t]['barrel']:.3g})" for v in r), flush=True)
    for t in TARGETS:
        print(f"tt {t:4s}: " + " | ".join(f"{v} {res['tt'][v][t]['all']:.3g}" for v in res["tt"]), flush=True)


if __name__ == "__main__":
    main()
