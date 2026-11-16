"""Tables, bootstrap, LUT and cost from fits_test_{prompt,disp}.npz (written by allfits.py). numpy only. Writes results.json.
  python3 analyze_all.py"""
import json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VARS = ("kept", "+a", "+b", "+b 1/layer", "+a+b")
PAR = ("d0 [um]", "z0 [mm]", "phi [mrad]", "pT [% of true pT]", "eta [1e-4]")
S = {n: dict(np.load(HERE / f"fits_{n}.npz")) for n in ("test_prompt", "test_disp")}
s68 = lambda v: float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def errors(name, v, kind, off=None):
    """[N, 5] errors in PAR units; off = offsets [N, 5] (default the stored fit)"""
    d = S[name]; o = d[f"{v}|{kind}"] if off is None else off  # o: d0 um, z0 um, phi urad, pT %, eta 1e-4 (fits.offsets: d0, z0, phi, pt, eta)
    y = {"d0": 1e4 * d["d_d0"], "z0": 1e4 * (d["d_z0"] - d["d_X"][:, 4]), "phi": 1e6 * wrap(d["d_phi_t"] - d["d_X"][:, 2]),
         "pt": 100 * (np.abs(d["d_c_t"] / d["d_X"][:, 0]) - 1), "eta": 1e4 * (d["d_eta_t"] - d["d_X"][:, 1])}
    e = np.stack([1e4 * d["d_X"][:, 3] + o[:, 0] - y["d0"], 1e-3 * (o[:, 1] - y["z0"]), 1e-3 * (o[:, 2] - y["phi"]),
                  100 * ((1 + y["pt"] / 100) / (1 + o[:, 3] / 100) - 1), o[:, 4] - y["eta"]], 1)
    return e


def groups(name):
    d = S[name]; eta, pt = d["eta_abs"], d["pt"]
    g = {"all": np.ones(len(pt), bool), "barrel |eta|<0.9": eta < 0.9, "endcap |eta|>=1.6": eta >= 1.6}
    for lo, hi in ((0, 30), (30, 65), (65, 100), (100, 135), (135, np.inf)):
        g[f"pT {lo:g}-{hi:g} GeV"] = (pt >= lo) & (pt < hi)
    return g


def pick(E):
    """scoring of reco-hitmodel: d0 phi pT eta on test_disp, z0 on test_prompt (E[name] = [N,5])"""
    return np.column_stack([E["test_disp"][:, 0], E["test_prompt"][:, 1], E["test_disp"][:, 2:]])


def stack(kind, off=None):
    E = {}
    for v in VARS:
        E[v] = {n: errors(n, v, kind) if off is None else off[v][n] for n in S}  # off: ready-made errors (lut_off)
    return E


def table(E, names=("test_prompt", "test_disp")):
    out = {}
    ok = {n: np.all([np.isfinite(E[v][n]).all(1) for v in VARS], 0) for n in S}
    out["_failed"] = {n: int((~ok[n]).sum()) for n in S}
    for v in VARS:
        out[v] = {}
        for sc in ("prompt, all five", "disp d0/phi/pT/eta + prompt z0"):
            if sc.startswith("prompt"):
                e, m_ok, gr = E[v]["test_prompt"], ok["test_prompt"], groups("test_prompt")
            else:
                e, m_ok, gr = pick(E[v]), ok["test_prompt"] & ok["test_disp"], groups("test_disp")
            out[v][sc] = {g: {p: s68(e[m & m_ok, i]) for i, p in enumerate(PAR)} | {"N": int((m & m_ok).sum())} for g, m in gr.items()}
    return out


def boot(E, pairs, B=1000, seed=1):
    """paired bootstrap of s68(variant)/s68(kept), disp d0/phi/pT/eta + prompt z0; returns mean ratio and 16/84 percentile"""
    gr = groups("test_disp")
    ok = np.all([np.isfinite(E[v][n]).all(1) for v in VARS for n in S], 0)
    P = {v: pick(E[v]) for v in VARS}
    rng = np.random.default_rng(seed)
    N = len(ok); out = {}
    idx = [rng.integers(0, N, N) for _ in range(B)]
    for g in ("all", "barrel |eta|<0.9", "endcap |eta|>=1.6"):
        m0 = gr[g] & ok
        base = np.flatnonzero(m0)
        res = {(v, i): [] for v in pairs for i in range(5)}
        for b in range(B):
            s = base[rng.integers(0, len(base), len(base))]
            k = {i: s68(P["kept"][s, i]) for i in range(5)}
            for v in pairs:
                for i in range(5):
                    res[(v, i)].append(s68(P[v][s, i]) / k[i])
        out[g] = {v: {PAR[i]: dict(point=s68(P[v][base, i]) / s68(P["kept"][base, i]), lo=float(np.percentile(res[(v, i)], 2.5)), hi=float(np.percentile(res[(v, i)], 97.5)))
                      for i in range(5)} for v in pairs}
    return out


def lut_off(kind):
    """2-fold LUT on the test tracks: median error per (charge sign, |eta| 0.2 bin, |c| octile) from the other half, applied to this half"""
    out = {}
    for v in VARS:
        out[v] = {}
        for n in S:
            d = S[n]; o = d[f"{v}|{kind}"]; E = errors(n, v, kind)
            c = np.sign(d["d_X"][:, 0]) * np.abs(d["d_X"][:, 0]) * (1 + o[:, 3] / 100); eta = d["d_X"][:, 1] + 1e-4 * o[:, 4]
            ok = np.isfinite(E).all(1)
            fold = (np.arange(len(c)) // 2) % 2  # twin tracks (same pT, adjacent rows) stay together
            corr = np.zeros_like(E)
            for f in (0, 1):
                tr, te = ok & (fold != f), fold == f
                edges = np.quantile(np.abs(c[tr]), np.linspace(0, 1, 9)[1:-1])
                key = lambda cc, ee: (cc > 0) * 1000 + np.minimum(np.nan_to_num(np.abs(ee)) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.abs(np.nan_to_num(cc)))
                kt, ke = key(c[tr], eta[tr]), key(c[te], eta[te])
                for i in range(5):
                    med = {u: np.median(E[tr][kt == u, i]) for u in np.unique(kt)}
                    corr[te, i] = [med.get(u, 0.0) for u in ke]
            E2 = E.copy()
            E2[:, :3] -= corr[:, :3]; E2[:, 4] -= corr[:, 4]
            E2[:, 3] = 100 * ((1 + E[:, 3] / 100) / (1 + corr[:, 3] / 100) - 1)
            out[v][n] = E2
    return out


def crlb(key):
    rng = np.random.default_rng(0)
    out = {}
    for v in VARS:
        out[v] = {}
        sig = {n: S[n][f"{v}|{key}"] for n in S}
        for g, m in groups("test_disp").items():
            if g.startswith("pT"): continue
            r = {}
            for i, p in enumerate(PAR):
                n = "test_prompt" if i == 1 else "test_disp"
                s = sig[n][:, i]; mm = m & np.isfinite(s)
                r[p] = s68((rng.normal(size=(20, mm.sum())) * s[mm]).ravel())
            out[v][g] = r
    return out


def cost(counts):
    f = lambda hits, steps=3: math.ceil((150 * hits + 60) * steps * 22 / 108)
    return {"formula": "DSP = ceil((150 hits + 60) x (2 steps + 1 removal) x 22 / 108), reco-study/lin.py; check: 12 hits -> %d" % f(12),
            "lower sensor only": {str(n): f(n) for n in (6, 7, 8, 9, 10)}, "both sensors (2 hits per slot)": {str(n): f(2 * n) for n in (6, 7, 8, 9, 10)}}


res = {"fits": {}, "fits_lut2fold": {}}
Ew, Er = stack("w"), stack("r")
res["fits"]["W"], res["fits"]["R"] = table(Ew), table(Er)
res["fits_lut2fold"]["R + LUT"] = table(stack("r", lut_off("r")))
pairs = ("+b", "+b 1/layer", "+a+b")
res["bootstrap_W"], res["bootstrap_R"] = boot(Ew, pairs), boot(Er, pairs)
res["crlb_both"], res["crlb_ms"] = crlb("cb"), crlb("cm")
res["cost"] = cost(None)
n = {v: S["test_disp"][f"{v}|n"] for v in VARS}
res["hits_per_track"] = {v: {"mean": float(n[v].mean()), "max": int(n[v].max()), **{f"frac <= {k}": float((n[v] <= k).mean()) for k in (6, 7, 8, 9, 10)}} for v in VARS}
res["dropped_hit_fraction"] = {v: float((S["test_disp"][f"{v}|drop"] >= 0).mean()) for v in VARS}
json.dump(res, open(HERE / "results.json", "w"), indent=1)
pr = lambda t, sc, g: print("%-14s" % g, " | ".join("%s %s" % (v, " ".join("%.4g" % t[v][sc][g][p] for p in PAR)) for v in VARS))
for k, t in (("W", res["fits"]["W"]), ("R", res["fits"]["R"]), ("R+LUT", res["fits_lut2fold"]["R + LUT"])):
    print(k, t["_failed"])
    for sc in ("prompt, all five", "disp d0/phi/pT/eta + prompt z0"):
        print(" ", sc)
        for g in ("all", "barrel |eta|<0.9", "endcap |eta|>=1.6"):
            pr(t, sc, g)
