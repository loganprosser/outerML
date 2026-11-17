"""Tasks 2-3, 6: per-muon Cramer-Rao sigma of (d0, z0, phi, pT, eta) for cumulative information sets, evaluated at the true track parameters (lib.py).
Sets (every set includes the real scattering as kink nuisances with Highland priors unless it ends in n; beam mode: beam line d = 0 +- 10 um in every set):
  L0n L1n L2n  no scattering: official (phi,z) diagonal errors / exact module covariance / + bend      (optimistic, scattering is real noise)
  L0  L1  L2   same three WITH scattering (L2 = L3 of the task: stubs + bend + scattering);  L4 = L2 + material before the first stub (x/X0 = 0.08 cosh eta at 8 cm)
  L0p L1p      L0 and L1 with the pre-first-stub kink (the real noise that the official KF cannot model; own information set of the official / firmware KF = L0p)
  L1m L2m L4m  as L1 L2 L4 with the MEASURED across-strip stub error per module class (meas.json, validate_summary.py);  L4ms = L4m with theta0^2 x 1.3
  Xnp Xpl Xpb  L4 with class errors of the cluster width classes (reco-hitmodel class_table.json, rms100): no parity / lower parity known / both parities known (expected information)
  X2a X2b      L4m on the s-ordered hit list without / with the second stub of a layer where modules overlap (stacks of job['hits'] not in the stub list, same layer)
  L4sl         L4m with the radiation length of every module scaled by the measured / model scattering slope of the stub residuals of its (class, layer) (validate_summary.py)
  Lmh Lmhs     cost of the error-model mismatch: the estimator keeps the assumed stub errors (L4) while the noise is the measured stub error (Lmh) and in addition the measured per-layer scattering (Lmhs); compare with L4m and L4sl
  Xr3 Xr3t Xr6 Xr6t  scenario: per-module x/X0 factor lognormal (mean 1, sigma_ln 0.3 / 0.6) on top of L4m: estimator keeps the two-value table (sandwich) / knows the factors (t)
usage: limit.py SAMPLE[,SAMPLE] [limit]  -> lim_{A,B}[_test].npz   sig [N, 2 coll(beam, free), nsets, 5] = d0 um, z0 um, phi mrad, sigma_c/|c|, eta 1e-4"""
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

import lib as L
import common as K
import kfimp as M

T = L.T
MEAS = json.load(open(L.HERE / "meas.json"))
CT = json.load(open(L.RECO / "reco-hitmodel" / "class_table.json"))
_V = json.load(open(L.HERE / "validate.json"))["per_class"]
MEASV = {k: v["along_rms"] / v["along_assumed"] for k, v in _V.items()}  # measured / assumed along-strip sigma (uniform over the strip)


def ckey(t):
    return ("PS" if t["ps"] else "2S") + "|" + ("disk" if not t["barrel"] else ("barrel tilted" if abs(t["n"][2]) > 0.02 else "barrel flat"))


# class-width table: (kind, geometry) -> list of (share, sigma_cm)
CLS = {}
for v in CT.values():
    kd = "2S" if v["kind"] == "2S" else "PS"
    gm = {"barrel flat": "barrel flat", "barrel tilted": "barrel tilted", "endcap": "disk"}[v["geometry"]]
    CLS.setdefault((kd, gm), []).append((v["share_of_class_pct"] / 100.0, v["rms100_um"] * 1e-4))
CLSN = {}
for k, lst in CLS.items():  # PS-p and PS-s rows both present: average the two sensors (shares equal)
    n = len(lst) // (2 if k[0] == "PS" else 1)
    byp = [lst[i::n] for i in range(n)] if k[0] == "PS" else [[x] for x in lst]
    CLSN[k] = [(np.mean([x[0] for x in g]), np.mean([x[1] for x in g])) for g in byp]


def xx_of(C, t):
    return float(t["x"] @ C @ t["x"])


def set_across(C, t, a_new):
    return C + (a_new - xx_of(C, t)) * np.outer(t["x"], t["x"])


def over_meas(st, t, m, C):
    sm = MEAS[ckey(t)]
    su2 = (K.PITCH[bool(t["ps"])] / np.sqrt(12)) ** 2
    sv2 = (K.LEN[bool(t["ps"])] / np.sqrt(12)) ** 2
    out = C + (sm * sm - su2) * np.outer(t["x"], t["x"])  # lower: su2 -> sm^2 ; pseudo: su2 + sq2 -> sm^2 + sq2
    if m == 0:  # along the strip: measured / assumed (the pseudo-hit carries no along-strip information)
        out = out + (MEASV[ckey(t)] ** 2 - 1) * sv2 * np.outer(t["v"], t["v"])
    return out


def over_cls(mode):
    def f(st, t, m, C):
        lst = CLSN[(("PS" if t["ps"] else "2S"), ("disk" if not t["barrel"] else ("barrel tilted" if abs(t["n"][2]) > 0.02 else "barrel flat")))]
        su2 = (K.PITCH[bool(t["ps"])] / np.sqrt(12)) ** 2
        s_np2 = sum(p * s * s for p, s in lst)  # no parity: Gaussian weight of the class mixture
        s_par2 = 1 / sum(p / (s * s) for p, s in lst)  # parity known: expected information
        a = xx_of(C, t)
        sq2 = max(a - su2, 0.0) if m == 1 else 0.0
        if m == 0:
            return set_across(C, t, s_par2 if mode in ("pl", "pb") else s_np2)
        if mode == "pb":
            return set_across(C, t, 1 / sum(p / (s * s + sq2) for p, s in lst))
        return set_across(C, t, s_np2 + sq2)
    return f


SPEC = {
    "L0n": dict(cov="official", bend=0, scat=0, pre=0), "L1n": dict(bend=0, scat=0, pre=0), "L2n": dict(bend=1, scat=0, pre=0),
    "L0": dict(cov="official", bend=0, scat=1, pre=0), "L1": dict(bend=0, scat=1, pre=0), "L0p": dict(cov="official", bend=0, scat=1, pre=1), "L1p": dict(bend=0, scat=1, pre=1), "L2": dict(bend=1, scat=1, pre=0), "L4": dict(bend=1, scat=1, pre=1),
    "L1m": dict(bend=0, scat=1, pre=0, over=over_meas), "L2m": dict(bend=1, scat=1, pre=0, over=over_meas), "L4m": dict(bend=1, scat=1, pre=1, over=over_meas),
    "L4ms": dict(bend=1, scat=1, pre=1, over=over_meas, ms=1.3),
    "Xnp": dict(bend=1, scat=1, pre=1, over=over_cls("np")), "Xpl": dict(bend=1, scat=1, pre=1, over=over_cls("pl")), "Xpb": dict(bend=1, scat=1, pre=1, over=over_cls("pb")),
}
EXTRA = ["X2a", "X2b", "Xr3", "Xr3t", "Xr6", "Xr6t", "L4sl", "Lmh", "Lmhs"]
NAMES = list(SPEC) + EXTRA


VAL = json.load(open(L.HERE / "validate.json"))["per_layer"]
SLOPE = {k: float(np.clip(v["slope_meas"] / v["slope_model"], 0.5, 2.5)) for k, v in VAL.items()}  # measured / model scattering variance of the stub residuals per (class, layer)


def layer_scale(det):
    out = []
    for d in det:
        t = T[d]
        out.append(SLOPE.get(f"{ckey(t)}|{int(t['layer'])}", 1.0))
    return np.array(out)


def layer_key(d, z):
    t = T[d]
    return (bool(t["barrel"]), int(t["layer"]), 0 if t["barrel"] else int(np.sign(z)))


def extra_stubs(job, St, q):
    """second stubs: stacks of the truth-associated offline hits not in the official stub list, in a layer the stub list already has, whose bend would be inside the window"""
    h = job["hits"]
    have = {d["detId"] >> 2 for d in St}
    layers = {layer_key(d["detId"], d["Pin"][2]) for d in St}
    out = []
    for stack in np.unique(h["stack"]):
        if stack in have:
            continue
        idx = np.where((h["stack"] == stack) & h["lower"])[0]
        if len(idx) == 0:
            continue
        dl = None
        for cand in (stack * 4 + 1, stack * 4 + 2, stack * 4):
            if int(cand) in T:
                dl = int(cand)
                break
        if dl is None:
            continue
        t = T[dl]
        if layer_key(dl, h["P"][idx[0]][2]) not in layers or t["w"] < 0:
            continue
        P = h["P"][idx[0]]
        n = t["n"]
        sl, su = L.cross_s(q, P, n), L.cross_s(q, P + t["sep"] * n, n)
        if np.isnan(sl) or np.isnan(su):
            continue
        Xl, Xu = M.hpos(q, sl), M.hpos(q, su)
        ps = bool(t["ps"])
        b = int(round(2 * ((Xu - Xl) @ t["x"]) / K.PITCH[ps]))
        if abs(b) > t["w"]:
            continue
        g = K.degrade_info(ps, t["w"], b)[1]
        out.append((dl, t, Xl, Xu, sl, su, g))
    return out


def sigma_set(J, C, R, H, q, spec, beam, rscale=None, rtrue=None, Ct=None):
    cov = L.cov5(J, C, R, H, q, spec["pre"], spec["scat"], beam, spec.get("ms", 1.0), rscale, rtrue, Ct)
    return L.sig_ff(H, q, cov)


def one(job):
    out = np.full((2, len(NAMES), 5), np.nan)
    nx = np.zeros(2, int)
    q = L.true_q(job)
    rng = np.random.default_rng([job["evt"], job["tp"], 7])
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        St = job["off"][c]["stubs"]
        beam = c == 0
        try:
            cfg = L.configs(St, q)
            for i, (nm, sp) in enumerate(SPEC.items()):
                b = sp["bend"]
                H, R = cfg[b]["H"], cfg[b]["R"]
                if "over" in sp:
                    C = L.hits_of(St, bool(b), "exact", q, sp["over"])[1]
                elif sp.get("cov") == "official":
                    C = L.hits_of(St, False, "official", q)[1]
                else:
                    C = cfg[b]["C"]
                out[c, i] = sigma_set(cfg[b]["J"][sp["pre"]], C, R, H, q, sp, beam)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            continue
        # ---- second stubs, on the s-ordered list
        try:
            sp = SPEC["L4m"]
            b = cfg[1]
            C = L.hits_of(St, True, "exact", q, over_meas)[1]
            H, R, s = b["H"], b["R"], b["s"]
            ex = extra_stubs(job, St, q) if "hits" in job else []
            nx[c] = len(ex)
            HH, CC, RR, ss = list(H), list(C), list(R), list(s)
            isx = [False] * len(H)
            for dl, t, Xl, Xu, sl, su, g in ex:
                ps = bool(t["ps"])
                sm = MEAS[ckey(t)]
                sv = K.LEN[ps] / np.sqrt(12) * MEASV[ckey(t)]
                sq2 = (g * g - 1) / 12.0 * (K.PITCH[ps] / 2) ** 2
                HH += [Xl, Xu]
                CC += [sm * sm * np.outer(t["x"], t["x"]) + sv * sv * np.outer(t["v"], t["v"]), (sm * sm + sq2) * np.outer(t["x"], t["x"]) + 100.0 * np.outer(t["v"], t["v"])]
                RR += [K.RADL_PS if ps else K.RADL_2S, 0.0]
                ss += [sl, su]
                isx += [True, True]
            HH, CC, RR, ss, isx = np.array(HH), np.array(CC), np.array(RR), np.array(ss), np.array(isx)
            o = np.argsort(ss, kind="stable")
            HH, CC, RR, ss, isx = HH[o], CC[o], RR[o], ss[o], isx[o]
            ds = np.diff(np.r_[0.0, ss])
            J1 = L.jac_traj(q, ds, 1)
            CCa = CC.copy()
            CCa[isx] = 1e4 * np.eye(3)  # baseline: the overlapping module is crossed (its scattering is real) but its stub is not used
            out[c, NAMES.index("X2a")] = sigma_set(J1, CCa, RR, HH, q, sp, beam)
            out[c, NAMES.index("X2b")] = sigma_set(J1, CC, RR, HH, q, sp, beam)
            # ---- per-module radiation length scenario on the base L4m geometry
            J = b["J"][1]
            out[c, NAMES.index("L4sl")] = sigma_set(J, C, R, H, q, sp, beam, np.where(R > 0, layer_scale(b["det"]), 1.0), None)
            lsc = np.where(R > 0, layer_scale(b["det"]), 1.0)
            out[c, NAMES.index("Lmh")] = sigma_set(J, b["C"], R, H, q, sp, beam, None, None, C)  # estimator = L4 (assumed stub errors), noise = measured stub errors
            out[c, NAMES.index("Lmhs")] = sigma_set(J, b["C"], R, H, q, sp, beam, None, lsc, C)  # same, and the measured per-layer scattering
            for tag, sl_ in (("3", 0.3), ("6", 0.6)):
                f = np.where(R > 0, np.exp(rng.normal(-sl_ ** 2 / 2, sl_, len(R))), 1.0)
                out[c, NAMES.index("Xr" + tag)] = sigma_set(J, C, R, H, q, sp, beam, None, f)  # estimator: two-value table; truth: R f
                out[c, NAMES.index("Xr" + tag + "t")] = sigma_set(J, C, R, H, q, sp, beam, f, None)  # estimator knows the factors
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            pass
    return out, nx


def main(name, limit=None):
    jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))[:limit]
    with Pool(min(int(os.environ.get("RI_PROCS", 24)), 24)) as p:
        res = p.map(one, jobs, chunksize=8)
    sig = np.array([r[0] for r in res])
    nx = np.array([r[1] for r in res])
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    off = {f"off{c}_{k}": np.array([j["off"][c][k] if c in j["off"] else np.nan for j in jobs]) for c in (0, 1) for k in ("pt", "eta", "phi", "z0", "d0", "nstub")}
    np.savez_compressed(L.HERE / f"lim_{name}{'_test' if limit else ''}.npz", sig=sig, nextra=nx, names=np.array(NAMES), **meta, **off)
    print(name, len(jobs), "done; NaN fraction per set (beam, z0):", dict(zip(NAMES, np.isnan(sig[:, 0, :, 1]).mean(0).round(4))), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = int(a[-1]) if len(a) > 1 else None
    for n in a[0].split(","):
        main(n, lim)
