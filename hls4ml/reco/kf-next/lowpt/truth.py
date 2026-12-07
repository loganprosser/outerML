"""kf-next/lowpt: Geant4 truth of the gun17 muons (MuSim.cc -> musim_{A,B}.root) against the fit model, for the low-pT pT gap.
Per muon (primary muon hits only, |pdg| 13, process 0, ordered by time of flight):
  eloss  p at each outer-tracker (OT) hit / p at the vertex
  field  bending field B_eff = B_z - cot(theta) B_par (B_par = transverse field along the transverse momentum) at each OT hit; dphi/ds_T = -q 0.0029979 B_eff / pT
  ct     pT a perfect constant-curvature fit would return: 0.0029979 x 3.8112 / mean over the OT lower hits of the local curvature 0.0029979 B_eff / pT_local
  kinks  realised scattering angles between consecutive hits: (actual - field-predicted) change of the transverse direction x sin(theta), and of the dip angle;
         module-to-module kinks (OT lower hit of one module to the next OT lower hit) against the fit's Highland width (fits.theta0 with the kf-holistic radl,
         local p), and the kink between the vertex and the first OT hit against the fit's pre-first-stub kink (x/X0 = 0.08 at normal incidence)
Output: truth_{A,B}.npz (per muon and per kink rows) + printed summary.  Run: bash run.sh truth.py A B"""
import sys
from pathlib import Path

import numpy as np
import uproot

import pickle

import common as K
import fits as FT

HERE = Path(__file__).resolve().parent
T = pickle.load(open(HERE.parents[1] / "kf-holistic" / "modtab.pkl", "rb"))
KC = 0.0029979  # curvature [1/cm] per T per GeV
B0 = 3.8112  # Bz at the origin [T] (CMSSW field map)


def load(name):
    f = uproot.open(HERE / f"musim_{name}.root")
    h = f["simhits"].arrays(library="np")
    t = f["simtracks"].arrays(library="np")
    m = (np.abs(h["pdg"]) == 13) & (h["process"] == 0)
    h = {k: v[m] for k, v in h.items()}
    key = h["evt"] * 1000 + h["tpIdx"]
    o = np.lexsort((h["tof"], key))
    h = {k: v[o] for k, v in h.items()}
    h["key"] = key[o]
    t["key"] = t["evt"] * 1000 + t["tpIdx"]
    return h, t


def theta0v(radl, z, p, tl):
    """fits.theta0 (Highland, path 1/sin(theta) in the barrel, 1/|cos(theta)| in the disks), vectorised"""
    path = np.sqrt(1 + tl * tl) * np.where(np.abs(z) < FT.Z_DISK, 1.0, 1 / np.maximum(np.abs(tl), 1e-3))
    x = np.maximum(radl * path, 1e-4)
    return 0.0136 / p * np.sqrt(x) * (1 + 0.038 * np.log(x))


def beff(px, py, pz, bx, by, bz):
    pt = np.hypot(px, py)
    return bz - (pz / pt) * (bx * px + by * py) / pt


def segments(h):
    """consecutive hit pairs of the same muon -> realised kinks (bending-plane projected, dip) and the field-predicted turn"""
    i = np.flatnonzero(h["key"][:-1] == h["key"][1:])
    j = i + 1
    px, py, pz = h["px"], h["py"], h["pz"]
    pt = np.hypot(px, py)
    q = -np.sign(h["pdg"])  # mu- (13): q = -1
    phi = np.arctan2(py, px)
    lam = np.arctan2(pz, pt)
    ds = np.hypot(h["ex"][j] - h["ex"][i], h["ey"][j] - h["ey"][i])  # transverse chord, entry to entry [cm]
    be = 0.5 * (beff(px[i], py[i], pz[i], h["bx"][i], h["by"][i], h["bz"][i]) + beff(px[j], py[j], pz[j], h["bx"][j], h["by"][j], h["bz"][j]))
    ptm = 0.5 * (pt[i] + pt[j])
    dphi_exp = -q[i] * KC * be * ds / ptm
    dphi = np.angle(np.exp(1j * (phi[j] - phi[i])))
    kb = (dphi - dphi_exp) * np.cos(lam[i])
    kd = lam[j] - lam[i]
    return i, j, kb, kd, dphi, dphi_exp


def main(name):
    h, t = load(name)
    ot = (h["subdet"] == 4) | (h["subdet"] == 5)
    low = ot & (h["isLower"] == 1)
    keys, first = np.unique(h["key"], return_index=True)
    tk = dict(zip(t["key"].tolist(), range(len(t["key"]))))
    ti = np.array([tk.get(k, -1) for k in keys])
    keep = ti >= 0
    keys, first, ti = keys[keep], first[keep], ti[keep]
    pv = np.sqrt(t["px"] ** 2 + t["py"] ** 2 + t["pz"] ** 2)[ti]
    ptv = np.hypot(t["px"], t["py"])[ti]
    eta = np.arcsinh(t["pz"][ti] / ptv)
    q = -np.sign(t["pdg"][ti])
    # per muon OT lower-hit summaries
    hp = np.sqrt(h["px"] ** 2 + h["py"] ** 2 + h["pz"] ** 2)
    hpt = np.hypot(h["px"], h["py"])
    be = beff(h["px"], h["py"], h["pz"], h["bx"], h["by"], h["bz"])
    idx = np.searchsorted(keys, h["key"])
    idx = np.where((idx < len(keys)) & (keys[np.minimum(idx, len(keys) - 1)] == h["key"]), idx, -1)
    sel = low & (idx >= 0)
    n = np.bincount(idx[sel], minlength=len(keys))
    psum = np.bincount(idx[sel], hp[sel], minlength=len(keys))
    curv = np.bincount(idx[sel], KC * be[sel] / hpt[sel], minlength=len(keys))
    bsum = np.bincount(idx[sel], be[sel], minlength=len(keys))
    # first / last OT lower hit p
    order = np.flatnonzero(sel)
    fi = np.full(len(keys), -1)
    la = np.full(len(keys), -1)
    fi[idx[order[::-1]]] = order[::-1]
    la[idx[order]] = order
    ok = n >= 3
    with np.errstate(invalid="ignore", divide="ignore"):
        res = dict(key=keys, name=np.full(len(keys), name), pt=ptv, p=pv, eta=eta, q=q, nlow=n,
                   e_mid=psum / np.maximum(n, 1) / pv - 1, e_first=np.where(fi >= 0, hp[fi] / pv - 1, np.nan), e_span=np.where(ok, hp[la] / hp[np.maximum(fi, 0)] - 1, np.nan),
                   b_mean=bsum / np.maximum(n, 1), ct=np.where(ok, KC * B0 / (curv / np.maximum(n, 1)) / ptv - 1, np.nan))
    # kinks between consecutive hits (all tracker hits)
    i, j, kb, kd, dphi, dphi_exp = segments(h)
    seg = dict(key=h["key"][i], sub_i=h["subdet"][i], lay_i=h["layer"][i], low_i=h["isLower"][i], sub_j=h["subdet"][j], low_j=h["isLower"][j],
               r_i=np.hypot(h["ex"][i], h["ey"][i]), z_i=h["ez"][i], p_i=hp[i], tl_i=h["pz"][i] / hpt[i], kb=kb, kd=kd, dphi=dphi, dphi_exp=dphi_exp)
    # module-to-module kinks: OT lower hit -> next OT lower hit (the fit's one kink per module, radl of the module attached to its lower hit)
    hl = {k: v[low] for k, v in h.items()}
    i, j, kb, kd, _, _ = segments(hl)
    det = hl["detId"][i]
    ps = np.array([bool(T[d]["ps"]) if d in T else (s == 5 and l <= 3) for d, s, l in zip(det.tolist(), hl["subdet"][i].tolist(), hl["layer"][i].tolist())])
    intab = np.array([d in T for d in det.tolist()])
    pl = np.sqrt(hl["px"] ** 2 + hl["py"] ** 2 + hl["pz"] ** 2)
    tl = hl["pz"] / np.hypot(hl["px"], hl["py"])
    th = theta0v(np.where(ps, K.RADL_PS, K.RADL_2S), hl["ez"][i], pl[i], tl[i])
    mod = dict(key=hl["key"][i], sub=hl["subdet"][i], lay=hl["layer"][i], ps=ps, intab=intab, r=np.hypot(hl["ex"][i], hl["ey"][i]), z=hl["ez"][i], p=pl[i], tl=tl[i],
               kb=kb, kd=kd, th=th)
    # vertex -> first OT lower hit (the fit's pre-first-stub kink: x/X0 = 0.08 at normal incidence)
    fl = fi[fi >= 0]
    kv = keys[fi >= 0]
    tv = ti[fi >= 0]
    pair = {"key": np.repeat(kv, 2), "pdg": np.repeat(t["pdg"][tv], 2)}
    st = lambda a, b: np.stack([a, b], 1).ravel()
    pair.update(ex=st(t["vx"][tv], h["ex"][fl]), ey=st(t["vy"][tv], h["ey"][fl]), ez=st(t["vz"][tv], h["ez"][fl]), px=st(t["px"][tv], h["px"][fl]),
                py=st(t["py"][tv], h["py"][fl]), pz=st(t["pz"][tv], h["pz"][fl]), bx=st(0 * tv, h["bx"][fl]), by=st(0 * tv, h["by"][fl]), bz=st(0 * tv + B0, h["bz"][fl]))
    i2, j2, kb2, kd2, _, _ = segments(pair)
    pv2 = np.sqrt(pair["px"][i2] ** 2 + pair["py"][i2] ** 2 + pair["pz"][i2] ** 2)
    tl2 = pair["pz"][i2] / np.hypot(pair["px"][i2], pair["py"][i2])
    x = 0.08 * np.sqrt(1 + tl2 ** 2)
    pre = dict(key=pair["key"][i2], p=pv2, tl=tl2, r_first=np.hypot(pair["ex"][j2], pair["ey"][j2]), kb=kb2, kd=kd2, th=0.0136 / pv2 * np.sqrt(x) * (1 + 0.038 * np.log(x)))
    np.savez_compressed(HERE / f"truth_{name}.npz", **{"mu_" + k: v for k, v in res.items()}, **{"seg_" + k: v for k, v in seg.items()},
                        **{"mod_" + k: v for k, v in mod.items()}, **{"pre_" + k: v for k, v in pre.items()})
    print(name, "module kinks", len(kb), "detIds in the module table", intab.mean(), "| pre kinks", len(kb2), flush=True)
    print(name, "muons", len(keys), "with >= 3 OT lower hits", ok.sum(), "segments", len(i), flush=True)
    # sign check of the field prediction: median dphi / dphi_exp on long OT segments
    lo = (np.abs(dphi_exp) > 1e-3) & (seg["sub_i"] >= 4)
    print("median dphi / predicted on OT segments with |pred| > 1 mrad:", np.median(dphi[lo] / dphi_exp[lo]), flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
