"""manual-gigafitter/upgrade: the tracks of manual-gigafitter/data (same rows, mirrors, displaced copies) with the upper-sensor hit of every slot added.
data/{train_disp,hold_disp,test_prompt,test_disp}.npz  (12 slots, all hits of a track sorted by distance from the origin as lin.py's 'both', padded):
  h [12,3] cm, mk, U [12,3,3], lam [12,3] (error ellipse of C + EPS, as manual-gigafitter/dump.py axes()), radl (the slot's lower-hit value for both sensors),
  sens (0 lower, 1 upper), slot (0-5), row (index into reco_hits.npz rows with >= 3 hits, as lin.py)
  Lower and upper hits go through ONE repropagate call (as lin.py), the same truth and displacement for both sensors; mirror flips z of both.
  test/hold also: lin.py's own numpy fits, per track, perigee, from the seed of the lower hits (nan = fit failed):
    p_u1 both 2 steps | p_u2 both 2 steps + removal + 1 step | p_l2r lower 2 steps + removal + 1 step | u2_drop, u2_chi: removed slot index (-1 none) and the largest hit chi2
data/{test_prompt,test_disp}_oneper.npz  (U4, 15 slots): the one-hit-per-layer/disk set of reco-allhits ('+b 1/layer': the kept lower hits + the first other-layer lower hit per
  layer/disk id, lower sensor, first reco candidate) + the upper hits of the kept slots; kind 0 kept lower, 1 upper of a kept slot, 2 added lower hit; same fields; refs p_u4 (lower hits
  only, 2 steps + removal + 1 step), p_u4b (all hits, same recipe), seed from the lower hits of the set.
Checks printed: lower hits of the 12-slot arrays against manual-gigafitter's lower arrays (max |diff| and count of tracks that differ), hits against reco_hits.npz, lin.py copy against lin.fit_odr.
Run through run.sh (RS_PROCS processes, default 28):  bash run.sh dump_upper.py"""
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dump as DM  # manual-gigafitter/dump.py: axes()
import fits as FT
import lin as L

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "data"
NS, NS4 = 12, 15
NAMES = ("test_prompt", "test_disp", "hold_disp", "train_disp")
G = {}


def fit_odr_info(hits, C, p0, n_steps, removal):
    """copy of lin.fit_odr that also returns which hit it removed (slot index in `hits`, -1 none) and the largest hit chi2 (parity of the removal decision)"""
    A, _ = FT.whiteners(C)
    seed_s = np.cumsum(np.linalg.norm(np.diff(np.r_[L.F3.helix(p0, np.zeros(1)), hits][:, :2], axis=0), axis=1))
    s = np.diff(np.r_[0.0, seed_s])
    q = np.r_[p0, s]
    res = lambda q, H, A_: np.einsum("nij,nj->ni", A_, H - FT.traj(q[:5], q[5:], np.zeros((0, 2))))

    def gn(q, H, A_):
        r0 = res(q, H, A_).ravel()
        h = np.r_[1e-7, 1e-6, 1e-5, 1e-5, 1e-6, np.full(len(H), 1e-5)]
        J = np.stack([(res(q + hi * e, H, A_).ravel() - r0) / hi for e, hi in zip(np.eye(len(q)), h)], 1)
        JTJ = J.T @ J
        return q - np.linalg.solve(JTJ + 1e-12 * np.diag(np.diag(JTJ)), J.T @ r0)

    for _ in range(n_steps):
        q = gn(q, hits, A)
    drop, cmax = -1, 0.0
    if removal and len(hits) >= 5:
        chi = (res(q, hits, A) ** 2).sum(1)
        i = int(np.argmax(chi))
        cmax = float(chi[i])
        if chi[i] > L.CUT:
            drop = i
            keep = np.arange(len(hits)) != i
            s_new = np.diff(np.r_[0.0, np.cumsum(q[5:])[keep]])
            q = gn(np.r_[q[:5], s_new], hits[keep], A[keep])
    return q[:5], drop, cmax


def pack(H, C, rl, sens, slot, ns, extra=None):
    U, lam = DM.axes(H, C)
    n = len(H)
    o = dict(h=np.zeros((ns, 3)), mk=np.zeros(ns), U=np.tile(np.eye(3), (ns, 1, 1)), lam=np.ones((ns, 3)), radl=np.zeros(ns), sens=np.zeros(ns), slot=np.full(ns, -1.0))
    o["h"][:n], o["mk"][:n], o["U"][:n], o["lam"][:n], o["radl"][:n], o["sens"][:n], o["slot"][:n] = H, 1, U, lam, rl, sens, slot
    if extra is not None:
        o["kind"] = np.full(ns, -1.0)
        o["kind"][:n] = extra
    return o


def refs(H, C, sens, p0, specs, chk=False):
    """lin.py numpy fits of the hit set: specs = [(name, hit selector, n_steps, removal)] -> dict(name -> perigee, name_drop, name_chi)"""
    out = {}
    for name, sel, n, rem in specs:
        try:
            p, drop, cmax = fit_odr_info(H[sel], C[sel], p0, n, rem)
            if chk:  # parity of the copy with lin.fit_odr itself
                assert np.allclose(p, L.fit_odr(H[sel], C[sel], p0, n, rem), rtol=0, atol=1e-12), (name, p)
            out[name], out[name + "_drop"], out[name + "_chi"] = p, float(np.flatnonzero(sel)[drop]) if drop >= 0 else -1.0, cmax
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            out[name], out[name + "_drop"], out[name + "_chi"] = np.full(5, np.nan), -2.0, np.nan
    return out


def one(job):
    row, truth, delta, mirror, cov, radl, i, ref = job
    slots = [k for k, g in enumerate(FT.GROUPS) if row[g["mask"]] > 0.5]
    low = np.array([[row[FT.GROUPS[k]["x"]], row[FT.GROUPS[k]["y"]], row[FT.GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    assert np.array_equal(low, G["reco"][i][slots].astype(np.float64)), "lower hits differ from reco_hits.npz"
    us = [k for k in slots if G["up"][i, k, 0] != -999]
    both = np.r_[low, G["up"][i][us].astype(np.float64)]
    C = np.array([FT.cov3(c) for c in np.r_[cov[slots], G["upcov"][i][us]]])
    sens = np.r_[np.zeros(len(slots)), np.ones(len(us))]
    sl = np.r_[slots, us].astype(float)
    rl = np.r_[np.asarray(radl)[slots], np.asarray(radl)[us]]
    truth = np.array(truth, dtype=np.float64)
    if mirror:
        both[:, 2] *= -1
        truth[[1, 4]] *= -1
        C[:, :2, 2] *= -1
        C[:, 2, :2] *= -1
    if delta:
        both = FT.hs.repropagate(both, truth, delta)[0]
    o = np.argsort(np.linalg.norm(both, axis=1))
    H, CH, S, SL, RL = both[o], C[o], sens[o], sl[o], rl[o]
    out = pack(H, CH, RL, S, SL, NS)
    out["row"] = float(G["rows"][i])
    if ref:
        p0 = L.seed(both[:len(slots)])  # lin.py: the seed from the lower hits in slot order
        r = refs(H, CH, S, p0, [("p_u1", S >= 0, 2, False), ("p_u2", S >= 0, 2, True), ("p_l2r", S == 0, 2, True)], chk=int(G["rows"][i]) % 97 == 0)
        r["p_u2_drop"], r["p_u2_chi"] = r.pop("p_u2_drop"), r.pop("p_u2_chi")
        out.update({k: v for k, v in r.items() if k in ("p_u1", "p_u2", "p_l2r", "p_u2_drop", "p_u2_chi", "p_l2r_drop", "p_l2r_chi")})
    return out


KEY = None


def one4(job):
    """U4: kept lower hits + first other-layer/disk lower hits (hits_table.npz), + upper hits of the kept slots; same mirror / displacement as one()"""
    row, truth, delta, mirror, cov, radl, i, trk = job
    A, R = G["A"], G["R"]
    slots = [k for k, g in enumerate(FT.GROUPS) if row[g["mask"]] > 0.5]
    idx = G["order"][G["starts"][trk]:G["starts"][trk + 1]]
    idx = idx[A["hasreco"][idx]]
    kind = A["kind"][idx]
    K = idx[kind == 0]
    assert np.array_equal(np.sort(A["slot"][K]), np.array(slots)) and np.allclose(A["xyz"][K][np.argsort(A["slot"][K])], G["reco"][i][slots]), "kept hits differ"
    seen, b1 = set(G["key"][K]), []
    for j in idx[kind == 2]:
        if G["key"][j] not in seen:
            seen.add(G["key"][j]), b1.append(j)
    ex = np.array(b1, int)
    us = [k for k in slots if G["up"][i, k, 0] != -999]
    low = np.r_[A["xyz"][K], A["xyz"][ex]].astype(np.float64)
    Cl = np.array([FT.cov3(c) for c in np.r_[A["cov"][K], A["cov"][ex]]])
    both = np.r_[low, G["up"][i][us].astype(np.float64)]
    C = np.r_[Cl, np.array([FT.cov3(c) for c in G["upcov"][i][us]])]
    n1, n2 = len(K), len(ex)
    kd = np.r_[np.zeros(n1), np.full(n2, 2.0), np.ones(len(us))]
    sens = (kd == 1).astype(float)
    sl = np.r_[A["slot"][K], A["slot"][ex], us].astype(float)
    rl = np.r_[np.nan_to_num(A["radl"][K], nan=0.04), np.nan_to_num(A["radl"][ex], nan=0.04), np.asarray(radl)[us]]
    truth = np.array(truth, dtype=np.float64)
    if mirror:
        both[:, 2] *= -1
        truth[[1, 4]] *= -1
        C[:, :2, 2] *= -1
        C[:, 2, :2] *= -1
    if delta:
        both = FT.hs.repropagate(both, truth, delta)[0]
    o = np.argsort(np.linalg.norm(both, axis=1))
    H, CH, S, SL, RL, KD = both[o], C[o], sens[o], sl[o], rl[o], kd[o]
    out = pack(H, CH, RL, S, SL, NS4, KD)
    out["row"] = float(G["rows"][i])
    lowmask = S == 0
    p0 = L.seed(H[lowmask])
    r = refs(H, CH, S, p0, [("p_u4", lowmask, 2, True), ("p_u4b", S >= 0, 2, True)], chk=int(G["rows"][i]) % 97 == 0)
    out.update({k: r[k] for k in ("p_u4", "p_u4b", "p_u4_drop", "p_u4_chi", "p_u4b_drop", "p_u4b_chi")})
    out["n_lower"] = float(lowmask.sum())
    return out


def stack(res, f32=("mk", "U", "lam", "radl", "sens", "slot", "kind")):
    return {k: np.array([r[k] for r in res], dtype=np.float32 if k in f32 else np.float64) for k in res[0]}


def main():
    (HERE / "data").mkdir(exist_ok=True)
    nproc = int(os.environ.get("RS_PROCS", 28))
    R = np.load(HERE.parents[1] / "reco" / "reco-hits" / "reco_hits.npz")
    Us = np.load(HERE.parents[1] / "reco" / "stubs" / "upper_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    assert np.array_equal(Us["truth"], R["truth"]) or np.allclose(Us["truth"], R["truth"]), "upper_hits.npz rows differ from reco_hits.npz"
    G.update(reco=R["reco"][nh >= 3], up=Us["reco"][nh >= 3], upcov=Us["cov"][nh >= 3], rows=np.flatnonzero(nh >= 3))
    snn = FT.D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    sp = np.load(FT.hs.OUT / "split.npz")
    idx = dict(test_prompt=va, test_disp=va, hold_disp=sp["hold"], train_disp=np.tile(sp["fit"], FT.hs.K))
    J = FT.jobs(list(NAMES))
    for name, jj in J.items():
        old = dict(np.load(OLD / f"{name}.npz"))
        assert len(jj) == len(old["h"]), name
        with Pool(nproc) as pool:
            res = pool.map(one, [j + (int(i), name != "train_disp") for j, i in zip(jj, idx[name])], chunksize=256)
        out = stack(res)
        # lower hits of the 12-slot arrays against manual-gigafitter's lower arrays (the lower subset keeps its order in a stable sort)
        low = out["sens"] == 0
        ok = low & (out["mk"] > 0)
        hl = np.zeros_like(old["h"])
        n_low = old["mk"].sum(1).astype(int)
        diff = np.zeros(len(old["h"]))
        for t in range(len(old["h"])):
            hh = out["h"][t][ok[t]]
            diff[t] = np.abs(hh - old["h"][t][:len(hh)]).max() if len(hh) == n_low[t] else np.inf
        print(f"{name}: {len(jj)} rows, hits/track {out['mk'].sum(1).mean():.3f} (lower {old['mk'].sum(1).mean():.3f}); lower hits vs manual-gigafitter: max |diff| {np.nanmax(diff[np.isfinite(diff)]):.2e} cm, "
              f"tracks with a different hit count {int(np.isinf(diff).sum())}, with |diff| > 1e-9 cm {int((diff > 1e-9).sum())}", flush=True)
        np.savez(HERE / "data" / f"{name}.npz", **out)
        if name.startswith("test"):
            ok2 = np.isfinite(out["p_u2"]).all(1)
            print(f"  lin.py fits failed: u1 {int((~np.isfinite(out['p_u1']).all(1)).sum())}, u2 {int((~ok2).sum())}, l2r {int((~np.isfinite(out['p_l2r']).all(1)).sum())}; "
                  f"U2 removed a hit on {np.mean(out['p_u2_drop'] >= 0):.3f} of tracks", flush=True)
    # U4 (test sets only)
    A = dict(np.load(HERE.parents[1] / "reco" / "reco-allhits" / "hits_table.npz"))
    order = np.argsort(A["trk"], kind="stable")
    G.update(A=A, R=R, order=order, starts=np.searchsorted(A["trk"][order], np.arange(len(R["truth"]) + 1)), key=A["subdet"] * 10000 + A["layer"] * 10 + A["side"])
    for name in ("test_prompt", "test_disp"):
        jj = J[name]
        with Pool(nproc) as pool:
            res = pool.map(one4, [j + (int(i), int(G["rows"][i])) for j, i in zip(jj, idx[name])], chunksize=64)
        out = stack(res)
        np.savez(HERE / "data" / f"{name}_oneper.npz", **out)
        print(f"{name}_oneper: {len(jj)} rows, lower hits/track {out['n_lower'].mean():.3f} (reco-allhits: 6.08), all hits {out['mk'].sum(1).mean():.3f}, max lower {int(out['n_lower'].max())}, "
              f"fits failed u4 {int((~np.isfinite(out['p_u4']).all(1)).sum())} u4b {int((~np.isfinite(out['p_u4b']).all(1)).sum())}", flush=True)


if __name__ == "__main__":
    main()
