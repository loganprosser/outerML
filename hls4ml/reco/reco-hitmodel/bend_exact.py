"""Step 5: is the upper cluster's parity recoverable from what the FPGA receives?  The stub row address is in half-pitch units (TrackerDTC/Stub.cc row_ =
floor((x_centred - nrows/2) / 0.5), so its LSB is the lower cluster's width parity).  The stub bend is (in half strips) b = dispI - offsetI, the difference of the
two cluster centres minus a projection fixed by the lower row (TTStubAlgorithm_official.cc), then degraded to 3 (PS) / 4 (2S) bits by merging neighbouring
values when the window is wide (degradeBend, copied below).  The upper parity = lower parity + parity of dispI = parity of (b + offsetI): known when the
degraded bend identifies b exactly (a group of size 1), since offsetI follows from the lower row.  Per stub class: the share of stubs of the muon sample whose b
sits in a size-1 group.  Windows: L1Trigger/TrackTrigger/python/TTStubAlgorithmRegister_cfi.py (PU200 tight tuning).
usage (run.sh): bend_exact.py -> bend_exact.json"""
import json
import numpy as np
import hmlib as M

G = M.load_geo()
BARREL = [0, 2, 2.5, 3.5, 4.5, 5.5, 7]
NT = [0, 12, 12, 12, 0, 0, 0]
TILT = [[0], [0, 3, 3, 2.5, 3, 3, 2.5, 2.5, 2, 1.5, 1.5, 1, 1], [0, 3.5, 3, 3, 3, 3, 2.5, 2.5, 3, 3, 2.5, 2.5, 2.5], [0, 4, 4, 4, 3.5, 3.5, 3.5, 3.5, 3, 3, 3, 3, 3]]
ENDCAP = [[0], [0, 1, 2.5, 2.5, 3, 2.5, 3, 3.5, 4, 4, 4.5, 3.5, 4, 4.5, 5, 5.5], [0, 0.5, 2.5, 2.5, 3, 2.5, 3, 3, 3.5, 3.5, 4, 3.5, 3.5, 4, 4.5, 5],
          [0, 1, 3, 3, 2.5, 3.5, 3.5, 3.5, 4, 3.5, 3.5, 4, 4.5], [0, 1, 2.5, 3, 2.5, 3.5, 3, 3, 3.5, 3.5, 3.5, 4, 4], [0, 0.5, 1.5, 3, 2.5, 3.5, 3, 3, 3.5, 4, 3.5, 4, 3.5]]


def group_sizes(window, ps):
    """size of the merged group of every bend value -window..window (TTStubAlgorithm_official::degradeBend)"""
    nb, allowed = 2 * window + 1, (8 if ps else 16) - 1
    if nb <= allowed:
        return {b: 1 for b in range(-window, window + 1)}
    small, nl = nb // allowed, nb % allowed
    large, ns = small + 1, allowed - nl
    g = [large] * (nl // 2) + [small] * (ns // 2)
    g.append(large if (nl % 2 == 1 and large % 2 == 1) else small)
    g += [small] * (ns // 2) + [large] * (nl // 2)
    out, i_up = {}, -window - 1
    for n in g:
        i_up += n
        for b in range(i_up - n + 1, i_up + 1):
            out[b] = n
    return out


def main(sample="mu"):
    F = dict(np.load(M.HERE / ("hmfeat.npz" if sample == "mu" else f"hmfeat_{sample}.npz")))
    ok = (F["row"][:, 0, :, 0] >= 0) & (F["row"][:, 1, :, 0] >= 0)
    t, k = np.nonzero(ok)
    r0, r1 = F["row"][t, 0, k, 0], F["row"][t, 1, k, 0]
    cen = lambda s, r: F["mx"][t, s, k, 0] - F["shift"][t, s, k, 0]  # raw cluster centre, strips (half-integers on the grid)
    x0, x1 = cen(0, r0), cen(1, r1)
    ratio = G["pitchx"][r0] / G["pitchx"][r1]
    R0, R1 = np.hypot(G["px"][r0], G["py"][r0]), np.hypot(G["px"][r1], G["py"][r1])
    Z0, Z1 = G["pz"][r0], G["pz"][r1]
    DR, DZ = R1 - R0, Z1 - Z0
    alpha = np.arctan2(DR, DZ)
    delta = np.sqrt(DR ** 2 + DZ ** 2) / (R0 * np.sin(alpha) + Z0 * np.cos(alpha))
    dispD = 2 * (x1 - x0) * ratio
    offD = 2 * delta * (x0 - G["nrows"][r0] / 2) * ratio
    tr = lambda v: np.sign(v) * np.floor(np.abs(v))
    b = (tr(dispD) - tr(offD)).astype(int)
    sub, lay, side, rod, ring = (F[n][t, 0, k, 0] for n in ("sub", "layer", "side", "rod", "ring"))
    ps = G["nrows"][r0] == 960
    win = np.zeros(len(t), int)
    flat = (sub == 5) & (side == 3)
    til = (sub == 5) & (side < 3)
    win[flat] = (2 * np.array(BARREL)[lay[flat]]).astype(int)
    lad = np.where(side == 1, 13 - rod, rod)  # corr - (corr - ladder) * type, corr = 6.5
    win[til] = [int(2 * TILT[l][min(int(x), len(TILT[l]) - 1)]) for l, x in zip(lay[til], lad[til])]
    en = sub == 4
    win[en] = [int(2 * ENDCAP[l][min(int(x), len(ENDCAP[l]) - 1)]) if l < len(ENDCAP) else 0 for l, x in zip(lay[en], ring[en])]
    exact = np.zeros(len(t), bool)
    inwin = np.abs(b) <= win
    cache = {}
    for i in np.flatnonzero(inwin):
        key = (win[i], bool(ps[i]))
        if key not in cache:
            cache[key] = group_sizes(*key)
        exact[i] = cache[key].get(int(b[i]), 99) == 1
    flag = np.zeros(ok.shape, bool)
    flag[t, k] = exact  # [Nk, 6]: the stub's bend identifies the half-strip bend exactly -> the upper cluster's parity is known to the FPGA
    np.savez_compressed(M.HERE / ("bendflag.npz" if sample == "mu" else f"bendflag_{sample}.npz"), exact=flag)
    if sample != "mu":
        return
    res = {}
    for nm, m in (("barrel flat PS", flat & ps), ("barrel flat 2S", flat & ~ps), ("barrel tilted (PS)", til), ("endcap PS", en & ps), ("endcap 2S", en & ~ps)):
        res[nm] = dict(stubs=int(m.sum()), in_window=float(inwin[m].mean()), exact_bend=float(exact[m].mean()), exact_among_in_window=float(exact[m & inwin].mean()))
    for l in range(1, 7):
        m = flat & (lay == l)
        if m.sum():
            res[f"barrel flat layer {l}"] = dict(stubs=int(m.sum()), window_half_strips=int(win[m][0]), in_window=float(inwin[m].mean()), exact_bend=float(exact[m].mean()))
    pt = np.load(M.RI / "hits_mu.npz")["pt"][np.flatnonzero((~np.isnan(np.load(M.RI / "hits_mu.npz")["cand"][:, 0, :, 0, 0])).sum(1) >= 3)][t]
    for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 200)):
        m = (pt >= lo) & (pt < hi)
        res[f"pT {lo}-{hi} GeV (all stubs)"] = dict(stubs=int(m.sum()), in_window=float(inwin[m].mean()), exact_bend=float(exact[m].mean()))
    json.dump(res, open(M.HERE / "bend_exact.json", "w"), indent=1)
    for k_, v in res.items():
        print(k_, {a: (round(b_, 3) if isinstance(b_, float) else b_) for a, b_ in v.items()})


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
