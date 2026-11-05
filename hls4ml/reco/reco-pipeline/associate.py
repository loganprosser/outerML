"""Stage 3: which stubs each track gets.
  truth : in each slot, the stub of the track's own lower cluster, if that stub was kept (stubs/build.py window); stub finding loses the rest.
  road  : the true trajectory (helix from the tracking particle's pca parameters) crossed with every layer group (barrel: subdet 5 layer;
          endcap: subdet 4 disk and z side). In each group the kept stub nearest to the crossing, in units of the road widths (r-phi, and z
          in the barrel or r in the endcap), wins if it is inside the road, whoever made it. Road widths per group: the 99th percentile of the
          true stubs' offsets for muon-gun tracks with 2 <= pT < 4 GeV (the most scattering) -> out/road.json. A picked stub goes to the slot of
          its lower cluster's radius (the earliest crossing if two share a slot).
Per track and slot: stub index (-1 none), and for the road whether it is the track's own (owner = the tracking particle).
Writes out/assoc_<sample>.npz.

Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  ../../../../venv/bin/python associate.py muongun [--calibrate] [--check]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import config as CFG

EDGES = np.array([30, 45, 60, 80, 100, 120.0])
B_FIELD = 3.8
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def true_helix(truth, flip=False):
    """[c = q/pT, eta, phi, dxy, dz] -> perigee (kappa, phi0, d, z0, tanl), the form of split-vs-3d/fit3d.helix (cm): PCA at d (sin phi0,
    -cos phi0), so with CMSSW's dxy = -x sin phi + y cos phi, d = -dxy; a positive charge turns clockwise in +Bz, so kappa = -q / R.
    flip: the opposite curvature sign (for the convention check)."""
    c, eta, phi, dxy, dz = truth
    R = 100 / (0.3 * B_FIELD * abs(c))
    return np.array([(1 if flip else -1) * np.sign(c) / R, phi, -dxy, dz, np.sinh(eta)])


def point(p, s):
    """helix points at transverse arc lengths s (array)"""
    k, f0, d, z0, tl = p
    chord = s * np.sinc(k * s / (2 * np.pi))  # 2 sin(k s / 2) / k
    return np.stack([d * np.sin(f0) + chord * np.cos(f0 + k * s / 2), -d * np.cos(f0) + chord * np.sin(f0 + k * s / 2), z0 + tl * s], -1)


def s_at(p, xyz, barrel):
    """arc length at each point's transverse radius (barrel, Newton from s = r) or z (endcap); nan where the helix does not get there"""
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    s = np.where(barrel, r, (xyz[:, 2] - p[3]) / (p[4] if abs(p[4]) > 1e-9 else 1e-9))
    k, f0 = p[0], p[1]
    for _ in range(8):
        q = point(p, s)
        rr = np.hypot(q[:, 0], q[:, 1])
        drds = (q[:, 0] * np.cos(f0 + k * s) + q[:, 1] * np.sin(f0 + k * s)) / np.maximum(rr, 1e-9)
        s = np.where(barrel, s - (rr - r) / np.where(np.abs(drds) > 1e-3, drds, np.nan), s)
    q = point(p, s)
    bad = (s <= 0) | ~np.isfinite(s) | (barrel & (np.abs(np.hypot(q[:, 0], q[:, 1]) - r) > 1e-3))
    return np.where(bad, np.nan, s)


def offsets(p, xyz, barrel):
    """(r-phi offset, z offset in the barrel / r offset in the endcap) [cm] of each point from the helix crossing, and the arc length"""
    s = s_at(p, xyz, barrel)
    q = point(p, np.nan_to_num(s))
    r, rq = np.hypot(xyz[:, 0], xyz[:, 1]), np.hypot(q[:, 0], q[:, 1])
    o1 = r * wrap(np.arctan2(xyz[:, 1], xyz[:, 0]) - np.arctan2(q[:, 1], q[:, 0]))
    o2 = np.where(barrel, xyz[:, 2] - q[:, 2], r - rq)
    o = np.stack([o1, o2], 1)
    o[np.isnan(s)] = np.nan
    return o, s


def group(i_block, z):
    """layer group per cluster: barrel 'b<layer>', endcap 'e<disk><side>'"""
    return np.where(i_block[:, 1] == 5, np.char.add("b", i_block[:, 2].astype(str)),
                    np.char.add(np.char.add("e", i_block[:, 2].astype(str)), np.where(z > 0, "+", "-")))


def load(sample):
    T, C, S = (np.load(CFG.OUT / f"{k}_{sample}.npz") for k in ("tracks", "clusters", "stubs"))
    stub_of = np.full(len(C["f"]), -1, np.int64)
    stub_of[S["lower"]] = np.arange(len(S["lower"]))
    return T, C, S, stub_of


def truth_assoc(T, S, stub_of):
    lo = T["lower"]
    st = np.where(lo >= 0, stub_of[np.maximum(lo, 0)], -1)
    return np.where((st >= 0) & S["kept"][np.maximum(st, 0)], st, -1)


def road_event(job):
    """road search for the tracks of one event -> (row indices, [n, 6] stub, [n, 6] own)"""
    rows, truths, tps, xyz, grp, stub_ids, owners, widths = job
    best = np.full((len(rows), 6), -1, np.int64)
    own = np.zeros((len(rows), 6), bool)
    s_best = np.full((len(rows), 6), np.inf)
    barrel = np.char.startswith(grp, "b")
    rad = np.hypot(xyz[:, 0], xyz[:, 1])
    slot = np.searchsorted(EDGES, rad, side="right")
    groups = {g: np.flatnonzero(grp == g) for g in np.unique(grp) if g in widths}
    centre = {g: (np.median(rad[m]), np.median(xyz[m, 2])) for g, m in groups.items()}
    for n, (truth, tp) in enumerate(zip(truths, tps)):
        p = true_helix(truth)
        for g, m in groups.items():
            # cheap preselection: azimuth of the crossing at the group's median radius (barrel) or z (endcap), within the r-phi road
            # + 0.05 rad slack for the curvature across the layer's spread
            if barrel[m[0]]:
                s0 = s_at(p, np.array([[centre[g][0], 0.0, 0.0]]), np.array([True]))[0]
            else:
                s0 = (centre[g][1] - p[3]) / p[4] if abs(p[4]) > 1e-9 else np.nan
            if not np.isfinite(s0) or s0 <= 0:
                continue
            q = point(p, np.array([s0]))[0]
            m = m[np.abs(wrap(np.arctan2(xyz[m, 1], xyz[m, 0]) - np.arctan2(q[1], q[0]))) < widths[g][0] / rad[m] + 0.05]
            if not len(m):
                continue
            o, s = offsets(p, xyz[m], barrel[m])
            d2 = (o[:, 0] / widths[g][0]) ** 2 + (o[:, 1] / widths[g][1]) ** 2
            if not np.isfinite(d2).any() or np.nanmin(d2) > 1:
                continue
            j = int(np.nanargmin(d2))
            k = slot[m[j]]
            if k < 6 and s[j] < s_best[n, k]:
                best[n, k], own[n, k], s_best[n, k] = stub_ids[m[j]], owners[m[j]] == tp, s[j]
    return rows, best, own


def calibrate(T, C, S, stub_of):
    """road widths per layer group: 99th percentile of |offset| of the true stubs of muon-gun tracks with 2 <= pT < 4 GeV"""
    st = truth_assoc(T, S, stub_of)
    xyz, grp = C["f"][:, :3].astype(np.float64), group(C["i"], C["f"][:, 2])
    sel = np.flatnonzero((T["pt"] >= 2) & (T["pt"] < 4))
    rec = {}
    for t in sel:
        for k in range(6):
            if st[t, k] < 0:
                continue
            c = S["lower"][st[t, k]]
            o, _ = offsets(true_helix(T["truth"][t]), xyz[c][None], np.array([grp[c].startswith("b")]))
            rec.setdefault(grp[c], []).append(np.abs(o[0]))
    W = {g: [float(np.nanpercentile(np.array(v)[:, 0], 99)), float(np.nanpercentile(np.array(v)[:, 1], 99))] for g, v in rec.items() if len(v) >= 50}
    (CFG.OUT / "road.json").write_text(json.dumps(W, indent=1))
    print("road widths [cm] (r-phi, z or r):", {g: [round(a, 3), round(b, 2)] for g, (a, b) in sorted(W.items())})
    return W


def check(T, C, S, stub_of):
    """the true helix passes through the track's own clusters, and the opposite curvature sign does not (sign convention)"""
    xyz, grp = C["f"][:, :3].astype(np.float64), group(C["i"], C["f"][:, 2])
    st = truth_assoc(T, S, stub_of)
    for flip in (False, True):
        o1 = []
        for t in np.flatnonzero(T["pt"] < 10)[:2000]:
            c = S["lower"][st[t][st[t] >= 0]]
            if len(c):
                o, _ = offsets(true_helix(T["truth"][t], flip), xyz[c], np.char.startswith(grp[c], "b"))
                o1 += list(np.abs(o[:, 0]))
        print(f"curvature sign {'flipped' if flip else 'as used'}: median |r-phi offset| of own stubs (pT < 10 GeV) {1e4 * np.nanmedian(o1):.0f} um")


def main():
    sample = sys.argv[1]
    T, C, S, stub_of = load(sample)
    if "--check" in sys.argv:
        return check(T, C, S, stub_of)
    W = calibrate(T, C, S, stub_of) if "--calibrate" in sys.argv else json.loads((CFG.OUT / "road.json").read_text())
    xyz, grp = C["f"][:, :3].astype(np.float64), group(C["i"], C["f"][:, 2])
    kept = np.flatnonzero(S["kept"])
    lower = S["lower"][kept]
    ev_of = np.repeat(np.arange(len(C["ev_off"]) - 1), np.diff(C["ev_off"]))
    jobs = []
    ev_l = ev_of[lower]  # clusters, hence stubs, are stored event by event: sorted
    assert np.all(np.diff(ev_l) >= 0) and np.all(np.diff(T["event"]) >= 0)
    for ev in np.unique(T["event"]):
        rows = np.arange(*np.searchsorted(T["event"], [ev, ev + 1]))
        m = slice(*np.searchsorted(ev_l, [ev, ev + 1]))
        jobs.append((rows, T["truth"][rows], T["tp"][rows], xyz[lower[m]], grp[lower[m]], kept[m], C["i"][lower[m], 4], W))
    with Pool(int(os.environ.get("RS_PROCS", 40))) as pool:
        res = pool.map(road_event, jobs, chunksize=1)
    road, own = np.full((len(T["truth"]), 6), -1, np.int64), np.zeros((len(T["truth"]), 6), bool)
    for rows, b, o in res:
        road[rows], own[rows] = b, o
    truth = truth_assoc(T, S, stub_of)
    np.savez_compressed(CFG.OUT / f"assoc_{sample}.npz", truth=truth, road=road, road_own=own)
    has = road >= 0
    print(f"{sample}: {len(road):,} tracks | stubs per track: truth {np.mean((truth >= 0).sum(1)):.2f}, road {np.mean(has.sum(1)):.2f} | "
          f"road stubs that are the track's own {own[has].mean():.4f} | tracks with a wrong road stub {np.mean((has & ~own).any(1)):.4f}")


if __name__ == "__main__":
    main()
