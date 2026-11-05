"""Stage 1: tracking particles and the outer-tracker clusters they made, from the CMSSW trackingNtuple (run on lnx4555).
Per selected tracking particle: truth (pca c = q/pT, eta, phi, dxy, dz; pT, pdgId, event, sim_event, bunch crossing) and, per slot (6 radius
bins of the simhit, [0,30,45,60,80,100,120) cm, as SimToRecoDL/rootToCSV.py), the cluster of the first lower-sensor simhit and the cluster
of the first upper-sensor simhit (first ph2 entry of simhit_hitIdx with hit type 4). Per event, every ph2 cluster (for stubs and the
pileup road search): position, error matrix, radL, detId, subdet (5 barrel, 4 endcap), layer, lower/upper, owner (tracking particle of
its first simhit, -1 if none).
Writes out/tracks_<sample>.npz and out/clusters_<sample>.npz.

Run on lnx4555 from claude_autorun/outerML:  ../venv/bin/python hls4ml/reco/reco-pipeline/extract.py muongun [--events N]
"""
import sys
from pathlib import Path

import numpy as np
import uproot

import config as CFG

EDGES = np.array([30, 45, 60, 80, 100, 120.0])
N_SLOT, HT_OT, SENT = 6, 4, -999.0
COV = ("xx", "xy", "yy", "zz", "yz", "zx")
CL_BR = ["ph2_x", "ph2_y", "ph2_z", "ph2_radL", "ph2_detId", "ph2_subdet", "ph2_layer", "ph2_isLower", "ph2_simHitIdx"] + [f"ph2_{c}" for c in COV]
TP_BR = ["sim_q", "sim_pt", "sim_eta", "sim_pdgId", "sim_event", "sim_bunchCrossing", "sim_simHitIdx", "sim_pca_pt", "sim_pca_eta",
         "sim_pca_phi", "sim_pca_dxy", "sim_pca_dz"]
SH_BR = ["simhit_x", "simhit_y", "simhit_hitType", "simhit_hitIdx", "simhit_isLower", "simhit_isUpper", "simhit_simTrkIdx"]


def slot(x, y):
    r = np.hypot(x, y)
    return int(np.searchsorted(EDGES, r, side="right")) if r < EDGES[-1] else -1


def first_ot(hit_idx, types):
    for j, t in zip(hit_idx, types):
        if t == HT_OT:
            return int(j)
    return -1


def event_clusters(d, ev):
    """all ph2 clusters of one event: float block [n, 10] (x y z cov6 radL), int block [n, 5] (detId subdet layer isLower owner)"""
    n = len(d["ph2_x"][ev])
    owner = np.full(n, -1, np.int32)
    for i, sh in enumerate(d["ph2_simHitIdx"][ev]):
        if len(sh):
            owner[i] = d["simhit_simTrkIdx"][ev][sh[0]]
    f = np.column_stack([d["ph2_x"][ev], d["ph2_y"][ev], d["ph2_z"][ev]] + [d[f"ph2_{c}"][ev] for c in COV] + [d["ph2_radL"][ev]]).astype(np.float32)
    i = np.column_stack([d["ph2_detId"][ev].astype(np.int64), d["ph2_subdet"][ev], d["ph2_layer"][ev], d["ph2_isLower"][ev], owner]).astype(np.int64)
    return f, i


def main():
    sample = sys.argv[1]
    S = CFG.SAMPLES[sample]
    stop = int(sys.argv[sys.argv.index("--events") + 1]) if "--events" in sys.argv else None
    trk, cl_f, cl_i, ev_off = [], [], [], [0]
    for chunk_start, d in enumerate_chunks(S["path"], stop):
        for e in range(len(d["sim_q"])):
            ev = chunk_start + e
            f, i = event_clusters(d, e)
            base = ev_off[-1]
            cl_f.append(f), cl_i.append(i), ev_off.append(base + len(f))
            for t in range(len(d["sim_q"][e])):
                if not S["select"](d, e, t):
                    continue
                lo, up = np.full(N_SLOT, -1, np.int64), np.full(N_SLOT, -1, np.int64)
                for h in d["sim_simHitIdx"][e][t]:
                    types = d["simhit_hitType"][e][h]
                    if (types[0] if len(types) else -1) != HT_OT:
                        continue
                    k = slot(d["simhit_x"][e][h], d["simhit_y"][e][h])
                    if k < 0:
                        continue
                    c = first_ot(d["simhit_hitIdx"][e][h], types)
                    if d["simhit_isLower"][e][h] == 1 and lo[k] < 0:
                        lo[k] = base + c if c >= 0 else -2  # -2: the simhit made no cluster (slot still counted as hit, as the CSV did)
                    elif d["simhit_isUpper"][e][h] == 1 and up[k] < 0 and c >= 0:
                        up[k] = base + c
                q, pt = d["sim_q"][e][t], d["sim_pca_pt"][e][t]
                trk.append((ev, t, d["sim_event"][e][t], d["sim_bunchCrossing"][e][t], d["sim_pdgId"][e][t], d["sim_pt"][e][t],
                            q / pt, d["sim_pca_eta"][e][t], d["sim_pca_phi"][e][t], d["sim_pca_dxy"][e][t], d["sim_pca_dz"][e][t], *lo, *up))
        print(f"{sample}: {ev + 1} events, {len(trk):,} tracks, {ev_off[-1]:,} clusters", flush=True)
    T = np.array(trk, dtype=np.float64)
    meta = dict(event=T[:, 0].astype(np.int64), tp=T[:, 1].astype(np.int64), sim_event=T[:, 2].astype(np.int64), bx=T[:, 3].astype(np.int64),
                pdg=T[:, 4].astype(np.int64), pt=T[:, 5], truth=T[:, 6:11], lower=T[:, 11:17].astype(np.int64), upper=T[:, 17:23].astype(np.int64))
    out = CFG.OUT
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"tracks_{sample}.npz", **meta)
    np.savez_compressed(out / f"clusters_{sample}.npz", f=np.concatenate(cl_f), i=np.concatenate(cl_i), ev_off=np.array(ev_off))


def enumerate_chunks(path, stop):
    """(first event index, arrays) per chunk of events"""
    start = 0
    for d in uproot.iterate(f"{path}:trackingNtuple/tree", TP_BR + SH_BR + CL_BR, step_size=CFG.STEP, entry_stop=stop, library="np"):
        yield start, d
        start += len(d["sim_q"])


def check():
    """muon gun: the same tracks, truth and cluster positions as reco-hits/extract.py and stubs/extract_upper.py"""
    T, C = np.load(CFG.OUT / "tracks_muongun.npz"), np.load(CFG.OUT / "clusters_muongun.npz")
    R, U = np.load(CFG.HERE.parent / "reco-hits" / "reco_hits.npz"), np.load(CFG.HERE.parent / "stubs" / "upper_hits.npz")
    assert len(T["truth"]) == len(R["truth"]) and np.allclose(T["truth"], R["truth"]), "tracks / truth"
    xyz = C["f"][:, :3].astype(np.float64)
    for name, idx, ref in (("lower", T["lower"], R["reco"]), ("upper", T["upper"], U["reco"])):
        has = idx >= 0
        assert np.array_equal(has, ref[:, :, 0] != SENT) if name == "lower" else np.all(has[ref[:, :, 0] != SENT]), f"{name} slots"
        m = has & (ref[:, :, 0] != SENT)
        diff = np.abs(xyz[idx[m]] - ref[m]).max()
        assert diff < 1e-4, f"{name} positions differ by {diff} cm"
    print(f"check ok: {len(T['truth']):,} tracks, lower and upper clusters equal to the earlier extractions")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
