"""kf-pileup: dump trees (default chain and firmware chain) of one sample -> flat npz with ALL tracks, their stubs (+ per-stub truth) and all TPs.
Usage (cluster venv, no CMSSW):  python prep_pu.py OUT.npz DEFAULT_DUMP.root[,more.root] [FW_DUMP.root[,more.root]]
Tracks: collection 0 = default prompt (4-par), 1 = default extended (5-par), 2 = firmware TFP track (HYBRID_NEWKF chain).
Per track stub list (flattened, st_off offsets): Pin (lower-cluster position, cm), detId, bendFE, bendOffset, stub truth tpIdx / genuine (TTStubAssociator).
Per track: n_wrong = number of stubs whose stub-level TP differs from the TP the track is matched to (for tracks with a matched TP), n_stub."""
import sys

import awkward as ak
import numpy as np
import uproot

TP_KEYS = ("evt", "idx", "pdgId", "charge", "event", "bx", "nStubTP", "nLayTP", "nClusTP", "pt", "eta", "phi", "vx", "vy", "vz", "d0_helix", "z0_helix")
TR_KEYS = ("evt", "coll", "idx", "nstub", "genuine", "looselyGenuine", "combinatoric", "tpIdx", "hitPattern", "phiSector", "etaSector", "pt", "eta", "phi", "z0", "d0", "d0_poca", "tanL", "rInv",
           "chi2", "chi2red", "mva1", "mva2", "mva3", "chi2xyred", "chi2zred", "chi2bendred")


def load(files, coll_shift):
    tps, trs, sts = [], [], []
    for fn in files:
        f = uproot.open(fn)
        tps.append(f["tps"].arrays(TP_KEYS, library="np"))
        t = f["tracks"].arrays(TR_KEYS + ("stubKeys",), library="ak")
        trs.append({k: ak.to_numpy(t[k]) for k in TR_KEYS} | {"stubKeys": t["stubKeys"]})
        s = f["stubs"].arrays(("evt", "stubKey", "accepted", "genuine", "tpIdx", "in_gx", "in_gy", "in_gz", "in_detId", "bendFE", "bendOffset", "isPS", "isBarrel", "layer"), library="np")
        m = s["accepted"] == 1
        sts.append({k: v[m] for k, v in s.items()})
    cat = lambda L, k: np.concatenate([x[k] for x in L])
    tp = {k: cat(tps, k) for k in TP_KEYS}
    tr = {k: cat(trs, k) for k in TR_KEYS}
    tr["coll"] = tr["coll"] + coll_shift
    tr["stubKeys"] = ak.concatenate([x["stubKeys"] for x in trs])
    st = {k: cat(sts, k) for k in sts[0]}
    return tp, tr, st


def main(out, dfiles, ffiles):
    D = load(dfiles, 0)
    parts = [D]
    if ffiles:
        parts.append(load(ffiles, 2))
    tp = D[0]
    # stubs: union over the dump files (same stub keys in the same events: both runs read the same step2 TTStubs), dedupe on (evt, stubKey)
    st = {k: np.concatenate([p[2][k] for p in parts]) for k in parts[0][2]}
    key = st["evt"].astype(np.int64) * (1 << 24) + st["stubKey"]
    key, ui = np.unique(key, return_index=True)
    st = {k: v[ui] for k, v in st.items()}
    tr = {k: np.concatenate([p[1][k] for p in parts]) for k in TR_KEYS}
    sk = ak.concatenate([p[1]["stubKeys"] for p in parts])
    n = len(tr["evt"])
    cnt = ak.to_numpy(ak.num(sk))
    off = np.r_[0, np.cumsum(cnt)]
    flat = ak.to_numpy(ak.flatten(sk)).astype(np.int64)
    ev_flat = np.repeat(tr["evt"].astype(np.int64), cnt)
    kk = ev_flat * (1 << 24) + flat
    pos = np.searchsorted(key, kk)
    assert np.all(key[np.minimum(pos, len(key) - 1)] == kk), "track stub missing in the stub table"
    S = lambda k: st[k][pos]
    out_d = dict(st_off=off, st_pin=np.stack([S("in_gx"), S("in_gy"), S("in_gz")], 1).astype(np.float64), st_detId=S("in_detId"), st_bendFE=S("bendFE"), st_bendOff=S("bendOffset"),
                 st_ps=S("isPS"), st_barrel=S("isBarrel"), st_layer=S("layer"), st_tp=S("tpIdx"), st_gen=S("genuine"))
    # wrong stubs: stub-level TP != track TP (stubs with tp -1 = not genuine stub count as wrong)
    tpt = np.repeat(tr["tpIdx"], cnt)
    wrong = (out_d["st_tp"] != tpt) | (tpt < 0)
    nwrong = np.add.reduceat(np.r_[wrong, False].astype(np.int64), off[:-1])[: n] if n else np.zeros(0, int)
    nwrong = np.where(cnt == 0, 0, nwrong)
    # per-TP truth of the stubs of the matched TP seen by the track layers (for completeness: layers on track)
    np.savez_compressed(out, **{f"tr_{k}": v for k, v in tr.items()}, tr_nwrong=nwrong, tr_ns=cnt, **{f"tp_{k}": v for k, v in tp.items()}, **out_d)
    print(out, "tracks", n, "by coll", {int(c): int((tr["coll"] == c).sum()) for c in np.unique(tr["coll"])}, "TPs", len(tp["evt"]), "events", len(np.unique(tr["evt"])))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1].split(","), a[2].split(",") if len(a) > 2 else [])
