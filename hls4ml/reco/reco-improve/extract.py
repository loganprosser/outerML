"""Reco hits with ALL candidates. reco-hits/extract.py and stubs/extract_upper.py keep only the first reco cluster (cand[0]) of each
chosen simhit; 2-5% of simhits produced more than one cluster and the first is often the wrong one. Here every type-4 cluster of the
chosen simhit is kept (up to K=4), so a later step can choose.

Per track and slot (6 radius bins) and sensor (0 lower, 1 upper), with the same track selection, slot assignment and simhit choice as
reco-hits/extract.py (lower: first lower simhit per bin) and stubs/extract_upper.py (upper: first upper simhit with a cluster, only in bins
with a lower simhit):
  truth [N,5] q/pca_pt, pca_eta, pca_phi, pca_dxy, pca_dz;  pt, pdg, event [N]
  sim [N,2,6,3] chosen simhit xyz;  cand [N,2,6,K,3] cluster xyz;  cov [N,2,6,K,6] xx xy yy zz yz zx;  radl [N,2,6,K]  (NaN padded)
  ncand [N,2,6] number of type-4 clusters of the simhit (may exceed K);  merged [N,2,6,K] cluster also holds simhits of another sim track
Samples: mu = muon gun (rows line up with reco_hits.npz / upper_hits.npz; event = entry number), tt = ttbar PU200 (bunch crossing 0,
q != 0, pT >= 1.9 GeV, any pdgId, >= 3 lower slots with a cluster).

Run on lnx4555 from claude_autorun/outerML:  ../venv/bin/python hls4ml/reco/reco-improve/extract.py mu|tt
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("extract", HERE.parent / "reco-hits" / "extract.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
K = 4
TT = "/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_ttbar_PU200.root"
BR = E.BR + ["simhit_isUpper", "sim_bunchCrossing", "sim_event", "ph2_simHitIdx", "simhit_simTrkIdx"]
SAMPLES = {"mu": (E.INPUT, 1000, "hits_mu.npz"), "tt": (TT, 4, "hits_tt.npz")}


def track(d, ev, i, tt):
    """Arrays of one track, or None when it is dropped."""
    S, C, V = np.full((2, E.N, 3), np.nan), np.full((2, E.N, K, 3), np.nan), np.full((2, E.N, K, 6), np.nan)
    R, M, n = np.full((2, E.N, K), np.nan), np.zeros((2, E.N, K), bool), np.zeros((2, E.N), int)
    g = lambda b: d[b][ev]

    def fill(s, k, h, cand):
        S[s, k] = g("simhit_x")[h], g("simhit_y")[h], g("simhit_z")[h]
        n[s, k] = len(cand)
        for a, j in enumerate(cand[:K]):
            C[s, k, a] = g("ph2_x")[j], g("ph2_y")[j], g("ph2_z")[j]
            V[s, k, a] = [g(f"ph2_{c}")[j] for c in E.COV]
            R[s, k, a] = g("ph2_radL")[j]
            M[s, k, a] = bool((g("simhit_simTrkIdx")[g("ph2_simHitIdx")[j]] != i).any())

    def cands(h, types):
        return [j for j, ty in zip(g("simhit_hitIdx")[h], types) if ty == E.HITTYPE]

    seen, useen = np.zeros(E.N, bool), np.zeros(E.N, bool)
    for h in g("sim_simHitIdx")[i]:  # lower, as reco-hits/extract.py
        types = g("simhit_hitType")[h]
        if (types[0] if len(types) else -1) != E.HITTYPE or g("simhit_isLower")[h] != 1:
            continue
        k = E.slot(g("simhit_x")[h], g("simhit_y")[h])
        if k < 0 or seen[k]:
            continue
        seen[k] = True
        fill(0, k, h, cands(h, types))
        if seen.all():
            break
    if tt and (n[0] > 0).sum() < 3:
        return None
    for h in g("sim_simHitIdx")[i]:  # upper, as stubs/extract_upper.py
        types = g("simhit_hitType")[h]
        if (types[0] if len(types) else -1) != E.HITTYPE or g("simhit_isUpper")[h] != 1:
            continue
        k = E.slot(g("simhit_x")[h], g("simhit_y")[h])
        if k < 0 or useen[k] or not seen[k]:
            continue
        cand = cands(h, types)
        if cand:
            useen[k] = True
            fill(1, k, h, cand)
    q = g("sim_q")[i]
    truth = [q / g("sim_pca_pt")[i], g("sim_pca_eta")[i], g("sim_pca_phi")[i], g("sim_pca_dxy")[i], g("sim_pca_dz")[i]]
    return truth, S, C, V, R, n, M


def main(name):
    path, step, out = SAMPLES[name]
    tt = name == "tt"
    t0, ev0, rows = time.time(), 0, []
    t = uproot.open(path)["trackingNtuple/tree"]
    print("branches present:", {b: b in t.keys() for b in BR})
    for d in t.iterate(BR, step_size=step, library="np"):
        for ev in range(len(d["sim_pdgId"])):
            for i in range(len(d["sim_pdgId"][ev])):
                q, pt, pdg = d["sim_q"][ev][i], d["sim_pt"][ev][i], d["sim_pdgId"][ev][i]
                if pt < E.PTCUT or q == 0 or (tt and d["sim_bunchCrossing"][ev][i] != 0) or (not tt and abs(pdg) != E.MUON):
                    continue
                r = track(d, ev, i, tt)
                if r:
                    rows.append((*r, pt, pdg, d["sim_event"][ev][i] if tt else ev0 + ev))
        ev0 += len(d["sim_pdgId"])
    f = list(zip(*rows))
    out_d = {k: np.array(v) for k, v in zip(("truth", "sim", "cand", "cov", "radl", "ncand", "merged", "pt", "pdg", "event"), f)}
    np.savez_compressed(HERE / out, **out_d)
    print(f"{name}: {len(rows)} tracks, {time.time() - t0:.0f} s")
    D = out_d
    for s, nm in enumerate(("lower", "upper")):
        present = ~np.isnan(D["sim"][:, s, :, 0])
        print(f"{nm}: present slots {present.sum()}, ncand > 1: {(D['ncand'][:, s][present] > 1).mean():.4f}")
    has = ~np.isnan(D["cand"][..., 0])
    print(f"merged fraction of candidates: {D['merged'][has].mean():.4f}")
    if tt:
        a = np.abs(D["pdg"])
        print("|pdgId|:", {k: int((a == k).sum()) for k in (11, 13, 211, 321, 2212)}, "other", int((~np.isin(a, (11, 13, 211, 321, 2212))).sum()))
        print(f"sim_event == 0: {(D['event'] == 0).mean():.4f}")
    else:
        check(D)


def check(D):
    base = HERE.parent
    R, U = np.load(base / "reco-hits/reco_hits.npz"), np.load(base / "stubs/upper_hits.npz")
    print("N equal:", len(D["truth"]) == len(R["truth"]) == len(U["truth"]))
    print("truth == reco_hits truth:", np.array_equal(D["truth"], R["truth"]), "| == upper truth:", np.array_equal(D["truth"], U["truth"]))
    for s, ref, nm in ((0, R["reco"], "lower"), (1, U["reco"], "upper")):
        ok = ref != E.SENTINEL
        mine = D["cand"][:, s, :, 0, :]
        print(f"{nm} cand[0] == reco where present:", np.array_equal(mine[ok], ref[ok]), "| NaN exactly where -999:", np.array_equal(np.isnan(mine), ~ok))
    ok = ~np.isnan(R["cov"])
    print("lower cov[0] == reco_hits cov where present:", np.array_equal(D["cov"][:, 0, :, 0][ok], R["cov"][ok]),
          "| cov NaN pattern equal:", np.array_equal(np.isnan(D["cov"][:, 0, :, 0]), ~ok))
    ok = ~np.isnan(U["cov"])
    print("upper cov[0] == upper_hits cov where present:", np.array_equal(D["cov"][:, 1, :, 0][ok], U["cov"][ok]))


if __name__ == "__main__":
    main(sys.argv[1])
