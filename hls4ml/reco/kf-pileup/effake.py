"""kf-pileup: efficiency vs fake rate when cutting on a track-quality variable (cluster via runpy.sh; numpy only).
Definitions (L1TrackNtupleMaker.cc / L1TrackNtupleMaker_cfi.py of CMSSW_17_0_0, TrackFindingTracklet/test):
 denominator TPs: primary interaction (eventId.event == 0, bx 0), charged, pT > 1.9 GeV (TP_minPt), |eta| < 2.5 (TP_maxEta), |z0 helix| < 30 cm (TP_maxZ0), >= 1 TTCluster,
   >= 4 stubs in >= 4 layers/disks (TP_minNStub = TP_minNStubLayer = 4); species: |pdgId| 13 (MyProcess 13, muon gun), |pdgId| 211 with lxy < 1 cm (MyProcess 6, ttbar pions; all charged with lxy < 1 cm shown too).
 track: >= 4 stubs (L1Tk_minNStub), pT > 2 GeV and |eta| < 2.4 (offline plotting macro cuts; same for numerator and fakes).
 matched track = TTTrackAssociator loosely genuine (the maker's findTTTrackPtrs(tp)); efficiency = denominator TPs with >= 1 selected matched track / denominator TPs.
 fake (trk_fake == 0 in the maker) = selected track with no matched TP (neither genuine nor loosely genuine); trk_fake == 2 = matched to a pileup TP (event > 0), reported separately.
 fake rate = fakes / selected tracks (fraction); also fakes per event.  A cut keeps tracks with quality value <= t (lower = better).
Event bootstrap = Poisson(1) event weights."""
import numpy as np


def tp_masks(P):
    lxy = np.hypot(P["tp_vx"], P["tp_vy"])
    base = (P["tp_event"] == 0) & (P["tp_bx"] == 0) & (P["tp_pt"] > 1.9) & (np.abs(P["tp_eta"]) < 2.5) & (np.abs(P["tp_z0_helix"]) < 30) & (P["tp_nClusTP"] >= 1) & (P["tp_nStubTP"] >= 4) & (P["tp_nLayTP"] >= 4)
    a = np.abs(P["tp_pdgId"])
    return {"mu": base & (a == 13), "pi": base & (a == 211) & (lxy < 1), "charged": base & (lxy < 1)}


def curves(P, tpmask, coll, values, B=100, seed=3, targets=(0.99, 0.98, 0.95, 0.90)):
    """values: dict name -> quality value per track (len = all tracks; lower is better; NaN = never selected).  -> dict name -> summary"""
    key = lambda e, i: e.astype(np.int64) * (1 << 24) + i.astype(np.int64)
    ev_all = np.unique(P["tr_evt"])
    eidx = lambda e: np.searchsorted(ev_all, e)
    ne = len(ev_all)
    tpk = key(P["tp_evt"], P["tp_idx"])
    den = np.flatnonzero(tpmask)
    dk = tpk[den]
    od = np.argsort(dk)
    dk_s, den_s = dk[od], den[od]
    sel = (P["tr_coll"] == coll) & (P["tr_ns"] >= 4) & (P["tr_pt"] > 2) & (np.abs(P["tr_eta"]) < 2.4)
    ti = np.flatnonzero(sel)
    tpi = P["tr_tpIdx"][ti]
    matched = (tpi >= 0) & (P["tr_looselyGenuine"][ti] == 1)
    tk = key(P["tr_evt"][ti], np.maximum(tpi, 0))
    # match to TP table row
    pos = np.searchsorted(tpk, tk)  # tpk not sorted: use dict via sorted
    sk = np.argsort(tpk)
    pos = np.searchsorted(tpk[sk], tk)
    pos = np.minimum(pos, len(sk) - 1)
    found = matched & (tpk[sk][pos] == tk)
    trow = np.where(found, sk[pos], -1)
    is_fake = ~matched
    is_pu = matched & ~(found & (P["tp_event"][np.maximum(trow, 0)] == 0))
    in_den = np.zeros(len(ti), bool)
    dpos = np.searchsorted(dk_s, tk)
    dpos = np.minimum(dpos, max(len(dk_s) - 1, 0))
    in_den = matched & (len(dk_s) > 0) & (dk_s[dpos] == tk) & found
    den_ev = eidx(P["tp_evt"][den_s])
    tr_ev = eidx(P["tr_evt"][ti])
    rng = np.random.default_rng(seed)
    W = np.vstack([np.ones(ne)] + [rng.poisson(1.0, ne).astype(float) for _ in range(B)])
    out = {}
    for name, v in values.items():
        vt = v[ti]
        ok = np.isfinite(vt)
        # per denominator TP: best (lowest) value among its matched tracks
        best = np.full(len(den_s), np.inf)
        m = in_den & ok
        np.minimum.at(best, dpos[m], vt[m])
        thr = np.unique(np.quantile(vt[ok], np.linspace(0, 1, 801))) if ok.any() else np.array([])

        def pre(v, ev):
            o = np.argsort(v, kind="stable")
            return v[o], ev[o], np.searchsorted(v[o], thr, side="right")

        A, Fk, Pu, Ef = pre(vt[ok], tr_ev[ok]), pre(vt[ok & is_fake], tr_ev[ok & is_fake]), pre(vt[ok & is_pu], tr_ev[ok & is_pu]), pre(best[np.isfinite(best)], den_ev[np.isfinite(best)])

        def cnt(X, w):
            c = np.r_[0.0, np.cumsum(w[X[1]])]
            return c[X[2]]

        def tab(w):
            e = cnt(Ef, w) / max((w[den_ev]).sum(), 1e-9)
            ntr, nf, npu = cnt(A, w), cnt(Fk, w), cnt(Pu, w)
            return e, nf / np.maximum(ntr, 1e-9), npu / np.maximum(ntr, 1e-9), nf / w.sum(), ntr / w.sum()
        res = [tab(W[b]) for b in range(len(W))]
        e0, f0, p0, fpe0, ntr0 = res[0]
        s = dict(n_tp=int(len(den_s)), n_tracks=int(ok.sum()), n_fake=int((ok & is_fake).sum()), n_pu=int((ok & is_pu).sum()), eff_max=float(e0[-1]), fake_frac_nocut=float(f0[-1]), pu_frac_nocut=float(p0[-1]),
                 tracks_per_event_nocut=float(ntr0[-1]), fakes_per_event_nocut=float(fpe0[-1]), curve=dict(thr=thr[::8].tolist(), eff=e0[::8].tolist(), fake=f0[::8].tolist(), pu=p0[::8].tolist()), at={})
        for tg in targets:
            vals = []
            for (e, f, p, fpe, ntr) in res:
                tgt = tg * e[-1]
                i = np.flatnonzero(e >= tgt)
                vals.append((f[i[0]], fpe[i[0]], ntr[i[0]], e[i[0]]) if len(i) else (np.nan,) * 4)
            vv = np.array(vals)
            lo, hi = np.nanpercentile(vv[1:, 0], [2.5, 97.5]) if B else (np.nan, np.nan)
            s["at"][f"{tg:g}"] = dict(eff=float(vv[0, 3]), fake_frac=float(vv[0, 0]), fake_lo=float(lo), fake_hi=float(hi), fakes_per_event=float(vv[0, 1]), tracks_per_event=float(vv[0, 2]))
        out[name] = s
    return out
