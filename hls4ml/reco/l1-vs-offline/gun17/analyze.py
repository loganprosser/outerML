# python3 analyze.py  (inside CMSSW env, cwd=gun17) -> results.json
import ROOT, numpy as np, json, os, math
ROOT.gROOT.SetBatch(True)
BINS = [(2,5),(5,10),(10,30),(30,65),(65,100),(100,135),(135,1e9)]
def sig(x):
    if len(x) < 5: return None
    lo, hi = np.percentile(x, [15.87, 84.13]); return float((hi-lo)/2)
def stats(x, scale):
    x = np.asarray(x)*scale
    return dict(n=int(len(x)), sigma=sig(x), median=float(np.median(x)) if len(x) else None)
def wrap(d): return (d+math.pi)%(2*math.pi)-math.pi
def load(fn):
    f = ROOT.TFile.Open(fn); t = f.Get("L1TrackNtuple/eventTree")
    tp = {k:[] for k in ["pt","eta","phi","z0","d0","pdg","nmatch","mpt","meta","mphi","mz0","md0","mchi"]}
    tr = {k:[] for k in ["pt","eta","phi","z0","d0","fake","mpdg","mpt","meta","mphi","mz0","md0","nstub"]}
    ntrk = 0
    for e in t:
        for i in range(len(e.tp_pt)):
            tp["pt"].append(e.tp_pt[i]); tp["eta"].append(e.tp_eta[i]); tp["phi"].append(e.tp_phi[i])
            tp["z0"].append(e.tp_z0[i]); tp["d0"].append(e.tp_d0[i]); tp["pdg"].append(e.tp_pdgid[i]); tp["nmatch"].append(e.tp_nmatch[i])
            tp["mpt"].append(e.matchtrk_pt[i]); tp["meta"].append(e.matchtrk_eta[i]); tp["mphi"].append(e.matchtrk_phi[i])
            tp["mz0"].append(e.matchtrk_z0[i]); tp["md0"].append(e.matchtrk_d0[i]); tp["mchi"].append(e.matchtrk_chi2_dof[i])
        for i in range(len(e.trk_pt)):
            ntrk += 1
            for k,b in [("pt","trk_pt"),("eta","trk_eta"),("phi","trk_phi"),("z0","trk_z0"),("d0","trk_d0"),("fake","trk_fake"),
                        ("mpdg","trk_matchtp_pdgid"),("mpt","trk_matchtp_pt"),("meta","trk_matchtp_eta"),("mphi","trk_matchtp_phi"),
                        ("mz0","trk_matchtp_z0"),("md0","trk_matchtp_d0"),("nstub","trk_nstub")]:
                tr[k].append(getattr(e,b)[i])
    return {k:np.array(v) for k,v in tp.items()}, {k:np.array(v) for k,v in tr.items()}, ntrk, t.GetEntries()
def res(pt, eta, phi, z0, d0, tpt, teta, tphi, tz0, td0, has_d0):
    r = dict(z0_mm=stats(z0-tz0, 10.), phi_mrad=stats(wrap(phi-tphi), 1e3), eta=stats(eta-teta, 1.),
             pt_rel_pct=stats(pt/tpt-1, 100.))
    if has_d0: r["d0_um"] = stats(d0-td0, 1e4)
    return r
def binned(name, sel_pt, tpt, teta, fn):
    out = {}
    for reg, rm in [("all", np.abs(teta)<2.5), ("barrel_abseta<0.9", np.abs(teta)<0.9)]:
        out[reg] = {}
        for lo,hi in BINS:
            m = rm & (sel_pt>=lo) & (sel_pt<hi); out[reg]["%g-%s"%(lo,"inf" if hi>1e8 else "%g"%hi)] = fn(m)
        out[reg]["all_tracks"] = fn(rm)
    return out
R = {}
for sample in "AB":
    for algo in ["HYBRID","HYBRID_DISPLACED"]:
        for loose in [0,1]:
            tag = algo + ("_looseTP" if loose else "")
            fn = "ntuple_%s_%s.root" % (sample, tag)
            if not os.path.exists(fn): continue
            tp, tr, ntrk, nev = load(fn)
            has_d0 = algo == "HYBRID_DISPLACED"
            tp_mu = np.abs(tp["pdg"])==13
            key = "%s/%s" % (sample, tag); R[key] = dict(n_events=nev, n_l1_tracks_total=ntrk, n_tp_mu=int(tp_mu.sum()))
            # efficiency: TP with >=1 loose-genuine matched L1 track / TPs
            eff = {}
            for reg, rm in [("all", np.abs(tp["eta"])<2.5), ("barrel_abseta<0.9", np.abs(tp["eta"])<0.9)]:
                eff[reg] = {}
                for lo,hi in BINS+[(0,1e9)]:
                    m = tp_mu & rm & (tp["pt"]>=lo) & (tp["pt"]<hi)
                    k = "%g-%s"%(lo,"inf" if hi>1e8 else "%g"%hi) if lo>0 else "all"
                    n, p = int(m.sum()), int((m & (tp["nmatch"]>0)).sum())
                    eff[reg][k] = dict(n_tp=n, n_matched=p, eff=(p/n if n else None), err=(math.sqrt(p/n*(1-p/n)/n) if n else None))
            R[key]["efficiency"] = eff
            # (1) per-TP best chi2/dof matched track (matchtrk_*) vs TP truth
            ok = tp_mu & (tp["nmatch"]>0) & (tp["mpt"]>0)
            g = {k:v[ok] for k,v in tp.items()}
            R[key]["per_TP_best_match"] = binned(key, g["pt"], g["pt"], g["eta"],
                lambda m: res(g["mpt"][m],g["meta"][m],g["mphi"][m],g["mz0"][m],g["md0"][m],g["pt"][m],g["eta"][m],g["phi"][m],g["z0"][m],g["d0"][m],has_d0)) if not loose else None
            # (2) all L1 tracks with trk_fake==1 (matched to primary TP) and |pdg|==13, vs matched TP truth
            ok = (tr["fake"]==1) & (np.abs(tr["mpdg"])==13)
            h = {k:v[ok] for k,v in tr.items()}
            R[key]["all_primary_matched_tracks"] = binned(key, h["mpt"], h["mpt"], h["meta"],
                lambda m: res(h["pt"][m],h["eta"][m],h["phi"][m],h["z0"][m],h["d0"][m],h["mpt"][m],h["meta"][m],h["mphi"][m],h["mz0"][m],h["md0"][m],has_d0)) if not loose else None
            R[key]["n_primary_matched_tracks"] = int(ok.sum())
            R[key]["n_tp_with_match"] = int(((tp["nmatch"]>0)&tp_mu).sum())
            R[key]["n_tp_with_gt1_match"] = int(((tp["nmatch"]>1)&tp_mu).sum())
            R[key]["n_fake_tracks(trk_fake==0)"] = int((tr["fake"]==0).sum())
json.dump(R, open("results.json","w"), indent=1)
print("wrote results.json", list(R))
