"""export.py ntuple_X.root out.npz  (CMSSW python: ROOT+numpy). One row per TP (muons, as stored by L1TrackNtupleMaker): event, tp truth, best-chi2 matched track."""
import sys
import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
f = ROOT.TFile.Open(sys.argv[1])
t = f.Get("L1TrackNtuple/eventTree")
K = ["pt", "eta", "phi", "z0", "d0"]
rows = {k: [] for k in ["evt", "pdg", "nmatch"] + ["tp_" + k for k in K] + ["m_" + k for k in K] + ["m_nstub", "m_chi2dof"]}
ntrk, nfake = 0, 0
for ie, e in enumerate(t):
    for i in range(len(e.tp_pt)):
        rows["evt"].append(ie); rows["pdg"].append(e.tp_pdgid[i]); rows["nmatch"].append(e.tp_nmatch[i])
        for k in K:
            rows["tp_" + k].append(getattr(e, "tp_" + k)[i]); rows["m_" + k].append(getattr(e, "matchtrk_" + k)[i])
        rows["m_nstub"].append(e.matchtrk_nstub[i]); rows["m_chi2dof"].append(e.matchtrk_chi2_dof[i])
    ntrk += len(e.trk_pt)
    nfake += sum(1 for i in range(len(e.trk_fake)) if e.trk_fake[i] == 0)
np.savez_compressed(sys.argv[2], ntrk=ntrk, nfake=nfake, nev=t.GetEntries(), **{k: np.array(v) for k, v in rows.items()})
print(sys.argv[1], t.GetEntries(), "events", len(rows["evt"]), "TP rows", ntrk, "tracks", nfake, "fake(trk_fake==0)")
