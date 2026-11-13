import ROOT,numpy as np
from Configuration.AlCa.autoCond import autoCond
print("GT phase2_realistic_T35 =", autoCond['phase2_realistic_T35'], "| _13TeV =", autoCond['phase2_realistic_T35_13TeV'])
for s in "AB":
    f=ROOT.TFile("ntuple_%s_HYBRID_looseTP.root"%s);t=f.Get("L1TrackNtuple/eventTree")
    pt=[];eta=[];z=[]
    for e in t: pt+=list(e.tp_pt);eta+=list(e.tp_eta);z+=list(e.tp_z0_prod)
    print(s,"TP pt min/max %.2f %.2f eta min/max %.2f %.2f; std(z_prod)=%.2f cm"%(min(pt),max(pt),min(eta),max(eta),np.std(z)))
