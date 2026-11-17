import pickle, numpy as np
G17="/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits/"
J=pickle.load(open(G17+"jobs_A.pkl","rb"))
for c in (0,1):
    pt=np.array([j["off"][c]["pt"] for j in J if c in j["off"]]); eta=np.array([j["off"][c]["eta"] for j in J if c in j["off"]])
    phi=np.array([j["off"][c]["phi"] for j in J if c in j["off"]]); z0=np.array([j["off"][c]["z0"] for j in J if c in j["off"]]); d0=np.array([j["off"][c]["d0"] for j in J if c in j["off"]])
    def step(v, name):
        u=np.unique(np.round(v,9)); d=np.diff(u); d=d[d>1e-9]
        print(c,name,"n unique",len(u),"min diff",d.min(),"median diff",np.median(d))
    step(1/pt,"1/pt"); step(np.sinh(eta),"tanL"); step(phi,"phi"); step(z0,"z0"); print("d0 uniq",np.unique(d0)[:5], len(np.unique(d0)))
    print("z0/k frac", np.unique(np.round((z0/0.05859375)%1,3))[:5], "d0 unique", np.unique(d0)[:6])
    # rinv with IPR
    r=0.01*0.299792458*3.8112/pt
    ur=np.unique(r); dd=np.diff(ur); dd=dd[dd>1e-10]; print("rinv diffs", np.sort(dd)[:5], np.median(dd))
    for st in (np.median(dd), np.min(dd)):
        print("step",st,"frac of r/step", np.round((r[:6]/st)%1,3))
