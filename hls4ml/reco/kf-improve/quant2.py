import pickle, numpy as np
G17="/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits/"
J=pickle.load(open(G17+"jobs_A.pkl","rb"))+pickle.load(open(G17+"jobs_B.pkl","rb"))
pt=np.array([j["off"][0]["pt"] for j in J if 0 in j["off"]]); eta=np.array([j["off"][0]["eta"] for j in J if 0 in j["off"]])
# rinv = X/pt on grid step with centres at (i+0.5)*step
best=None
for X in np.linspace(0.01138,0.01146,401):
    r=X/pt
    for st in np.linspace(1.0440e-6,1.0470e-6,61):
        f=(r/st-0.5)%1; z=np.abs(np.mean(np.exp(2j*np.pi*f)))
        if best is None or z>best[0]: best=(z,X,st)
print("rinv grid: coherence",best)
tl=np.sinh(eta); print("tanL grid check (step 1/512, centre .5): coherence", abs(np.mean(np.exp(2j*np.pi*((tl*512-0.5)%1)))))
for off in (0.0,0.5): print("tanL offset",off, abs(np.mean(np.exp(2j*np.pi*((tl*512-off)%1)))))
