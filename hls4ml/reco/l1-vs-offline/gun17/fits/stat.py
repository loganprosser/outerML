import pickle, numpy as np
for n in "AB":
    jobs=pickle.load(open(f"/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits/jobs_{n}.pkl","rb"))
    ns=np.array([len(np.unique(j['hits']['stack'])) for j in jobs]); nh=np.array([len(j['hits']['P']) for j in jobs])
    print(n,"stacks quantiles 5,50,90,95,99,max",np.percentile(ns,[5,50,90,95,99,100]),"frac>8",(ns>8).mean(),"frac>10",(ns>10).mean(),"hits",np.percentile(nh,[50,95,99,100]))
    # hits at radii: how many per radius bin 
    j=[j for j in jobs if len(np.unique(j['hits']['stack']))>12][:2]
    for jj in j:
        P=jj['hits']['P']; r=np.hypot(P[:,0],P[:,1]); print(" pt",jj['pt'],"eta",jj['eta'],"r sorted",np.round(np.sort(r)[:40],0))
