import numpy as np, run_emulate as RE, run_fits as RF, stubs_lib as SL
J, sel = RE.jobs("test_disp"); f=[]
for j in J[:300]:
    P, Cv, S, M, _, low, ff = RF.prepare(j[:7])
    ent=[(s,k) for s in range(2) for k in range(6) if not np.isnan(j[0][s,k,0,0])]; ix={e:i for i,e in enumerate(ent)}
    for k in range(6):
        if (0,k) in ix and (1,k) in ix:
            n,u,v=SL.axes(Cv[ix[(0,k)]][0]); p=SL.pitch(Cv[ix[(0,k)]][0])[0]/2
            f.append(((P[ix[(1,k)]][0]-P[ix[(0,k)]][0])@u/p))
f=np.array(f); fr=np.abs(f-np.round(f)); print("n",len(f),"|D-round(D)| quantiles 50,90,99,max:",np.percentile(fr,[50,90,99,100]),"frac<1e-3",(fr<1e-3).mean())
