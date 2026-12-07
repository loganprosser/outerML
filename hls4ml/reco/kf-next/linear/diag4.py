import numpy as np, lin, lin2, oracle
te=lin.load("g17_0"); m=lin2.Lin2(wk=False)
tr=lin.load("tr_0"); m.train(tr,(tr["evt"]//7)%10!=0)
P1,pr,zs,eta,pat,_=m._s1(te)
d=te; n=len(P1); mk=d["mk"]>0
t0,z0_,C11,C12,C22=oracle.rho_cov(d,P1,pr,zs)
cols=[0,1,2,4]; steps=np.array([1e-3,1e-2,1e-3,0.05,0.1]); J=np.zeros((n,12,4))
for j,c in enumerate(cols):
    Q=P1.copy(); Q[:,c]+=steps[c]; t1,z1,*_=oracle.rho_cov(d,Q,pr,zs); J[:,:,j]=-np.concatenate([t1-t0,z1-z0_],1)/steps[c]
det=C11*C22-C12**2+1e-30; W11,W22,W12=[np.where(mk,x,0) for x in (C22/det,C11/det,-C12/det)]
Jt,Jz=J[:,:6],J[:,6:]
A=np.einsum('nsa,ns,nsb->nab',Jt,W11,Jt)+np.einsum('nsa,ns,nsb->nab',Jz,W22,Jz)+np.einsum('nsa,ns,nsb->nab',Jt,W12,Jz)+np.einsum('nsa,ns,nsb->nab',Jz,W12,Jt)
Cv=np.linalg.inv(A+1e-9*np.eye(4)); sphi=1e3*np.sqrt(Cv[:,2,2]); sz0=10*np.sqrt(Cv[:,3,3])
s2=lin2.sec2(eta,lin2.classes(te),P1[:,0],0.2,6)
hi=np.abs(P1[:,0])<0.01
print("overall sigma_phi mrad percentiles",np.percentile(sphi[hi],[10,50,90]).round(3),"sigma_z0 mm",np.percentile(sz0[hi],[10,50,90]).round(2))
u,c=np.unique(s2[hi],return_counts=True)
for k in u[np.argsort(-c)][:12]:
    q=hi&(s2==k); print(k,q.sum(),"phi %.3f [%.3f,%.3f]"%(np.median(sphi[q]),*np.percentile(sphi[q],[10,90])),"z0 %.2f [%.2f,%.2f]"%(np.median(sz0[q]),*np.percentile(sz0[q],[10,90])))
from evaluate_stubs import s68
Pl=m.predict(te); Po=oracle.step(te,P1,pr,zs,False); 
c,tl,dphi,d0,z0=Po.T; Po=np.stack([c,np.arcsinh(tl*zs),pr+dphi,d0,z0*zs],1)
P0=np.stack([P1[:,0],np.arcsinh(P1[:,1]*zs),pr+P1[:,2],P1[:,3],P1[:,4]*zs],1)
w=lambda a:(a+np.pi)%(2*np.pi)-np.pi
for nm,P in (("stage1",P0),("linear",Pl),("oracle",Po)):
    e=1e3*w(P[:,2]-te["phi"]); ez=10*(P[:,4]-te["z0h"])
    for lab,q in (("pt>=135 all",te["pt"]>=135),("top sector hi pT",(te["pt"]>=100)&np.isin(s2,[75207180,75207181,75207192,75207168,75207169,75207193]))):
        print(nm,lab,q.sum(),"phi %.4f  z0 %.3f | rms phi %.3f"%(s68(e[q]),s68(ez[q]),np.sqrt(np.mean(e[q]**2))))
print("by eta bin, pt>=135 (phi mrad, z0 mm) linear | oracle | n, frac sectors seen")
Pls=Pl
sizes=dict(zip(*np.unique(s2, return_counts=True)))
for e0 in np.arange(0,2.4,0.2):
    q=(te["pt"]>=135)&(np.abs(te["eta"])>=e0)&(np.abs(te["eta"])<e0+0.2)
    r=[]
    for P in (Pl,Po):
        e=1e3*w(P[:,2]-te["phi"]); ez=10*(P[:,4]-te["z0h"]); r+= [s68(e[q]),s68(ez[q])]
    print("eta %.1f n %d | %.3f %.2f | %.3f %.2f"%(e0,q.sum(),*r))
