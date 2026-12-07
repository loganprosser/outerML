"""diagnostic: one weighted Gauss-Newton step from the stage-1 reference with per-muon error ellipses (what the trained constants try to approximate)"""
import sys, numpy as np, lin, lin2
from dev import rep
wrap=lin2.wrap
def rho_cov(d,P,pr,zs):
    R=lin2.resid(d,P,pr,zs); n=len(R); t=R[:,:6]; dz=R[:,6:]
    h=d["hl"].astype(float); ph=np.arctan2(h[...,1],h[...,0])
    tl=P[:,1][:,None]; nrm=np.sqrt(1+tl**2)
    e1=np.stack([-np.sin(ph),np.cos(ph),0*ph],-1)
    e2=np.stack([-tl*np.cos(ph),-tl*np.sin(ph),np.ones_like(ph)],-1)/nrm[...,None]
    e2[...,2]*=zs[:,None]  # z folded: the stub z sign is flipped back, e2.z -> *zs, horizontal part unchanged? (applies to the z component only)
    U=d["U"].astype(float); lam=d["lam"].astype(float)
    a=np.einsum('nsij,nsi->nsj',U,e1); b=np.einsum('nsij,nsi->nsj',U,e2)
    C11=(lam*a*a).sum(-1); C22=(lam*b*b).sum(-1); C12=(lam*a*b).sum(-1)
    return t, dz/nrm, C11, C12, C22
def step(d,P1,pr,zs,free):
    n=len(P1); mk=d["mk"]>0
    t0,z0_,C11,C12,C22=rho_cov(d,P1,pr,zs)
    cols=[0,1,2,3,4] if free else [0,1,2,4]
    J=np.zeros((n,12,len(cols)))
    steps=np.array([1e-3,1e-2,1e-3,0.05,0.1])
    for j,c in enumerate(cols):
        Q=P1.copy(); Q[:,c]+=steps[c]
        t1,z1,*_=rho_cov(d,Q,pr,zs)
        J[:,:,j]=-np.concatenate([t1-t0,z1-z0_],1)/steps[c]   # d(model)/dp  (resid = data - model)
    r=np.concatenate([t0,z0_],1)
    # W per stub 2x2 -> 12x12 block structure: indices (i, i+6)
    det=C11*C22-C12**2+1e-30
    W11,W22,W12=C22/det,C11/det,-C12/det
    m=mk
    W11,W22,W12=[np.where(m,x,0) for x in (W11,W22,W12)]
    Jt,Jz=J[:,:6],J[:,6:]; rt,rz=r[:,:6],r[:,6:]
    A=np.einsum('nsa,ns,nsb->nab',Jt,W11,Jt)+np.einsum('nsa,ns,nsb->nab',Jz,W22,Jz)+np.einsum('nsa,ns,nsb->nab',Jt,W12,Jz)+np.einsum('nsa,ns,nsb->nab',Jz,W12,Jt)
    b=np.einsum('nsa,ns,ns->na',Jt,W11,rt)+np.einsum('nsa,ns,ns->na',Jz,W22,rz)+np.einsum('nsa,ns,ns->na',Jt,W12,rz)+np.einsum('nsa,ns,ns->na',Jz,W12,rt)
    A+=1e-9*np.eye(len(cols))
    dp=np.linalg.solve(A,b[...,None])[...,0]
    P=P1.copy(); P[:,cols]+=dp
    return P
if __name__=="__main__":
    mode=sys.argv[1]
    tr=lin.load("tr_0" if mode=="beam" else "w_1"); te=lin.load("g17_0" if mode=="beam" else "g17_1")
    keep=((tr["evt"]//7)%10!=0)
    m=lin2.Lin2().train(tr,keep)
    P1,pr,zs,eta,pat,_=m._s1(te)
    for it in range(2):
        P=step(te,P1,pr,zs,mode!="beam")
        c,tl,dphi,d0,z0=P.T
        out=np.stack([c,np.arcsinh(tl*zs),pr+dphi,d0,z0*zs],1)
        rep(te,out,"oracle GN steps %d"%(it+1),("pt","z0","phi","eta") if mode=="beam" else ("d0",))
        P1=P
