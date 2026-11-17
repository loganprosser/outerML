import sys, uproot, numpy as np
for fn in sys.argv[1:]:
    f=uproot.open(fn); print(fn, {k:f[k].num_entries for k in f.keys()})
    t=f['tracks'].arrays(library='np')
    if len(t['evt']):
        for c in np.unique(t['coll']):
            m=t['coll']==c
            print(' coll',c,'ntracks',m.sum(),'events',np.unique(t['evt']), 'genuine',(t['genuine'][m]==1).sum(),'LG',(t['looselyGenuine'][m]==1).sum(),'nstub mean',t['nstub'][m].mean(),'chi2red med',np.median(t['chi2red'][m]),'mva1 range',t['mva1'][m].min(),t['mva1'][m].max(),'chi2 med',np.median(t['chi2'][m]), 'bendred med',np.median(t['chi2bendred'][m]))
    s=f['stubs'].arrays(library='np'); print(' stubs',len(s['evt']),'accepted',(s['accepted']==1).sum(), 'in tracks (prompt)',s['usedPrompt'].sum())
    p=f['tps'].arrays(library='np'); print(' tps',len(p['evt']),'event0',(p['event']==0).sum(),'sigmu',((p['event']==0)&(abs(p['pdgId'])==13)).sum(), 'nStub med sig', np.median(p['nStubTP'][p['event']==0]))
