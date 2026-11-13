# {A,B}_dump.root -> cross_w.npz (one row per signal-muon crossing of an OT sensor, matched geometrically to the nearest rechit of that sensor),
#                    hits_w.npz (all rechits, with a flag/crossing index), stubs_w.npz
import uproot, numpy as np, pandas as pd
hcols = ['evt','detId','isBarrel','isLower','tilted','layer','ring','isPS','size','firstStrip','col','tpIdx','nTrk','nDigiLinked','ncols','nrows',
         'lx','ly','lx0','thick','pitchx','pitchy','tpFrac','exx','eyy','gx','gy','gz']
mcols = ['evt','detId','trk','ptype','proc','tpIdx','isBarrel','tofBin','ex','ey','ez','xx','xy','xz','dx','dy','dz','p','eloss']
H, M, T = [], [], []
for si, s in enumerate('AB'):
    f = uproot.open('%s_dump.root' % s)
    h = pd.DataFrame(f['rechits'].arrays(hcols, library='np')); h['sample'] = si; h['row'] = np.arange(len(h)); H.append(h)
    m = pd.DataFrame(f['musim'].arrays(mcols, library='np')); m['sample'] = si; M.append(m)
    t = pd.DataFrame(f['tps'].arrays(['evt','idx','pdgId','event','bx','pt','eta','phi','charge'], library='np')); t['sample'] = si; T.append(t)
    print(s, 'rechits', len(h), 'muon simhits', len(m), 'tps', len(t))
h = pd.concat(H, ignore_index=True); m = pd.concat(M, ignore_index=True); t = pd.concat(T, ignore_index=True)
h['hrow'] = np.arange(len(h))
# merge multiple simhits of the same muon on the same sensor (G4 steps): keep the longest path, count them
m['path'] = np.sqrt((m.xx-m.ex)**2 + (m.xy-m.ey)**2 + (m.xz-m.ez)**2)
g = m.groupby(['sample','evt','detId','trk'])
m['nstep'] = g['path'].transform('size')
m = m.sort_values('path', ascending=False).drop_duplicates(['sample','evt','detId','trk']).reset_index(drop=True)
m['xmid'] = (m.ex + m.xx) / 2; m['ymid'] = (m.ey + m.xy) / 2
m = m.merge(t.rename(columns={'idx':'tpIdx','pt':'tp_pt','eta':'tp_eta','phi':'tp_phi','charge':'tp_charge','pdgId':'tp_pdgId','event':'tp_event','bx':'tp_bx'}),
            on=['sample','evt','tpIdx'], how='left')
print('crossings', len(m), 'tp pdg', m.tp_pdgId.abs().value_counts().to_dict(), 'event0', (m.tp_event == 0).mean())
# candidates: all rechits on the same sensor
c = m.reset_index().merge(h.rename(columns={'tpIdx':'h_tpIdx'}), on=['sample','evt','detId'], how='left', suffixes=('', '_h'))
c['dist'] = (c.lx - c.xmid).abs()
ncand = c.groupby('index')['hrow'].count()
c = c.sort_values(['index', 'dist'])
best = c.drop_duplicates('index', keep='first').set_index('index')
second = c.groupby('index')['dist'].nth(1)
second = c.assign(r=c.groupby('index').cumcount()).query('r==1').set_index('index')['dist']
m['ncand'] = ncand.reindex(m.index).values
for col in ['hrow','size','firstStrip','col','ncols','nrows','lx','lx0','ly','exx','eyy','pitchx','pitchy','thick','isLower','tilted','isPS','layer','ring','nTrk','tpFrac','dist','h_tpIdx','gx','gy','gz','isBarrel_h']:
    m['h_' + col if col in ('hrow','size','firstStrip','col','ncols','nrows','lx','lx0','ly','exx','eyy','pitchx','pitchy','thick','isLower','tilted','isPS','layer','ring','nTrk','tpFrac','dist','gx','gy','gz') else col] = best[col].reindex(m.index).values if col in best else np.nan
m['dist2'] = second.reindex(m.index).values
m.drop(columns=[c for c in ['h_tpIdx','isBarrel_h'] if c in m.columns], inplace=True)
m['has_cluster'] = np.isfinite(m['h_size'])
print('crossings with >=1 cluster on the sensor', m.has_cluster.mean(), ' ncand dist', m.ncand.fillna(0).astype(int).value_counts().sort_index().to_dict())
m.to_pickle('cross_w.pkl')
h.to_pickle('hits_w.pkl')
# stubs
scol = ['evt','stubKey','accepted','genuine','tpIdx','isBarrel','layer','ring','isPS','tilted','rawBend','bendOffset','bendFE','bendBE']
for p in ['in_','out_']:
    scol += [p+x for x in ['detId','width','nhits','minRow','col','mpRow','mpCol','genuine','tpIdx','lx','pitchx']]
S = []
for si, s in enumerate('AB'):
    a = pd.DataFrame(uproot.open('%s_dump.root' % s)['stubs'].arrays(scol, library='np')); a['sample'] = si; S.append(a)
pd.concat(S, ignore_index=True).to_pickle('stubs_w.pkl'); print('stubs', sum(len(x) for x in S))
