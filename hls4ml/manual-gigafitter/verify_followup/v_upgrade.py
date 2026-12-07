import json, math, numpy as np
J=lambda p: json.load(open(p))
U,UN,E=J('upgrade/results_upgrade.json'),J('upgrade/results_nets.json'),J('recipe/recipe.json')
print('--skipped')
tot=0
for c,v in UN['runs'].items():
    for t,ss in v.items():
        for s,x in ss.items():
            if x['skipped']: print(c,t,s,x['skipped'],x['steps']); tot+=x['skipped']
print('total',tot, 'n runs', sum(len(ss) for v in UN['runs'].values() for ss in v.values()))
PAR=("d0","z0","phi","pt","eta")
def srow(R,k):
    r=R['rows'][k]
    if r.get('s68_seeds'):
        return {t: np.mean([r['s68_seeds'][str(s)][f'{t}|all|all'] for s in r['seeds']]) for t in PAR}
    return {t:r['s68'][f'{t}|all|all'] for t in PAR}
for R,k in [(U,'U0'),(U,'NN2'),(U,'U1'),(U,'U2L'),(U,'U2'),(U,'U3'),(UN,'U2F'),(U,'U4b'),(UN,'U2 + NN2'),(UN,'U2 + all three'),(U,'limit'),(UN,'U3F'),(UN,'U2'),(UN,'U3')]:
    print(k, {t:round(v,4) for t,v in srow(R,k).items()})
def wm(d): return {k: np.mean([x['all'][k] for x in d.values()]) for k in 'WTL'}
for k in U['wtl']:
    if '|vs|' in k: 
        try: print('U',k,wm(U['wtl'][k]))
        except Exception as e: print('U',k,'?',str(U['wtl'][k])[:200])
for k in UN['wtl']:
    try: print('UN',k,wm(UN['wtl'][k]))
    except Exception as e: print('UN',k,'?',str(UN['wtl'][k])[:200])
print('E wtl_mean keys',[k for k in E.get('wtl_mean',{})])
for k in E.get('wtl_mean',{}):
    if 'U3' in k or 'U2F' in k: print(k,E['wtl_mean'][k]['all'] if 'all' in E['wtl_mean'][k] else E['wtl_mean'][k])
# DSP
n=UN['info']['all three']['nhits']
nn1=math.ceil(576*n*22/108); nn2=math.ceil(2704*22/108); nn3=math.ceil(2368*22/108)
print('nets', nn1,nn2,nn3)
fit=lambda h,st: math.ceil((150*h+60)*st*22/108)
print('U0',fit(6,2),'U1',fit(12,2),'U2 3 steps 12',fit(12,3),'U2L',fit(6,3),'U4',fit(9,3),'U4b',fit(15,3))
print('U2+NN2',5*1137+5*nn2,'U2+all3',5*1137+5*(nn1+nn2+nn3))
