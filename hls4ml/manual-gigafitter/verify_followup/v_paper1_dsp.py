import json, math
R=json.load(open('results.json')); N=json.load(open('numbers.json')); S=json.load(open('results_seeds.json'))
FIT=392
def nets(n):
    if n=='deck5': return sum(i['dsp'] for i in R['info']['deck5'].values())
    t=0
    for p,i in R['info'][n].items():
        m=i['mults']; t+=math.ceil(m.get('nn1',0)*i['nhits']*22/108)+math.ceil(m.get('nn2',0)*22/108)+math.ceil(m.get('nn3',0)*22/108)
    return t
rule=lambda c: 5 if ('1' in c or '2' in c) else 1
for c in ['1','2','2w','3','12','13','23','123']:
    n=f'{c}|16x16|0.003'; nd=nets(n); f=rule(c)
    k=len(S['groups'][n]['seeds'])
    print(c,'nets',nd,'fits',f,'dsp',f*FIT+nd,'ens',k,k*(f*FIT+nd) if f>1 else FIT+k*nd,'numbers.json',N['single'][c]['dsp'], N['ens'].get(c,{}).get('dsp'))
    if c=='1': print(' info sample',{p:(i['mults'],i['nhits']) for p,i in R['info'][n].items()})
nd=nets('deck5'); print('deck',nd,FIT+nd, FIT+10*nd, N['single']['deck5']['dsp'], N['ens']['deck5']['dsp'], {p:i for p,i in list(R['info']['deck5'].items())[:2]})
