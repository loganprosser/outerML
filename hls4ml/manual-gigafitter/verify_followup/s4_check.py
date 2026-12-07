import json, numpy as np
K=json.load(open('kf-reco/kf_reco.json'))
P=("d0","z0","phi","pt","eta")
print(K['refs'].keys()); print(K['rows'].keys())
print('plain', [K['refs']['plain']['s68'][f'{t}|all|all'] for t in P])
print('nn2 mean', [np.mean([K['refs'][f'nn2_s{s}']['s68'][f'{t}|all|all'] for s in range(1,6)]) for t in P])
for r in ('P+LUT','O5','O5+LUT','I2','I2+LUT'):
    R=K['rows'][r]
    print(r,[R['s68'][f'{t}|all|all'] for t in P], R['wtl']['plain']['all'], R['wtl']['nn2_seeds_mean'])
# O5 / plain per region, all pT
for reg in ('all','barrel','transition','endcap'):
    print(reg, [round(100*(K['rows']['O5']['s68'][f'{t}|{reg}|all']/K['refs']['plain']['s68'][f'{t}|{reg}|all']-1),2) for t in P])
# max per cell
rat=[(K['rows']['O5']['s68'][k]/v,k) for k,v in K['refs']['plain']['s68'].items() if k in K['rows']['O5']['s68'] and v==v and K['rows']['O5']['s68'][k]==K['rows']['O5']['s68'][k]]
rat.sort(); print('max cell', rat[-3:], 'min', rat[:2])
print(K['rows']['O5']['wtl']['plain'].keys())
