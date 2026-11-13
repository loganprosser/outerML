# Cluster-width ground truth on the 17_0_0 muon gun (simhit truth). Reads cross_w.pkl / hits_w.pkl / stubs_w.pkl, writes results_width.json + tables_width.md
import numpy as np, json
import pandas as pd
C = pd.read_pickle('cross_w.pkl'); Hh = pd.read_pickle('hits_w.pkl'); SS = pd.read_pickle('stubs_w.pkl')
S = {c: SS[c].values for c in SS.columns}
R = {}
n_cross = len(C)
R['crossings'] = dict(total=int(n_cross), no_cluster_on_sensor=float((~C.has_cluster).mean()), multi_step=float((C.nstep > 1).mean()),
                      one_cluster=float((C.ncand == 1).mean()), two_or_more_clusters=float((C.ncand >= 2).mean()),
                      nearest_cluster_gt_300um=float((C.h_dist > 0.03).mean()), nearest_cluster_gt_1mm=float((C.h_dist > 0.1).mean()))
C = C[C.has_cluster].reset_index(drop=True)
D = {'size': C.h_size.values, 'isPS': C.h_isPS.values, 'ncols': C.h_ncols.values, 'isBarrel': C.isBarrel.values, 'tilted': C.h_tilted.values, 'isLower': C.h_isLower.values,
     'lx': C.h_lx.values, 'lx0': C.h_lx0.values, 'pitchx': C.h_pitchx.values, 'thick': C.h_thick.values, 'sample': C['sample'].values, 'tp_pt': C.tp_pt.values, 'tp_eta': C.tp_eta.values}
m = np.ones(len(C), bool); mu = m
D['has_sh'] = m
xsim = C.xmid.values
res = (D['lx'] - xsim) * 1e4                                                    # um, reco hit (Lorentz corrected) - muon simhit mid-plane
res0 = (D['lx0'] - xsim) * 1e4                                                  # um, cluster centre without Lorentz correction
tan = np.abs(C.dx.values / C.dz.values)
single = (C.ncand.values == 1)                                                  # only one cluster on that sensor: no matching ambiguity
pitch = D['pitchx'] * 1e4
W = np.minimum(D['size'], 5)
typ = np.where(D['isPS'] == 0, 0, np.where(D['ncols'] == 32, 1, 2))            # 0 2S, 1 PS macro-pixel (lower), 2 PS strip (upper)
tn = ['2S', 'PS-p (macro-pixel)', 'PS-s (strip)']
geo = np.where(D['isBarrel'] == 0, 2, np.where(D['tilted'] == 1, 1, 0)); gn = ['barrel flat', 'barrel tilted', 'endcap']
aeta = np.abs(D['tp_eta']); pt = D['tp_pt']
etab = [0, 0.5, 1.0, 1.5, 2.0, 2.4]; ptb = [(0, 30), (30, 65), (65, 100), (100, 135), (135, 1e9)]
R['counts'] = dict(crossings_with_cluster=int(len(m)), rechits_total=int(len(Hh)))
def fr(sel):
    n = sel.sum()
    return [int(n)] + [float((W[sel] == k).mean()) if n else None for k in (1, 2, 3, 4, 5)]
def s68(a):
    a = a[np.isfinite(a)]
    if len(a) < 20: return None
    p = np.percentile(a, [15.87, 84.13]); return float((p[1] - p[0]) / 2)
# 2. fractions
F = {}
for t in range(3):
    F[tn[t]] = {'all': fr(m & (typ == t))}
    for g in range(3):
        if ((typ == t) & (geo == g) & m).sum(): F[tn[t]][gn[g]] = fr(m & (typ == t) & (geo == g))
    for sens, nm in ((1, 'lower'), (0, 'upper')):
        if ((typ == t) & (D['isLower'] == sens) & m).sum(): F[tn[t]]['sensor ' + nm] = fr(m & (typ == t) & (D['isLower'] == sens))
    for i in range(len(etab) - 1):
        sel = m & (typ == t) & (aeta >= etab[i]) & (aeta < etab[i + 1])
        if sel.sum() > 100: F[tn[t]]['|eta| %.1f-%.1f' % (etab[i], etab[i + 1])] = fr(sel)
    for lo, hi in ptb:
        sel = m & (typ == t) & (pt >= lo) & (pt < hi)
        if sel.sum() > 100: F[tn[t]]['pT %d-%s GeV' % (lo, 'inf' if hi > 1e8 else hi)] = fr(sel)
R['width_fractions'] = F   # [N, f1, f2, f3, f4, f>=5]
# 3. resolution
def stats(sel, r=res):
    a = r[sel]
    if len(a) < 20: return None
    pp = np.percentile(a, [0.5, 15.87, 50, 84.13, 99.5])
    pi = np.median(pitch[sel])
    return dict(N=int(len(a)), mean=float(a.mean()), median=float(pp[2]), s68=float((pp[3] - pp[1]) / 2), rms=float(a.std()),
                rms_clip=float(a[np.abs(a - pp[2]) < 5 * pi].std()), tail_gt3pitch=float((np.abs(a - pp[2]) > 3 * pi).mean()), tail_gt1pitch=float((np.abs(a - pp[2]) > pi).mean()),
                p995_abs=float(np.percentile(np.abs(a - pp[2]), 99.5)), pitch_um=float(pi), s68_over_pitch12=float((pp[3] - pp[1]) / 2 / (pi / np.sqrt(12))))
Rr = {}
for t in range(3):
    for w in range(1, 6):
        Rr['%s w%s' % (tn[t], w if w < 5 else '>=5')] = stats(m & (typ == t) & (W == w))
    Rr['%s all' % tn[t]] = stats(m & (typ == t))
R['resolution_by_width'] = Rr
Rs1 = {}
for t in range(3):
    for w in range(1, 6):
        Rs1['%s w%s' % (tn[t], w if w < 5 else '>=5')] = stats(m & single & (typ == t) & (W == w))
R['resolution_single_cluster_only'] = Rs1
R['fractions_single_cluster_only'] = {tn[t]: fr(m & single & (typ == t)) for t in range(3)}
R['pt_range_by_sample_GeV'] = {'A': [float(np.nanmin(pt[D['sample'] == 0])), float(np.nanmax(pt[D['sample'] == 0]))], 'B': [float(np.nanmin(pt[D['sample'] == 1])), float(np.nanmax(pt[D['sample'] == 1]))]}
Rg = {}
for t in range(3):
    for g in range(3):
        for w in range(1, 5):
            sel = m & (typ == t) & (geo == g) & (W == w)
            if sel.sum() > 500: Rg['%s | %s | w%d' % (tn[t], gn[g], w)] = stats(sel)
for t in range(3):
    for w in range(1, 5):
        for sens, nm in ((1, 'lower'), (0, 'upper')):
            sel = m & (typ == t) & (W == w) & (D['isLower'] == sens)
            if sel.sum() > 500: Rg['%s | sensor %s | w%d' % (tn[t], nm, w)] = stats(sel)
R['resolution_by_geometry_sensor'] = Rg
Rl = {}
for t in range(3):
    for w in range(1, 5):
        Rl['%s w%d (no Lorentz corr.)' % (tn[t], w)] = stats(m & (typ == t) & (W == w), res0)
R['resolution_no_lorentz'] = Rl
# angle
ab = [0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 5]
A = {}
for t in range(3):
    for w in range(1, 5):
        for i in range(len(ab) - 1):
            sel = m & (typ == t) & (W == w) & (tan >= ab[i]) & (tan < ab[i + 1])
            if sel.sum() > 300: A['%s w%d tan %.2f-%.2f' % (tn[t], w, ab[i], ab[i + 1])] = stats(sel)
    for i in range(len(ab) - 1):
        sel = m & (typ == t) & (tan >= ab[i]) & (tan < ab[i + 1])
        if sel.sum() > 300: A['%s all tan %.2f-%.2f' % (tn[t], ab[i], ab[i + 1])] = dict(stats(sel), meanW=float(D['size'][sel].mean()), frac=fr(sel))
R['resolution_vs_angle'] = A
R['thickness_um'] = {tn[t]: float(np.median(D['thick'][m & (typ == t)]) * 1e4) for t in range(3)}
# 4. parity on stubs
p = {}
for pre in ('in_', 'out_'):
    w = S[pre + 'width']; row2 = np.floor(2 * S[pre + 'mpRow'] + 1e-9)  # mpRow is already the centred coordinate (findAverageLocalCoordinatesCentered); ok_int = np.abs(2 * S[pre + 'mpRow'] - np.round(2 * S[pre + 'mpRow'])) < 1e-6
    nh = S[pre + 'nhits']
    ps = S['isPS'] == 1
    multi = nh != w
    for lab, sel in (('all', np.ones(len(w), bool)), ('2S', ~ps), ('PS', ps), ('PS single-column-width (nhits==width)', ps & ~multi), ('PS nhits!=width', ps & multi)):
        if sel.sum(): p['%s %s: parity(floor(2*centre)) == parity(width)' % (pre, lab)] = [int(sel.sum()), float((((row2[sel] % 2) == (w[sel] % 2))).mean())]
    p[pre + 'width dist (L1 clusters, stubs)'] = {int(k): int((w == k).sum()) for k in np.unique(w)}
bw = S['in_width'] + S['out_width']
disp = np.round(2 * S['rawBend'])   # half-strip units
for lab, sel in (('all', np.ones(len(bw), bool)), ('2S', S['isPS'] == 0), ('PS', S['isPS'] == 1)):
    p['FE raw bend (half-strips) parity == parity(w_in + w_out) [%s]' % lab] = [int(sel.sum()), float(((disp[sel] % 2) == (bw[sel] % 2)).mean())]
    bbe = np.round(2 * S['bendBE'])
    p['BE bend (bendBE, half-strips) parity == parity(w_in + w_out) [%s]' % lab] = [int(sel.sum()), float(((bbe[sel] % 2) == (bw[sel] % 2)).mean())]
    p['fraction of stubs with bendBE != bendFE [%s]' % lab] = float((np.abs(S['bendBE'][sel] - S['bendFE'][sel]) > 1e-6).mean())
R['parity'] = p
# stub inner clusters -> offline rechits (same sensor, firstStrip == minRow, column) -> crossing row
key = lambda s_, e, d, f, c: (s_.astype(np.int64) << 60) ^ (e.astype(np.int64) * 1000003) ^ (d.astype(np.int64) * 7919) ^ (f.astype(np.int64) * 131) ^ c.astype(np.int64)
hk = key(Hh['sample'].values, Hh['evt'].values, Hh['detId'].values, Hh['firstStrip'].values, Hh['col'].values)
order = np.argsort(hk); hks = hk[order]
sk = key(S['sample'], S['evt'], S['in_detId'], S['in_minRow'], S['in_col'])
pos = np.searchsorted(hks, sk); pos[pos >= len(hks)] = 0
hit = hks[pos] == sk; hrow_of_stub = Hh['hrow'].values[order[pos]]
R['stub_to_rechit'] = dict(stubs=int(len(sk)), matched=float(hit.mean()), width_equal=float((Hh['size'].values[order[pos]][hit] == S['in_width'][hit]).mean()))
crow = {int(r): i for i, r in enumerate(C.h_hrow.values)}
ci = np.array([crow.get(int(r), -1) if h_ else -1 for r, h_ in zip(hrow_of_stub, hit)])
sel_m = ci >= 0
res_s = np.where(sel_m, res[np.maximum(ci, 0)], np.nan); W_s = np.minimum(S['in_width'], 5)
typ_s = np.where(sel_m, typ[np.maximum(ci, 0)], -1)
Lt = {}
for t in range(3):
    for w in range(1, 5):
        a = res_s[sel_m & (typ_s == t) & (W_s == w) & (S['accepted'] == 1)]
        if len(a) > 50: Lt['%s w%d' % (tn[t], w)] = [int(len(a)), s68(a)]
R['stub_inner_cluster_s68_um'] = Lt
# information content: width known vs parity known (weights 1/s^2), widths 1-4 (L1 keeps <=4) and widths 1-3 / any
def info(t, wmax=4, key='s68'):
    f, v = [], []
    for w in range(1, wmax + 1):
        st = Rr['%s w%d' % (tn[t], w)]
        if st is None: return None
        f.append(st['N']); v.append(st[key] ** 2 + 0.0)
    f = np.array(f, float); f /= f.sum(); v = np.array(v)
    full = (f / v).sum()                                       # mean 1/sigma^2 when the width is known
    par = 0
    for par_set in ([0, 2], [1, 3]) if wmax >= 4 else ([0, 2], [1]):
        fs = f[par_set]; vs = (fs * v[par_set]).sum() / fs.sum(); par += fs.sum() / vs   # variance pooled inside a parity class
    none = 1 / (f * v).sum()                                   # width unknown: pooled variance
    return dict(rel_info_parity_over_full=float(par / full), rel_info_none_over_full=float(none / full), sigma_eff_full=float(1 / np.sqrt(full)), sigma_eff_parity=float(1 / np.sqrt(par)), sigma_eff_none=float(1 / np.sqrt(none)))
R['information'] = {}
for t in range(3):
    for key in ('s68', 'rms_clip'):
        R['information']['%s (%s, widths 1-4)' % (tn[t], key)] = info(t, 4, key)
# tail share of outliers by width (|res - median| > 3 pitch)
T = {}
for t in range(3):
    sel = m & (typ == t); big = np.abs(res - np.median(res[sel])) > 3 * pitch
    T[tn[t]] = {'n_outliers': int((sel & big).sum()), 'fraction_of_hits': float((sel & big).mean()), 'width_dist_of_outliers': [float((W[sel & big] == k).mean()) if (sel & big).sum() else None for k in range(1, 6)]}
R['outliers_gt3pitch'] = T
json.dump(R, open('results_width.json', 'w'), indent=1, default=lambda o: None)
print('ok')
