# slide-ready figures from results_width.json (same palette as reco/reco-limits/plots.py)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = json.load(open('results_width.json'))
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8883"]; TN = ['2S', 'PS-p (macro-pixel)', 'PS-s (strip)']
TL = {'2S': '2S', 'PS-p (macro-pixel)': 'PS-p macro-pix.', 'PS-s (strip)': 'PS-s strip'}
# 1. width fractions
cats = [('2S', 'barrel flat'), ('2S', 'endcap'), ('PS-p (macro-pixel)', 'barrel flat'), ('PS-p (macro-pixel)', 'barrel tilted'), ('PS-p (macro-pixel)', 'endcap'),
        ('PS-s (strip)', 'barrel flat'), ('PS-s (strip)', 'barrel tilted'), ('PS-s (strip)', 'endcap')]
fig, ax = plt.subplots(figsize=(12, 4.8))
bot = np.zeros(len(cats)); labs = ['1 strip', '2 strips', '3 strips', '4 strips', '≥5 strips']
for k in range(5):
    v = np.array([R['width_fractions'][t][g][1 + k] * 100 for t, g in cats])
    ax.bar(range(len(cats)), v, bottom=bot, color=COL[k], label=labs[k], width=0.72)
    for i, (b, x) in enumerate(zip(bot, v)):
        if x > 6: ax.text(i, b + x / 2, f'{x:.0f}', ha='center', va='center', color='white', fontsize=11, fontweight='bold')
    bot += v
ax.set_xticks(range(len(cats))); ax.set_xticklabels([f"{TL[t]}\n{g}\n(N={R['width_fractions'][t][g][0]/1e3:.0f}k)" for t, g in cats], fontsize=9)
ax.set_ylabel('share of muon clusters [%]'); ax.set_ylim(0, 100)
ax.legend(ncol=5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.13))
fig.suptitle('Cluster width of the muon cluster per sensor type and region (17_0_0, no pileup, muons 2-200 GeV)', y=1.0, fontsize=12.5, color=INK)
fig.tight_layout(); fig.savefig('fig1_width_fractions.png', dpi=170); plt.close(fig)
# 2. sigma per width (+ pull width)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
x = np.arange(1, 5); wd = 0.26
for j, t in enumerate(TN):
    s = [R['resolution_by_width']['%s w%d' % (t, w)]['s68'] for w in x]
    pitch = R['resolution_by_width']['%s w1' % t]['pitch_um']
    axes[0].bar(x + (j - 1) * wd, s, wd, color=COL[j], label=TL[t])
    for xi, si in zip(x, s): axes[0].text(xi + (j - 1) * wd, si * 1.08, f'{si:.0f}', ha='center', fontsize=9.5, color=INK2)
    axes[1].plot(x, [R['resolution_by_width']['%s w%d' % (t, w)]['s68_over_pitch12'] for w in x], marker='os^'[j], color=COL[j], lw=1.8, label=TL[t])
axes[0].axhline(90 / np.sqrt(12), color=INK, ls='--', lw=1.2); axes[0].text(4.45, 90 / np.sqrt(12) * 0.8, r'pitch/$\sqrt{12}$: 26 µm (2S), 29 µm (PS)', fontsize=9.5, color=INK, ha='right', va='top')
axes[0].set_yscale('log'); axes[0].set_ylim(5, 600); axes[0].set_xticks(x); axes[0].set_xticklabels(['1', '2', '3', '4']); axes[0].set_xlabel('cluster width [strips]')
axes[0].set_ylabel(r'1σ resolution along local $x$ [µm]'); axes[0].legend(frameon=False, loc='upper left')
axes[1].axhline(1, color=INK, ls='--', lw=1.2); axes[1].set_yscale('log'); axes[1].set_ylim(0.3, 8); axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axes[1].set_xticks(x)
axes[1].set_xlabel('cluster width [strips]'); axes[1].set_ylabel(r'1σ / (pitch/$\sqrt{12}$)  (pull width)')
axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
for a in axes: a.grid(color=GRID, lw=0.7, which='major', axis='y')
fig.suptitle(r'Hit position error vs cluster width, 1σ = (P84.13 - P15.87)/2 of (reco $x$ - simhit $x$)', y=0.99, fontsize=12, color=INK)
fig.tight_layout(); fig.savefig('fig2_sigma_per_width.png', dpi=170); plt.close(fig)
# 3. parity: information
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
a = axes[0]
labs = ['2S\nrow', 'PS-p+PS-s\nrow', 'FE raw\nbend', 'BE bend\n(encoded)']
P = R['parity']
vals = [P['in_ 2S: parity(floor(2*centre)) == parity(width)'][1], P['in_ PS: parity(floor(2*centre)) == parity(width)'][1],
        P['FE raw bend (half-strips) parity == parity(w_in + w_out) [all]'][1], P['BE bend (bendBE, half-strips) parity == parity(w_in + w_out) [all]'][1]]
a.bar(range(4), np.array(vals) * 100, color=[COL[0], COL[1], COL[2], COL[3]], width=0.65)
for i, v in enumerate(vals): a.text(i, v * 100 + 1, f'{v*100:.1f}', ha='center', fontsize=11)
a.set_xticks(range(4)); a.set_xticklabels(labs, fontsize=10); a.set_ylim(0, 110); a.axhline(50, color=INK2, ls=':', lw=1)
a.set_ylabel('agreement with true parity [%]'); a.set_title('Half-strip quantities that carry width parity\n(row: parity of $w_{in}$; bend: parity of $w_{in}+w_{out}$)', fontsize=11)
b = axes[1]; I = R['information']; x = np.arange(3); wd = 0.26
for k, (lab, key) in enumerate((('width unknown', 'sigma_eff_none'), ('parity known', 'sigma_eff_parity'), ('full width known', 'sigma_eff_full'))):
    v = [I['%s (rms_clip, widths 1-4)' % t][key] for t in TN]
    b.bar(x + (k - 1) * wd, v, wd, color=COL[[4, 1, 0][k]], label=lab)
    for xi, vi in zip(x, v): b.text(xi + (k - 1) * wd, vi + 0.3, f'{vi:.1f}', ha='center', fontsize=9.5)
b.set_xticks(x); b.set_xticklabels([TL[t] for t in TN]); b.set_ylim(0, 30); b.set_ylabel(r'effective per-hit 1σ along $x$ [µm]')
b.set_title('Best weighted per-hit error (rms within ±5 pitch), widths 1-4', fontsize=11); b.legend(frameon=False, loc='upper right', ncol=3, fontsize=10)
for ax_ in axes: ax_.grid(color=GRID, lw=0.7, axis='y')
fig.tight_layout(); fig.savefig('fig3_parity_information.png', dpi=170); plt.close(fig)
# 4. sigma vs local incidence angle
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
ab = [0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 5]; mid = [(ab[i] + ab[i + 1]) / 2 for i in range(len(ab) - 1)]
for j, t in enumerate(TN):
    for w, c in zip((1, 2, 3), (COL[0], COL[1], COL[2])):
        xs, ys = [], []
        for i in range(len(ab) - 1):
            r = R['resolution_vs_angle'].get('%s w%d tan %.2f-%.2f' % (t, w, ab[i], ab[i + 1]))
            if r: xs.append(mid[i]); ys.append(r['s68'])
        axes[j].plot(xs, ys, marker='o', color=c, lw=1.8, label=f'width {w}')
    axes[j].axhline(np.median([R['resolution_by_width']['%s w1' % t]['pitch_um']]) / np.sqrt(12), color=INK, ls='--', lw=1)
    axes[j].set_title(TL[t]); axes[j].set_xlabel(r'$|\tan\theta_x|$ of the muon (local, vs sensor normal)'); axes[j].set_yscale('log'); axes[j].grid(color=GRID, lw=0.7)
axes[0].set_ylabel(r'1σ along $x$ [µm]'); axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig('fig4_sigma_vs_angle.png', dpi=170); plt.close(fig)
print('figs ok')
