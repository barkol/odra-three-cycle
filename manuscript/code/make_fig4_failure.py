#!/usr/bin/env python3
"""Fig. 4: why the reconstruction fails or succeeds: amplitude damping vs circuit duration/T2, and generator error vs step dt."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fig_style as S; S.apply()
import matplotlib.pyplot as plt, figlib as L
res, arr = L.load(); sens = L.load_sens(); r2 = L.load_run2()
fig, axs = plt.subplots(1, 2, figsize=(S.COL2, 2.5), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.33))
# (a) post-selected amplitude scale s: measured vs exp(-t/T2) prediction
ax = axs[0]; S.panel(ax, 'a', dx=-0.16)
fault = set(sens['fault_patches']) if sens else set()
t_v4, t_v5, t_ib = 11.0, 4.70, 6.5; T2_od, T2_ib = 4.41, 236.0     # us; v4 value from the logged v4 analysis; v5 and IBM from scheduled circuits
groups = [('Odra\n24 Sep', [res[f'odra_v4/{t}']['scale'] for t in ('target:onereset', 'control:onereset', 'target:reset')], np.exp(-t_v4 / T2_od)),
          ('Odra\n29 Sep', [res[f'odra_v5/{t}']['scale'] for t in ('target:dt=0.5', 'control:dt=0.5', 'target:dt=0.15')], np.exp(-t_v5 / T2_od)),
          ('Aachen', [s['scale'] for n in ('T05', 'C05', 'T015', 'T030') for s in res[f'aachen/{n}']['singles'] if s['patch'] not in fault] + [x['scale'] for x in r2['run2']], np.exp(-t_ib / T2_ib))]
for g, (lab, vals, pred) in enumerate(groups):
    ax.plot(g + np.linspace(-0.2, 0.2, len(vals)), vals, 'o', ms=3.2, color=S.BRANCH[1], lw=0)
    ax.plot([g - 0.32, g + 0.32], [pred, pred], color=S.ACCENT, lw=1.6)
ax.plot([], [], 'o', color=S.BRANCH[1], ms=3.2, lw=0, label='measured scale $s$'); ax.plot([], [], color=S.ACCENT, lw=1.6, label=r'$e^{-t_{\rm circ}/T_2}$')
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylim(0, 1.05); ax.set_ylabel(r'post-selected amplitude scale $s$'); ax.legend(loc='upper left', fontsize=6.8)
# (b) relative generator error after removing the uniform shift vs dt
ax = axs[1]; S.panel(ax, 'b', dx=-0.16)
pts = [('Odra v5 target', 0.5, res['odra_v5/target:dt=0.5']['resid_rel'], True, 'o', S.BRANCH[0]), ('Odra v5 target', 0.15, res['odra_v5/target:dt=0.15']['resid_rel'], False, 'o', S.BRANCH[0]),
       ('Odra v5 control', 0.5, res['odra_v5/control:dt=0.5']['resid_rel'], True, 's', S.BRANCH[0])]
for name, dt, kind in (('T05', 0.5, 'o'), ('T030', 0.3, 'o'), ('T015', 0.15, 'o')):
    for s in res[f'aachen/{name}']['singles']:
        if s['patch'] in fault: continue
        ok = s['type'] == '3-cycle'; pts.append(('Aachen', dt, s['resid_rel'], ok, 'o', S.BRANCH[1]))
for s in res['aachen/C05']['singles']:
    if s['patch'] in fault: continue
    pts.append(('Aachen', 0.5, s['resid_rel'], s['type'] == 'identity', 's', S.BRANCH[1]))
for name, dt, rr, ok, m, c in pts:
    ax.plot([dt * (1 + 0.03 * (int(round(rr * 100)) % 7 - 3))], [rr], marker=m, ms=4, color=c, mfc=c if ok else 'none', mew=0.9, lw=0)
dd = np.linspace(0.12, 0.6, 50); ax.plot(dd, 0.5 * 0.5 / dd, color=S.GREY, lw=0.9, ls=(0, (3, 2)))
ax.text(0.17, 2.55, r'$\propto 1/dt$', color=S.GREY, fontsize=7); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.12, 0.65); ax.set_ylim(0.3, 20)
from matplotlib.ticker import NullFormatter
ax.set_xticks([0.15, 0.3, 0.5]); ax.set_xticklabels(['0.15', '0.3', '0.5']); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel(r'step $dt$'); ax.set_ylabel(r'$\lVert\delta M\rVert / \lVert M_{\rm ideal}^{(0)}\rVert$ (shift removed)')
ax.plot([], [], 'o', color=S.BRANCH[0], ms=4, lw=0, label='Odra'); ax.plot([], [], 'o', color=S.BRANCH[1], ms=4, lw=0, label='Aachen')
ax.plot([], [], 'o', color=S.INK, ms=4, lw=0, label='intended class'); ax.plot([], [], 'o', color=S.INK, mfc='none', ms=4, lw=0, label='other class'); ax.plot([], [], 's', color=S.INK, ms=4, lw=0, label='(control)')
ax.legend(loc='upper right', fontsize=6.3, ncol=2, columnspacing=0.8, handletextpad=0.3)
fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.96); fig.savefig(os.path.join(L.OUT, 'fig4_failure.pdf')); print('saved fig4')
