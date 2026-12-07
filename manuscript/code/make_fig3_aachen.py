#!/usr/bin/env python3
"""Fig. 3: replication on ibm_aachen (multiplexed). Loads figures/data only."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fig_style as S; S.apply()
import matplotlib.pyplot as plt, figlib as L
res, arr = L.load(); sens = L.load_sens(); th = L.thetas(res)
fig = plt.figure(figsize=(S.COL2, 2.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.38)
for j, (name, title, letter) in enumerate((('T05', r'target, $dt=0.5$ (3 patches)', 'a'), ('C05', r'control, $dt=0.5$ (8 patches)', 'b'))):
    ax = fig.add_subplot(gs[0, j]); tag = f'aachen/{name}'; r = res[tag]
    tj = -arr[tag + '/traj_im']; lo = arr[tag + '/lo']; hi = arr[tag + '/hi']; idl = -arr[tag + '/ideal_im']
    m_ = tj.mean(axis=1, keepdims=True); tj = tj - m_; lo = lo - m_; hi = hi - m_; idl = idl - idl.mean(axis=1, keepdims=True)   # common frequency shift removed
    for k in range(3):
        ax.plot(th, idl[:, k], color=S.GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.fill_between(th, lo[:, k], hi[:, k], color=S.BRANCH[k], alpha=0.22, lw=0, zorder=2)
        ax.plot(th, tj[:, k], color=S.BRANCH[k], lw=1.2, marker='o', ms=2.4, zorder=3)
    ax.set_title(title + '\n' + r'pooled: %s %s' % (r['type'], L.permtex(r['perm'])), fontsize=8); ax.set_xlabel(r'$\theta/\pi$'); ax.set_xlim(0, 2 * (1 - 1 / 19))
    if j == 0: ax.set_ylabel(r'$-\mathrm{Im}\,\lambda_k$')
    S.panel(ax, letter, dx=-0.12 if j else -0.2)
ax = fig.add_subplot(gs[0, 2]); S.panel(ax, 'c', dx=-0.26)
r2 = L.load_run2()
groups = [('T05', r'target' '\n' r'$dt{=}0.5$', '3-cycle'), ('C05', r'control' '\n' r'$dt{=}0.5$', 'identity'), ('T015', r'target' '\n' r'$dt{=}0.15$', '3-cycle'), ('T030', r'target' '\n' r'$dt{=}0.3$', '3-cycle')]
fault = set(sens['fault_patches']) if sens else set()
def strip(ax, xs, ps, bad, col, mk):
    for x, p, b in zip(xs, ps, bad): ax.plot([x], [p], marker='x' if b else mk, ms=4.2 if b else 3.4, color=S.GREY if b else col, mfc='none' if b else col, lw=0, mew=1.0)
for g, (name, lab, want) in enumerate(groups):
    sg = res[f'aachen/{name}']['singles']; xs = g - 0.34 + np.linspace(0.0, 0.26, max(len(sg), 2))[:len(sg)] if len(sg) > 1 else [g - 0.2]
    strip(ax, xs, [s['P'] for s in sg], [s['patch'] in fault for s in sg], S.BRANCH[0], 'o')
    if sens and name in sens:
        pa = sens[name]['boot_all'].get(want, 0.0); ax.plot([g - 0.38, g - 0.06], [pa, pa], color=S.INK, lw=1.2)
        if 'boot_good' in sens[name]: pg = sens[name]['boot_good'].get(want, 0.0); ax.plot([g - 0.38, g - 0.06], [pg, pg], color=S.INK, lw=1.0, ls=(0, (2, 1.5)))
    if r2 and name in r2:
        cs = [x for x in r2['run2'] if x['cfg'] == name]; xs2 = g + 0.1 + np.linspace(0.0, 0.26, max(len(cs), 2))[:len(cs)] if len(cs) > 1 else [g + 0.2]
        strip(ax, xs2, [x['P'] for x in cs], [False] * len(cs), S.BRANCH[1], '^')
        pr = r2[name]['run2_all'].get(want, 0.0); ax.plot([g + 0.06, g + 0.38], [pr, pr], color=S.BRANCH[1], lw=1.4)
ax.axhline(0.95, color=S.FAINT, lw=0.7, zorder=0); ax.text(3.55, 0.955, r'0.95', fontsize=6.5, color=S.GREY, ha='right', va='bottom')
ax.set_xticks(range(4)); ax.set_xticklabels([g[1] for g in groups], fontsize=6.8); ax.set_xlim(-0.55, 3.6); ax.set_ylim(0, 1.05)
ax.set_ylabel(r'bootstrap $P$(intended class)')
ax.plot([], [], 'o', color=S.BRANCH[0], ms=3.4, lw=0, label='run 1, copy'); ax.plot([], [], '^', color=S.BRANCH[1], ms=3.4, lw=0, label='run 2, copy')
ax.plot([], [], 'x', color=S.GREY, ms=4.2, lw=0, mfc='none', label='faulty ancilla'); ax.plot([], [], color=S.INK, lw=1.2, label='pooled, run 1')
ax.plot([], [], color=S.BRANCH[1], lw=1.4, label='pooled, run 2')
ax.legend(loc='upper center', fontsize=6.0, ncol=3, handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.5, -0.30), labelspacing=0.25)
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.30, top=0.82); fig.savefig(os.path.join(L.OUT, 'fig3_aachen.pdf')); print('saved fig3')
