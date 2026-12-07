#!/usr/bin/env python3
"""Fig. 2: Odra (IQM Spark, PWr) v5 result. Loads figures/data/results.{json,npz} only."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fig_style as S; S.apply()
import matplotlib.pyplot as plt, figlib as L
res, arr = L.load(); th = L.thetas(res)
panels = [('odra_v5/target:dt=0.5', 'target, $dt=0.5$'), ('odra_v5/control:dt=0.5', 'control, $dt=0.5$'), ('odra_v5/target:dt=0.15', 'target, $dt=0.15$')]
fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.35), sharey=True)
for ax, (tag, title), letter in zip(axs, panels, 'abc'):
    r = res[tag]; tj = -arr[tag + '/traj_im']; lo = arr[tag + '/lo']; hi = arr[tag + '/hi']; idl = -arr[tag + '/ideal_im']
    m_ = tj.mean(axis=1, keepdims=True); tj = tj - m_; lo = lo - m_; hi = hi - m_; idl = idl - idl.mean(axis=1, keepdims=True)   # common frequency shift removed
    for k in range(3):
        ax.plot(th, idl[:, k], color=S.GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.fill_between(th, lo[:, k], hi[:, k], color=S.BRANCH[k], alpha=0.22, lw=0, zorder=2)
        ax.plot(th, tj[:, k], color=S.BRANCH[k], lw=1.2, marker='o', ms=2.6, zorder=3)
    want = '3-cycle' if tag.startswith('odra_v5/target') else 'identity'
    ax.set_title(r'%s' % title + '\n' + r'%s %s, $P=%.2f$' % (r['type'], L.permtex(r['perm']), r['P_want']), fontsize=8)
    ax.set_xlabel(r'$\theta/\pi$'); ax.set_xlim(0, 2 * (1 - 1 / 19)); S.panel(ax, letter, dx=-0.05 if letter != 'a' else -0.18)
axs[0].set_ylabel(r'$-\mathrm{Im}\,\lambda_k$ (shift removed)')
axs[0].plot([], [], color=S.GREY, ls=(0, (3, 2)), lw=0.9, label='ideal'); axs[0].plot([], [], color=S.BRANCH[0], marker='o', ms=2.6, lw=1.2, label='measured, 68\\% band')
axs[0].legend(loc='lower left', fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(L.OUT, 'fig2_odra.pdf')); print('saved fig2')
