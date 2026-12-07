#!/usr/bin/env python3
"""Fig. S6 (Supplementary Information): many-body monodromy and costs. Only reads data/mb_*_w0.4.json (from mb_monodromy.py), writes
data/fig_advantage.npz (fit, extrapolations) and fig_si_advantage.pdf. Style: manuscript/code/fig_style.py."""
import os, sys, json, glob, numpy as np
from math import comb
TU = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(f"{TU}/../../manuscript/code"))
import fig_style as S; S.apply()
import matplotlib.pyplot as plt
R = [json.load(open(f)) for f in sorted(glob.glob(f"{TU}/data/mb_*_w0.4.json"))]
assert R, "no data: run mb_monodromy.py with MB_W=0.4"
# check: U=0 gives the free class wherever the class is defined
for r in R:
    if r["U"] == 0 and r["type"]: assert r["type"] == r["free"], r
PAIRS = sorted({(r["N"], r["k"]) for r in R if r["N"] >= 5 and not (r["N"] == 8 and r["k"] == 4)})
US = sorted({r["U"] for r in R})
get = {(r["N"], r["k"], r["U"]): r for r in R}
# gap fit at U=3 (without D<10)
X = np.array(sorted((r["D"], r["gap_min"]) for r in R if r["U"] == 3.0 and r["type"] and r["D"] >= 10))
a, b = np.polyfit(np.log(X[:, 0]), np.log(X[:, 1]), 1)
Ns = np.arange(8, 23, 2); Ds = np.array([comb(int(n), int(n) // 2) for n in Ns]); gap = np.exp(b) * Ds ** a
nth = np.maximum(400, 2 * np.pi * 3 / (0.3 * gap)); t_cl = 25 * Ds.astype(float) ** 3 * nth / 3.3e11 / 3600   # hours, 330 GFLOPS
np.savez(f"{TU}/data/fig_advantage.npz", a=a, b=b, Ns=Ns, Ds=Ds, gap=gap, t_cl=t_cl)
fig, axs = plt.subplots(1, 3, figsize=(S.COL2, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.45))
# (a) table: free class (circle) / other (cross), number = longest cycle
ax = axs[0]
for i, (N, k) in enumerate(PAIRS):
    for j, U in enumerate(US):
        r = get.get((N, k, U))
        if not r: continue
        if not r["type"]: ax.text(j, i, "deg.", ha="center", va="center", fontsize=6, color=S.GREY); continue
        same = r["type"] == r["free"]
        ax.plot(j, i, "o" if same else "x", ms=9 if same else 8, mfc="none", mec=S.BRANCH[1] if same else S.BRANCH[0], mew=1.2)
        ax.text(j + 0.32, i, str(max(r["type"])), fontsize=6, va="center", color=S.INK)
ax.set_xticks(range(len(US))); ax.set_xticklabels([f"{u:g}" for u in US]); ax.set_yticks(range(len(PAIRS)))
ax.set_yticklabels([f"{N},{k}" for N, k in PAIRS]); ax.set_xlabel(r"interaction $U$"); ax.set_ylabel(r"$N,k$")
ax.set_xlim(-0.5, len(US) - 0.2); ax.set_ylim(-0.6, len(PAIRS) - 0.4); S.panel(ax, "a", dx=-0.22)
# (b) minimum gap along the loop
ax = axs[1]
for U, mk, col in ((1.0, "s", S.BRANCH[1]), (3.0, "o", S.BRANCH[0])):
    Y = np.array(sorted((r["D"], r["gap_min"]) for r in R if r["U"] == U and r["type"]))
    ax.loglog(Y[:, 0], Y[:, 1], mk, ms=3.5, color=col, mfc="none", label=fr"$U={U:g}$")
dd = np.logspace(1, np.log10(130), 20); ax.loglog(dd, np.exp(b) * dd ** a, color=S.GREY, ls=(0, (3, 2)), lw=0.9, label=fr"fit $\propto D^{{{a:.2f}}}$ ($U=3$)")
ax.set_xlabel(r"dimension $D=\binom{N}{k}$"); ax.set_ylabel(r"smallest gap on the loop"); ax.legend(fontsize=6.5, loc="lower left"); S.panel(ax, "b", dx=-0.3)
# (c) classical cost of the full class and decay factor of the quantum signal
ax = axs[2]
ax.semilogy(Ns, t_cl, "o-", ms=3, color=S.BRANCH[1], lw=1.0, label=r"classical time (h)")
ax.axhline(24 * 365, color=S.FAINT, lw=0.7); ax.text(Ns[0], 24 * 365 * 1.6, "1 year", fontsize=6.5, color=S.GREY)
k = Ns // 2; ax.semilogy(Ns, np.exp(2 * k * 3.0), "^--", ms=3, color=S.BRANCH[0], lw=1.0, label=r"shot factor $e^{2kgT}$")
ax.set_xlabel(r"qubits $N$ ($k=N/2$)"); ax.legend(fontsize=6.5, loc="lower right", handlelength=1.6); S.panel(ax, "c", dx=-0.3)
fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.86)
fig.savefig(f"{TU}/fig_si_advantage.pdf"); fig.savefig(f"{TU}/fig_si_advantage.png", dpi=200); print("saved; a=%.2f" % a, "t_cl[h]:", dict(zip(Ns.tolist(), np.round(t_cl, 2).tolist())))
