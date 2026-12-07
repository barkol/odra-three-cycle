#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig 1 schematic for the draft: feedback ring + Adonis mapping + reset-collision step.

Authored at final size: 180 mm NC double column = 7.09 in wide.
Saves to ../figures/out/fig1_mechanism.pdf.
"""
import os
import numpy as np, matplotlib
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_style as S
S.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# named font-size constants (nothing below 6 pt)
FS_LBL = 8     # node labels
FS_ANN = 9     # annotations (match 9 pt axis-label size of Figs 2-4)
FS_MATH = 9    # math / wire labels (match 9 pt axis-label size of Figs 2-4)

# semantic roles from the shared design system
W = dict(mode=S.POS,        # ring modes (blue)
         anc=S.ACCENT,      # collision ancilla / reset (vermillion)
         cas="#333333",     # one-way cascade arrows (near-ink)
         fb=S.LOOP,         # feedback link (bluish green)
         cz=S.CRE)          # coherent-hop gate box (reddish purple)

def circle(ax, xy, r, fc, txt="", tc="w", fs=FS_LBL):
    """Add a node circle; return the patch so arrows can clip at its boundary."""
    c = Circle(xy, r, fc=fc, ec="k", lw=0.8, zorder=3)
    ax.add_patch(c)
    if txt: ax.text(*xy, txt, ha="center", va="center", color=tc, fontsize=fs, zorder=4)
    return c

def arrow(ax, p, q, color, style="-|>", lw=1.0, rad=0.0, ls="-",
          patchA=None, patchB=None):
    """Arrow p->q, clipped at node patches so the head stays visible."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, color=color, lw=lw,
                 mutation_scale=8, connectionstyle=f"arc3,rad={rad}", ls=ls,
                 patchA=patchA, patchB=patchB, shrinkA=1.5, shrinkB=1.5, zorder=2))

fig, ax = plt.subplots(1, 3, figsize=(S.COL2, 1.95))
for a in ax: a.set_aspect("equal"); a.set_anchor("N"); a.axis("off")

# ---- (a) feedback ring (N=3) ----
A = ax[0]; ang = np.deg2rad([90, 210, 330]); R = 1.0
P = [(R*np.cos(t), R*np.sin(t)) for t in ang]
lbl = [r"$\hat a_0$", r"$\hat a_1$", r"$\hat a_2$"]   # 0-based, as in panel (b) and Results
nodes = [circle(A, p, 0.26, W["mode"], l) for p, l in zip(P, lbl)]
# cascade a2 -> a1 -> a0 (unidirectional), feedback a0 -> a2
arrow(A, P[2], P[1], W["cas"], rad=-0.2, patchA=nodes[2], patchB=nodes[1])
arrow(A, P[1], P[0], W["cas"], rad=-0.2, patchA=nodes[1], patchB=nodes[0])
arrow(A, P[0], P[2], W["fb"], rad=-0.45, lw=1.4, patchA=nodes[0], patchB=nodes[2])
A.text(0.72, 0.72, r"$c=|c|e^{i\theta}$", color=W["fb"], fontsize=FS_MATH)
A.text(-1.35, 0.55, "cascade\n(one-way)", color=W["cas"], fontsize=FS_ANN, ha="left")
S.panel(A, "a")
A.set_xlim(-1.5, 1.5); A.set_ylim(-1.05, 1.4)

# ---- (b) logical interaction graph of the circuit (hardware-agnostic) ----
B = ax[1]
rp = {0: (-0.95, 0.35), 1: (0.95, 0.35), 2: (0.0, -0.85)}                    # ring qubits (blue)
ap = {3: (0.0, 1.05), 4: (0.0, -1.55)}                                       # ancillas (vermillion)
nodes = {}
for q, p in rp.items(): nodes[q] = circle(B, p, 0.24, W["mode"], r"$\hat a_%d$" % q)
for q, p in ap.items(): nodes[q] = circle(B, p, 0.24, W["anc"], "anc", fs=FS_LBL - 1)
for i, j in ((1, 0), (2, 1), (0, 2)):                                        # coherent hops + collision pair gate (ring triangle)
    B.plot([rp[i][0], rp[j][0]], [rp[i][1], rp[j][1]], color=W["cas"], lw=1.0, zorder=1)
for i, an in ((1, 3), (0, 3), (2, 4)):                                       # collision with an ancilla
    B.plot([rp[i][0], ap[an][0]], [rp[i][1], ap[an][1]], color=W["anc"], lw=1.0, ls=(0, (3, 2)), zorder=1)
B.text(0.42, 1.0, "reset,\nreused", color=W["anc"], fontsize=FS_ANN - 1, ha="left", va="center")
B.text(0.35, -1.55, "fresh", color=W["anc"], fontsize=FS_ANN - 1, ha="left", va="center")
S.panel(B, "b")
B.set_xlim(-1.5, 1.5); B.set_ylim(-1.9, 1.5)

# ---- (c) reset-collision Trotter step ----
C = ax[2]; ys = [3, 2, 1, 0]; x0, x1 = 0.2, 4.6
names = [r"$\hat a_i$", r"$\hat a_j$", r"$\cdots$", "anc"]
for y, nm in zip(ys, names):
    C.plot([x0, x1], [y, y], color="k", lw=0.8, zorder=1)
    C.text(x0-0.15, y, nm, ha="right", va="center", fontsize=FS_MATH)
# coherent hopping box on i,j
C.add_patch(FancyBboxPatch((0.65, 1.75), 1.2, 1.5, boxstyle="round,pad=0.02",
            fc=W["cz"], ec="k", lw=0.8, zorder=2))
C.text(1.25, 2.5, "hop\n(PRX,\nCZ)", ha="center", va="center", fontsize=FS_ANN, zorder=3)
# collision: i,j to ancilla (arrows stop at the L-box top so heads stay visible)
for y in (3, 2):
    arrow(C, (2.6, y), (2.6, 0.31), W["cas"], lw=1.0, rad=0)
C.plot([2.6, 2.6], [3, 2], "o", color=W["cas"], ms=2.5, zorder=3)  # junction markers on both wires
C.add_patch(FancyBboxPatch((2.3, -0.25), 0.6, 0.5, boxstyle="round,pad=0.02",
            fc=S.YELL, ec="k", lw=0.8, zorder=2))
C.text(2.6, 0, "$L$", ha="center", va="center", fontsize=FS_MATH, zorder=3)
# reset on ancilla: deterministic re-preparation |0>
C.add_patch(FancyBboxPatch((3.6, -0.22), 0.55, 0.44, boxstyle="square,pad=0.02",
            fc=W["anc"], ec="k", lw=0.8, zorder=2))
C.text(3.875, 0, r"$|0\rangle$", ha="center", va="center", color="w",
       fontsize=FS_MATH, zorder=3)
C.text(3.875, 0.4, "reset", ha="center", fontsize=FS_ANN, color=W["anc"])
# repeat brackets around the full Trotter step (hop + collision + reset)
bxl, bxr, byb, byt, tick = 0.55, 4.35, -0.55, 3.5, 0.12
for bx, sgn in ((bxl, +1), (bxr, -1)):
    C.plot([bx, bx], [byb, byt], color="k", lw=0.8, zorder=2)
    C.plot([bx, bx+sgn*tick], [byb, byb], color="k", lw=0.8, zorder=2)
    C.plot([bx, bx+sgn*tick], [byt, byt], color="k", lw=0.8, zorder=2)
C.text(4.5, 1.5, r"$\times$ steps", ha="left", va="center", fontsize=FS_MATH)
S.panel(C, "c")
C.set_xlim(-0.7, 5.9); C.set_ylim(-0.7, 3.7)

fig.tight_layout()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "out")
os.makedirs(OUT, exist_ok=True)
out_pdf = os.path.join(OUT, "fig1_mechanism.pdf")
fig.savefig(out_pdf)   # fixed-width save (S.COL2 = 7.09 in), no tight-bbox crop
print(f"saved {out_pdf}  (copy to manuscript/ as a separate step)")
