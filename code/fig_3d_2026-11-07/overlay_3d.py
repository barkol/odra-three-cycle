#!/usr/bin/env python3
"""Figure composition (3D from Blender + labels and 2D panels in matplotlib). Only reads: render/*.png, render/*_anchors.json,
data/compute_3d.{npz,json}, manuscript/data_processed/{results.json,results.npz,run2.json,sensitivity.json}.
Usage: python overlay_3d.py [fig1 fig2 fig3 fig5] -> out/<name>.pdf (+ .png preview). Style: manuscript/code/fig_style.py
(LaTeX/Computer Modern text, Wong palette with fixed roles), width 180 mm."""
import os, sys, json, numpy as np
TU = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f"{TU}/../..")
sys.path.insert(0, f"{ROOT}/manuscript/code")
import fig_style as S; S.apply()
import matplotlib, matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
DP = f"{ROOT}/manuscript/data_processed"; OUT = f"{TU}/out"; os.makedirs(OUT, exist_ok=True)
D = np.load(f"{TU}/data/compute_3d.npz"); MJ = json.load(open(f"{TU}/data/compute_3d.json"))
RES = json.load(open(f"{DP}/results.json")); ARR = np.load(f"{DP}/results.npz"); R2 = json.load(open(f"{DP}/run2.json")); SENS = json.load(open(f"{DP}/sensitivity.json"))
TH19 = np.array(RES["meta"]["thetas"]) / np.pi
FS, FL = 8.0, 9.0          # labels, axis labels (as in fig_style)
WFIG = S.COL2; INK = S.INK
WONG = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "yellow": "#F0E442"}
BRC = [WONG[c] for c in ("verm", "blue", "green", "sky", "purple")]
CFGC = {"T05": WONG["blue"], "C05": WONG["orange"], "T015": WONG["green"], "T030": WONG["purple"]}
def B(s): return r"\textbf{%s}" % s

def wczytaj(nazwa, pad=(10, 10, 10, 10)):
    img = mpimg.imread(f"{TU}/render/{nazwa}.png"); K = json.load(open(f"{TU}/render/{nazwa}_anchors.json"))["pix"]
    al = img[..., 3] > 0.03; ys, xs = np.where(al); H, W = al.shape
    x0, x1 = xs.min() - pad[0], xs.max() + pad[1]; y0, y1 = ys.min() - pad[2], ys.max() + pad[3]
    e = [max(0, -x0), max(0, x1 - W), max(0, -y0), max(0, y1 - H)]
    img = np.pad(img, ((e[2], e[3]), (e[0], e[1]), (0, 0))); img = img[y0 + e[2]:y1 + e[2], x0 + e[0]:x1 + e[0]]
    def sh(o):
        if isinstance(o, dict): return {k: sh(v) for k, v in o.items()}
        if isinstance(o, list) and len(o) == 2 and all(isinstance(t, (int, float)) for t in o): return [o[0] - x0, o[1] - y0]
        if isinstance(o, list): return [sh(t) for t in o]
        return o
    return img, sh(K)
def obraz(fig, img, x, y, h, Hfig):
    """image of height h (inches), lower-left corner (x, y) in inches; returns axes in image pixels"""
    w = h * img.shape[1] / img.shape[0]; ax = fig.add_axes([x / WFIG, y / Hfig, w / WFIG, h / Hfig])
    ax.patch.set_alpha(0); ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0), interpolation="antialiased"); ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off"); return ax, w
BOX = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
def T(ax, xy, txt, off=(0, 0), ha="center", va="center", fs=FS, color=INK, box=False, **kw):
    return ax.annotate(txt, xy=xy, xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=fs, color=color, annotation_clip=False, bbox=BOX if box else None, **kw)
def litera(fig, x, y, Hfig, l):
    fig.text(x / WFIG, y / Hfig, B(l), fontsize=9.5, ha="left", va="top")
def cykle(perm, z0=0):
    seen, out = set(), []
    for s in range(len(perm)):
        if s in seen: continue
        c, k = [], s
        while k not in seen: seen.add(k); c.append(k + z0); k = perm[k]
        out.append(c)
    return r"\quad ".join(r"$" + r"\!\to\!".join(map(str, c + [c[0]])) + r"$" for c in out)
def numery(ax, P, perm, cols, z0=0, top=True):
    for k in range(len(perm)):
        T(ax, P[f"bl{k}"], r"\textbf{%d}" % (k + z0), color=cols[k], box=True)
        if top: T(ax, P[f"tl{k}"], r"\textbf{%d}$\!\to\!$\textbf{%d}" % (k + z0, perm[k] + z0), color=cols[k], box=True)
def osie_theta(ax, P):
    T(ax, P["z0"], r"$\theta=0$", (-14, 0), ha="right"); T(ax, P["z1"], r"$\theta=2\pi$", (-14, 0), ha="right")
def opisz_warkocz(ax, P, img, perm, tytul=None, dolny=None):
    numery(ax, P, perm, BRC); osie_theta(ax, P)
    T(ax, P["ax_re"], r"$\mathrm{Re}\,\lambda$", (8, -8), ha="left", fs=7.0, color=S.GREY)
    T(ax, P["ax_im"], r"$\mathrm{Im}\,\lambda$", (2, 3), ha="left", fs=7.0, color=S.GREY)
    if tytul: T(ax, [img.shape[1] / 2, 0], tytul, (0, 2), va="bottom")
    if dolny: T(ax, [img.shape[1] / 2, img.shape[0]], dolny, (0, -2), va="top")
def pasma(ax, tag, ylabel=True):
    tj = -ARR[tag + "/traj_im"]; lo = ARR[tag + "/lo"]; hi = ARR[tag + "/hi"]; idl = -ARR[tag + "/ideal_im"]
    m_ = tj.mean(axis=1, keepdims=True); tj = tj - m_; lo = lo - m_; hi = hi - m_; idl = idl - idl.mean(axis=1, keepdims=True)
    for k in range(3):
        ax.plot(TH19, idl[:, k], color=S.GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.fill_between(TH19, lo[:, k], hi[:, k], color=S.BRANCH[k], alpha=0.22, lw=0, zorder=2)
        ax.plot(TH19, tj[:, k], color=S.BRANCH[k], lw=1.1, marker="osD"[k], ms=2.6 if k else 2.3, zorder=3)   # markers: legibility in greyscale
    ax.set_xlabel(r"$\theta/\pi$"); ax.set_xlim(0, 2 * (1 - 1 / 19))
    if ylabel: ax.set_ylabel(r"$-\mathrm{Im}\,\lambda_k$ (shift removed)")
def zapisz(fig, nm):
    fig.savefig(f"{OUT}/{nm}.pdf"); fig.savefig(f"{OUT}/{nm}.png", dpi=200); plt.close(fig); print("saved", f"{OUT}/{nm}.pdf")

# ===================================================================================== Fig. 1
def fig1():
    A, PA = wczytaj("f1_concept"); Bw, PB = wczytaj("f1_braid_ideal", (60, 30, 60, 40)); Ap, PP = wczytaj("f1_app", (10, 10, 70, 10))
    Hfig = 5.15; fig = plt.figure(figsize=(WFIG, Hfig))
    # row 1: (a) concept, (b) ideal braid
    h1 = 2.55; y1 = Hfig - 0.22 - h1
    a, wa = obraz(fig, A, 0.05, y1, h1, Hfig); b, wb = obraz(fig, Bw, 0.05 + wa + 0.55, y1, h1, Hfig)
    litera(fig, 0.02, Hfig - 0.02, Hfig, "a"); litera(fig, 0.05 + wa + 0.12, Hfig - 0.02, Hfig, "b")
    for k, off in ((0, (14, 10)), (1, (-14, 8)), (2, (14, -10))):
        T(a, PA[f"a{k}"], r"$\hat a_{%d}$" % k, off, color=WONG["blue"], box=True)
    T(a, PA["e21"], "one-way\ncascade", (22, -24), ha="left", box=True)
    T(a, PA["c"], r"feedback $c=|c|e^{i\theta}$", (-26, 8), ha="right", color="#a8457f", box=True)
    T(a, PA["dial"], r"phase $\theta$ swept", (22, 2), ha="left", box=True)
    T(a, PA["anc10"], "ancilla", (-16, 10), ha="right", color=WONG["verm"], box=True)
    T(a, PA["anc10_reset"], r"reset to $|0\rangle$", (-16, -6), ha="right", color=WONG["verm"], box=True)
    T(a, PA["anc21"], "collision\n(dashed)", (18, 10), ha="left", color=WONG["verm"], box=True)
    T(a, [A.shape[1] * 0.0, A.shape[0] * 1.0], r"reset $=$ engineered dissipation" "\n" r"hop $+$ collision $=$ one-way link", ha="left", va="bottom", fs=7.5)
    opisz_warkocz(b, PB, Bw, MJ["odra_t05"]["perm_ideal"], tytul=r"eigenvalues $\lambda_k(\theta)$, $\chi=\lambda^3-c$", dolny=cykle(MJ["odra_t05"]["perm_ideal"]) + r": three-cycle")
    # inset: c plane, loop around the EP3
    ins = fig.add_axes([(0.05 + wa + 0.55 + wb + 0.05) / WFIG, (y1 + 0.95) / Hfig, 0.95 / WFIG, 0.95 / Hfig]); t = np.linspace(0, 2 * np.pi, 200)
    ins.plot(np.cos(t), np.sin(t), color=WONG["purple"], lw=1.4); ins.add_patch(FancyArrowPatch((np.cos(1.0), np.sin(1.0)), (np.cos(1.25), np.sin(1.25)), arrowstyle="-|>", mutation_scale=9, color=WONG["purple"], lw=1.4))
    ins.plot([0], [0], marker="*", ms=8, color=S.EPCOL); ins.text(0.12, -0.28, r"EP$_3$", fontsize=7.5); ins.text(-1.0, 1.15, r"$c$ plane", fontsize=7.5)
    ins.text(0.75, -1.05, r"$|c|$", fontsize=7.0, color=WONG["purple"])
    ins.set_xlim(-1.35, 1.35); ins.set_ylim(-1.35, 1.35); ins.set_aspect("equal"); ins.axhline(0, color=S.FAINT, lw=0.6, zorder=0); ins.axvline(0, color=S.FAINT, lw=0.6, zorder=0)
    ins.set_xticks([]); ins.set_yticks([]); [s.set_visible(False) for s in ins.spines.values()]
    # row 2: (c) Trotter step, (d) application
    h2 = 1.95; y2 = 0.12; wc = 2.25
    C = fig.add_axes([0.25 / WFIG, (y2 + 0.15) / Hfig, wc / WFIG, (h2 - 0.25) / Hfig]); C.set_aspect("equal"); C.axis("off")
    krok(C); litera(fig, 0.02, y2 + h2 + 0.08, Hfig, "c")
    d, wd = obraz(fig, Ap, WFIG - 0.03 - (h2 * Ap.shape[1] / Ap.shape[0]), y2, h2, Hfig); litera(fig, WFIG - 0.03 - wd - 0.05, y2 + h2 + 0.08, Hfig, "d")
    fig.text((WFIG - 0.03 - wd + 0.12) / WFIG, (y2 + h2 + 0.08) / Hfig, r"potential use (proposal): one ring per cycle of $\sigma\in S_N$, rings in parallel", fontsize=FS, va="top")
    for nm, perm in (("N3", [1, 2, 0]), ("N2", [1, 0]), ("N4", [1, 2, 3, 0])):
        z0 = {"N3": 0, "N2": 3, "N4": 5}[nm]
        T(d, PP[f"{nm}_top"], cykle(perm, z0), (0, 4), va="bottom", box=True)
    T(d, PP["N3_chip"], "ring patch", (-10, -16), ha="center", color="#a8457f", fs=7.0, box=True)
    zapisz(fig, "fig1_concept_3d")

def krok(C):
    """(c) one Trotter step: hop, collision with L, ancilla reset (as in make_fig1_mechanism.py, panel c)"""
    ys = [3, 2, 1, 0]; x0, x1 = 0.2, 4.6
    for y, nm in zip(ys, [r"$\hat a_i$", r"$\hat a_j$", r"$\cdots$", "anc"]):
        C.plot([x0, x1], [y, y], color="k", lw=0.8, zorder=1); C.text(x0 - 0.15, y, nm, ha="right", va="center", fontsize=FL)
    C.add_patch(FancyBboxPatch((0.65, 1.75), 1.2, 1.5, boxstyle="round,pad=0.02", fc=S.CRE, ec="k", lw=0.8, zorder=2))
    C.text(1.25, 2.5, "hop\n(PRX,\nCZ)", ha="center", va="center", fontsize=FS, zorder=3)
    for y in (3, 2):
        C.add_patch(FancyArrowPatch((2.6, y), (2.6, 0.31), arrowstyle="-|>", color="#333333", lw=1.0, mutation_scale=8, zorder=2))
    C.plot([2.6, 2.6], [3, 2], "o", color="#333333", ms=2.5, zorder=3)
    C.add_patch(FancyBboxPatch((2.3, -0.25), 0.6, 0.5, boxstyle="round,pad=0.02", fc=S.YELL, ec="k", lw=0.8, zorder=2)); C.text(2.6, 0, "$L$", ha="center", va="center", fontsize=FL, zorder=3)
    C.add_patch(FancyBboxPatch((3.6, -0.22), 0.55, 0.44, boxstyle="square,pad=0.02", fc=WONG["verm"], ec="k", lw=0.8, zorder=2))
    C.text(3.875, 0, r"$|0\rangle$", ha="center", va="center", color="w", fontsize=FL, zorder=3); C.text(3.875, 0.4, "reset", ha="center", fontsize=FS, color=WONG["verm"])
    bxl, bxr, byb, byt, tick = 0.55, 4.35, -0.55, 3.5, 0.12
    for bx, sgn in ((bxl, +1), (bxr, -1)):
        C.plot([bx, bx], [byb, byt], color="k", lw=0.8); C.plot([bx, bx + sgn * tick], [byb, byb], color="k", lw=0.8); C.plot([bx, bx + sgn * tick], [byt, byt], color="k", lw=0.8)
    C.text(4.5, 1.5, r"$\times$ steps", ha="left", va="center", fontsize=FL)
    C.text(2.3, 3.95, r"one step of duration $dt$", ha="center", fontsize=FS)
    C.set_xlim(-0.7, 5.9); C.set_ylim(-0.7, 4.2)

# ===================================================================================== Fig. 2 (Odra)
def fig2():
    tags = [("odra_t05", "odra_v5/target:dt=0.5", r"target, $dt=0.5$"), ("odra_c05", "odra_v5/control:dt=0.5", r"control, $dt=0.5$"), ("odra_t015", "odra_v5/target:dt=0.15", r"target, $dt=0.15$")]
    imgs = [wczytaj(f"f2_{k}", (70, 30, 50, 30)) for k, _, _ in tags]
    colw = (WFIG - 0.1) / 3; wi = colw - 0.5; h3 = min(wi * im[0].shape[0] / im[0].shape[1] for im in imgs); Hfig = 0.42 + h3 + 0.15 + 2.05; fig = plt.figure(figsize=(WFIG, Hfig)); y3 = Hfig - 0.42 - h3
    for j, ((key, tag, tit), (img, P)) in enumerate(zip(tags, imgs)):
        x = 0.05 + j * colw + 0.42 + (wi - h3 * img.shape[1] / img.shape[0]) / 2; ax, w = obraz(fig, img, x, y3, h3, Hfig)
        r = RES[tag]; numery(ax, P, MJ[key]["perm_reported"], BRC); osie_theta(ax, P)
        T(ax, P["ax_re"], r"$\mathrm{Re}\,\lambda$", (2, -3), ha="left", fs=7.0, color=S.GREY); T(ax, P["ax_im"], r"$\mathrm{Im}\,\lambda$", (2, 3), ha="left", fs=7.0, color=S.GREY)
        fig.text((0.05 + j * colw + colw / 2) / WFIG, (Hfig - 0.04) / Hfig, tit + "\n" + r"%s %s, $P=%.2f$" % (r["type"], r"$(" + r"\,".join(map(str, r["perm"])) + r")$", r["P_want"]), ha="center", va="top", fontsize=FS)
        litera(fig, 0.05 + j * colw, Hfig - 0.02, Hfig, "abc"[j])
        a2 = fig.add_axes([(0.05 + j * colw + 0.52) / WFIG, 0.42 / Hfig, (colw - 0.62) / WFIG, 1.55 / Hfig]); pasma(a2, tag, ylabel=(j == 0))
        if j: a2.set_yticklabels([])
        a2.set_ylim(-3.1, 3.1)
    a2 = fig.axes[-1]
    h = [Line2D([], [], color=S.GREY, ls=(0, (3, 2)), lw=0.9), Line2D([], [], color=S.BRANCH[0], marker="o", ms=2.3, lw=1.1)]
    fig.axes[1].legend(h, ["ideal", r"measured, 68\% band"], loc="lower left", fontsize=6.5)
    zapisz(fig, "fig2_odra_3d")

# ===================================================================================== Fig. 3 (Aachen)
def fig3():
    C1, P1 = wczytaj("f3_chip1"); C2, P2 = wczytaj("f3_chip2"); WT, PT = wczytaj("f3_aachen_t05", (70, 30, 50, 30)); WC, PC = wczytaj("f3_aachen_c05", (70, 30, 50, 30))
    Hfig = 5.75; fig = plt.figure(figsize=(WFIG, Hfig)); hc = 2.2; yc = Hfig - 0.3 - hc
    a, wa = obraz(fig, C1, 0.05, yc, hc, Hfig); b, wb = obraz(fig, C2, WFIG - 0.05 - hc * C2.shape[1] / C2.shape[0], yc, hc, Hfig)
    litera(fig, 0.02, Hfig - 0.02, Hfig, "a"); litera(fig, WFIG - 0.05 - wb - 0.03, Hfig - 0.02, Hfig, "b")
    fig.text((0.05 + wa / 2) / WFIG, (Hfig - 0.04) / Hfig, r"run 1 (3 October): 14 copies on \texttt{ibm\_aachen}", ha="center", va="top", fontsize=FS)
    fig.text((WFIG - 0.05 - wb / 2) / WFIG, (Hfig - 0.04) / Hfig, r"run 2 (4 October): 13 copies, faulty patches excluded", ha="center", va="top", fontsize=FS)
    for ax, P, rows in ((a, P1, MJ["run1"]), (b, P2, MJ["run2"])):
        for k, r in enumerate(rows):
            mk = r"\checkmark" if r["ok"] else r"$\times$"
            T(ax, P[f"p{k}"], mk, (0, 0), fs=7.5, color=INK, box=True)
    h = [Line2D([], [], color=CFGC[c], marker="o", ms=4, lw=2) for c in ("T05", "C05", "T015", "T030")]
    fig.legend(h, [r"target $dt=0.5$", r"control $dt=0.5$", r"target $dt=0.15$", r"target $dt=0.3$"], loc="upper center", ncol=4, fontsize=7.0, bbox_to_anchor=(0.5, (yc - 0.0) / Hfig), handlelength=1.6, columnspacing=1.2)
    fig.text(0.5, (yc - 0.22) / Hfig, r"\checkmark/$\times$: single copy returns / misses the intended class; black ring: ancilla stuck near $|1\rangle$ (qubits 41, 127)", ha="center", va="top", fontsize=7.0)
    # row 2: 3D braids (T05, C05, run 1) and (e) bootstrap frequencies
    hw = 2.2; yw = 0.15
    c, wc = obraz(fig, WT, 0.15, yw, hw, Hfig); d, wd = obraz(fig, WC, 0.15 + wc + 0.25, yw, hw, Hfig)
    for ax, P, key, tag, tit, x in ((c, PT, "aachen_t05", "aachen/T05", r"target, 3 copies pooled", 0.15), (d, PC, "aachen_c05", "aachen/C05", r"control, 8 copies pooled", 0.15 + wc + 0.25)):
        numery(ax, P, MJ[key]["perm_reported"], BRC); osie_theta(ax, P)
        r = RES[tag]; fig.text((x + (wc if ax is c else wd) / 2) / WFIG, (yw + hw + 0.12) / Hfig, tit + "\n" + r"%s $(%s)$" % (r["type"], r"\,".join(map(str, r["perm"]))), ha="center", va="bottom", fontsize=FS)
    litera(fig, 0.02, yw + hw + 0.5, Hfig, "c"); litera(fig, 0.15 + wc + 0.12, yw + hw + 0.5, Hfig, "d")
    xe = 0.15 + wc + 0.25 + wd + 0.75; e = fig.add_axes([xe / WFIG, (yw + 0.85) / Hfig, (WFIG - xe - 0.08) / WFIG, (hw - 0.75) / Hfig]); litera(fig, xe - 0.62, yw + hw + 0.5, Hfig, "e")
    kropki(e)
    zapisz(fig, "fig3_aachen_3d")

def kropki(ax):
    """(e) bootstrap frequency of the intended class, copies and pools (as make_fig3_aachen.py, panel c)"""
    groups = [("T05", r"target" "\n" r"$dt{=}0.5$", "3-cycle"), ("C05", r"control" "\n" r"$dt{=}0.5$", "identity"), ("T015", r"target" "\n" r"$dt{=}0.15$", "3-cycle"), ("T030", r"target" "\n" r"$dt{=}0.3$", "3-cycle")]
    fault = set(SENS["fault_patches"])
    def strip(xs, ps, bad, col, mk):
        for x, p, b in zip(xs, ps, bad): ax.plot([x], [p], marker="x" if b else mk, ms=4.0 if b else 3.2, color=S.GREY if b else col, mfc="none" if b else col, lw=0, mew=1.0)
    for g, (name, lab, want) in enumerate(groups):
        sg = RES[f"aachen/{name}"].get("singles", [])
        if not sg:   # T015/T030: single copies from compute_3d.json (analysis.json of run 1)
            sg = [dict(P=r["P"], patch=-1) for r in MJ["run1"] if r["cfg"] == name]
        xs = g - 0.34 + np.linspace(0.0, 0.26, max(len(sg), 2))[:len(sg)] if len(sg) > 1 else [g - 0.2]
        strip(xs, [s["P"] for s in sg], [s["patch"] in fault for s in sg], S.BRANCH[0], "o")
        if name in SENS:
            pa = SENS[name]["boot_all"].get(want, 0.0); ax.plot([g - 0.38, g - 0.06], [pa, pa], color=INK, lw=1.2)
            if "boot_good" in SENS[name]: pg = SENS[name]["boot_good"].get(want, 0.0); ax.plot([g - 0.38, g - 0.06], [pg, pg], color=INK, lw=1.0, ls=(0, (2, 1.5)))
        if name in R2:
            cs = [x for x in R2["run2"] if x["cfg"] == name]; xs2 = g + 0.1 + np.linspace(0.0, 0.26, max(len(cs), 2))[:len(cs)] if len(cs) > 1 else [g + 0.2]
            strip(xs2, [x["P"] for x in cs], [False] * len(cs), S.BRANCH[1], "^")
            pr = R2[name]["run2_all"].get(want, 0.0); ax.plot([g + 0.06, g + 0.38], [pr, pr], color=S.BRANCH[1], lw=1.4)
    ax.axhline(0.95, color=S.FAINT, lw=0.7, zorder=0); ax.text(3.55, 0.955, r"0.95", fontsize=6.5, color=S.GREY, ha="right", va="bottom")
    ax.set_xticks(range(4)); ax.set_xticklabels([g[1] for g in groups], fontsize=6.8); ax.set_xlim(-0.55, 3.6); ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"bootstrap $P$(intended class)")
    h = [Line2D([], [], marker="o", color=S.BRANCH[0], ms=3.2, lw=0), Line2D([], [], marker="^", color=S.BRANCH[1], ms=3.2, lw=0), Line2D([], [], marker="x", color=S.GREY, ms=4, lw=0),
         Line2D([], [], color=INK, lw=1.2), Line2D([], [], color=S.BRANCH[1], lw=1.4)]
    ax.legend(h, ["run 1, copy", "run 2, copy", "faulty ancilla", "pooled, run 1", "pooled, run 2"], loc="upper center", fontsize=6.0, ncol=2, handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(0.45, -0.30), labelspacing=0.25)

# ===================================================================================== Fig. 5 (v7, model)
def fig5():
    N, PN = wczytaj("f5_network"); W1, P1 = wczytaj("f5_v7_b0.2", (70, 30, 50, 30)); W2, P2 = wczytaj("f5_v7_b1.4", (70, 30, 50, 30))
    wa = 2.55; ha_ = wa * N.shape[0] / N.shape[1]; wb = (WFIG - wa - 0.05 - 3 * 0.45) / 2; h = wb * W1.shape[0] / W1.shape[1]
    Hfig = h + 0.55; fig = plt.figure(figsize=(WFIG, Hfig)); y = 0.05
    a, wa = obraz(fig, N, 0.05, (Hfig - ha_) / 2 - 0.1, ha_, Hfig); litera(fig, 0.02, Hfig - 0.02, Hfig, "a")
    for k, off in ((0, (-14, 6)), (1, (0, 14)), (2, (14, 6))): T(a, PN[f"a{k}"], r"$\hat a_{%d}$" % k, off, color=WONG["blue"], box=True)
    T(a, PN["e20"], r"short path $b$", (0, -12), color="#2b7bb0", box=True); T(a, PN["c"], r"$c=e^{i\theta}$", (-22, 6), ha="right", color="#a8457f", box=True)
    T(a, PN["e21"], "long path", (14, 6), ha="left", box=True)
    x = 0.05 + wa + 0.75
    for j, (img, P, key, b, lab) in enumerate(((W1, P1, "v7_b0.2", 0.2, "three-cycle"), (W2, P2, "v7_b1.4", 1.4, "transposition"))):
        ax, w = obraz(fig, img, x, y, h, Hfig); numery(ax, P, MJ[key]["perm"], BRC); osie_theta(ax, P)
        fig.text((x + w / 2) / WFIG, (Hfig - 0.04) / Hfig, r"computed, $b=%.1f$" % b + "\n" + lab + ": " + cykle(MJ[key]["perm"]), ha="center", va="top", fontsize=FS)
        litera(fig, x - 0.4, Hfig - 0.02, Hfig, "bc"[j]); x += w + 0.45
    zapisz(fig, "fig5_competition_3d")

# ===================================================================================== Fig. of the Odra architecture (IQM Spark)
def fig6():
    A, PA = wczytaj("f6_spark_chip", (10, 10, 10, 10)); Bw, PB = wczytaj("f6_spark_w", (10, 10, 10, 10))
    LAY = [2, 3, 0, 4, 1]   # final layout from the checkpoint of 29.09 (spark_v5_ckpt.json), logical -> physical
    h = 2.7; Hfig = h + 0.62; fig = plt.figure(figsize=(WFIG, Hfig))
    a, wa = obraz(fig, A, 0.05, 0.12, h * 0.8, Hfig); b, wb = obraz(fig, Bw, WFIG - 0.05 - h * Bw.shape[1] / Bw.shape[0], 0.05, h, Hfig)
    litera(fig, 0.02, Hfig - 0.02, Hfig, "a"); litera(fig, WFIG - 0.05 - wb - 0.1, Hfig - 0.02, Hfig, "b")
    fig.text((0.05 + wa / 2) / WFIG, (Hfig - 0.04) / Hfig, r"IQM Spark \emph{Odra}: five transmons in a star", ha="center", va="top", fontsize=FS)
    fig.text((WFIG - 0.05 - wb / 2) / WFIG, (Hfig - 0.04) / Hfig, r"the ring circuit on the star (positions at readout)", ha="center", va="top", fontsize=FS)
    for q in range(5):
        off = {2: (0, -14), 0: (-16, 8), 1: (16, 8), 3: (-16, -8), 4: (16, -8)}[q]
        T(a, PA[f"Q{q}"], r"QB%d" % (q + 1), off, box=True)
    T(a, PA["C3"], "tunable\ncoupler", (-22, -4), ha="right", fs=7.0, box=True)
    T(a, PA["R0"], "readout\nresonator", (-4, -16), ha="center", fs=7.0, box=True)
    T(a, [A.shape[1] * 0.0, 0], r"$T_1=16.3~\mu$s, $T_2^{\rm R}=4.4~\mu$s, CZ 99.12\%," "\n" r"readout 98\%, reset 1.57~$\mu$s (24 September 2026)", ha="left", va="bottom", fs=7.0)
    nm = {0: r"$\hat a_0$", 1: r"$\hat a_1$", 2: r"$\hat a_2$", 3: "anc", 4: "anc"}
    for lq in range(5):
        T(b, PB[f"L{lq}"], nm[lq], (0, 12), color=WONG["blue"] if lq < 3 else WONG["verm"], box=True)
        ph = LAY[lq]; T(b, PB[f"Q{ph}"], r"QB%d" % (ph + 1), (16, -8), ha="left", fs=7.0, box=True)
    T(b, [Bw.shape[1] * 1.0, Bw.shape[0] * 1.0], r"32 CZ, 1 reset, $4.7~\mu$s per circuit;" "\n" r"leaf--leaf gates routed through QB3", ha="right", va="bottom", fs=7.0)
    zapisz(fig, "fig6_spark_3d")

if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig5", "fig6"]
    for w in which: globals()[w]()
