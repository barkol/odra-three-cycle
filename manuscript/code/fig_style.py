#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared figure design system for the monodromy manuscript.

LaTeX/Computer-Modern text (with an automatic mathtext-cm fallback if the TeX
toolchain is unavailable), Wong colour-blind-safe palette with FIXED semantic
roles across all figures, the column widths, clean
minimalist axes.  Every generator does `import fig_style as S; S.apply()` and
labels panels via `S.panel(ax, 'a')`.
"""
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Wong colour-blind-safe palette, fixed semantic roles -------------------
INK   = "#1a1a1a"      # text / axes
GREY  = "#8c8c8c"      # secondary / demoted (reference curve, grey dashed)
FAINT = "#dcdcdc"      # guides / faint outlines
# eigenvalue branches k=0,1,2 = vermillion/blue/green; 4th branch = sky (NOT a
# second orange); 5th = reddish purple (spectator)
BRANCH = ["#D55E00", "#0072B2", "#009E73", "#56B4E9", "#CC79A7"]
CRE   = "#CC79A7"      # Re c (control, reddish purple)
CIM   = "#56B4E9"      # Im c (control, sky blue)
LOOP  = "#CC79A7"      # feedback link / feedback-phase control (reddish purple = control
                       # role; bluish green #009E73 is reserved for eigenvalue branch k=2)
EPCOL = "#1a1a1a"      # exceptional-point marker (black star)
ACCENT= "#D55E00"      # highlight / dominant (vermillion)
GAIN  = "#D55E00"      # gain-dominant
POS   = "#0072B2"; NEG = "#D55E00"
YELL  = "#F0E442"      # Wong yellow (jump-operator box etc.)

# ---- figure widths (inches) ---------------------------
COL1 = 3.46            # single column  (88 mm)
COL15 = 5.31           # 1.5 column    (135 mm)
COL2 = 7.09            # double column (180 mm)

_USETEX = None


def _usetex_ok():
    """Probe once whether text.usetex actually renders in this environment."""
    global _USETEX
    if _USETEX is not None:
        return _USETEX
    if not (shutil.which("latex") and shutil.which("dvipng")):
        _USETEX = False
        return _USETEX
    try:
        with matplotlib.rc_context({"text.usetex": True, "font.family": "serif"}):
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, r"$\sqrt{3}$ \textbf{a}")
            fig.canvas.draw()
            plt.close(fig)
        _USETEX = True
    except Exception:
        _USETEX = False
    return _USETEX


def apply():
    """Apply the shared rcParams. Call once, right after importing fig_style."""
    if _usetex_ok():
        text_rc = {
            "text.usetex": True,
            "text.latex.preamble":
                r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
        }
    else:  # uniform fallback: Computer-Modern mathtext + serif
        text_rc = {
            "text.usetex": False,
            "mathtext.fontset": "cm",
            "font.family": "serif",
        }
    plt.rcParams.update(text_rc)
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.4,
        "axes.linewidth": 0.7, "lines.linewidth": 1.6,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.dpi": 150, "savefig.dpi": 400,
        # no savefig.bbox='tight': every figure is saved at its declared width
        # (S.COL2 = 7.09 in = 510.2 pt) so \includegraphics[width=\linewidth]
        # yields identical effective font sizes across all figures.
        "savefig.pad_inches": 0.02,
        "axes.axisbelow": True,
    })


def panel(ax, letter, dx=-0.02, dy=1.04, **kw):
    """Bold Nature-style panel label (bare lowercase letter), upper-left."""
    if plt.rcParams.get("text.usetex", False):
        ax.text(dx, dy, r"\textbf{%s}" % letter, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.5, **kw)
    else:
        ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
                ha="right", va="bottom", fontsize=9.5, **kw)


def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    return ax
