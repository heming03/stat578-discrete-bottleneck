"""Figure of blocks E10 and E10b (the class's share of the word against the ceiling of a competitor-keeping code), drawn from runs_synth/syn10_* and syn10b_*; no number is typed in.  Written before any E10b run.

    python make_synth10b_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_ceiling.pdf (+ .png)

Two panels, the worlds d4 (S_c = 72 colour-by-position states) and d0 (S_c = 8 colour states).  Each point is one run: x = the number of symbols that its final word uses on the 5,184 clean states, y = the exact
class share of the word (I(M; class) / log2 6).  Line: g(n).  Colour: the arm (B the recipe, R with the revival, P balance weight 0.1).  Hollow circles: block E10, after whose results g was chosen (so they do not
test it); filled diamonds: block E10b, at vocabulary sizes that had not been run.  Written only when every rule of the E10b gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import synth10b_gate as G
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
ARM_COL = {"B": INK, "R": BLUE, "P": ORANGE}
PANELS = (("d4", "(a) d4: the competitors are colour x position (72 states)", (16, 32, 64, 72, 96, 128, 192, 256), (16, 300)),
          ("d0", "(b) d0: the competitor is the colour (8 states)", (4, 6, 8, 12, 16, 24, 32), (3.7, 36)))


def points(root, prefix):
    """[(world, arm, symbols used, exact class share)] of every run of a block present under root"""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "runs_synth", prefix + "_d*", "codes.npy"))):
        parts = os.path.basename(os.path.dirname(p)).split("_")
        w, arm = parts[1], parts[3]
        c = np.load(p).astype(np.int64)
        out.append((w, arm, int(np.unique(c).size), G.exact_share(c, "shape")))
    return out


def build(root, name="fig_synth_ceiling"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in G.RULES):
        print("block E10b: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    old, new = points(root, "syn10"), points(root, "syn10b")
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.3))
    for ax, (w, title, ticks, xlim) in zip(axs, PANELS):
        Sc = G.SC[w]
        ns = np.arange(int(xlim[0]), int(xlim[1]) + 1)
        ax.plot(ns, [ceiling_share(int(n), Sc) for n in ns], color=MUTED, lw=1.1, zorder=2)
        ax.axvline(Sc, color=MUTED, lw=0.8, ls=":", zorder=1)
        for w_, arm, k, s in old:
            if w_ == w:
                ax.scatter([k], [s], s=17, marker="o", facecolors="none", edgecolors=ARM_COL[arm], linewidths=0.9, zorder=3)
        for w_, arm, k, s in new:
            if w_ == w:
                ax.scatter([k], [s], s=20, marker="D", color=ARM_COL[arm], linewidths=0, alpha=0.85, zorder=4)
        ax.set_xscale("log", base=2)
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=6.5)
        ax.minorticks_off()
        ax.set_ylim(-0.04, 0.84)
        ax.set_xlabel("symbols that the word uses (clean states)", fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=8)
    axs[0].set_ylabel("class share of the word", fontsize=7.5)
    handles = [Line2D([], [], color=MUTED, lw=1.1, label="g(n): ceiling of a competitor-keeping code"),
               Line2D([], [], color=MUTED, lw=0.8, ls=":", label="number of competitor states")]
    handles += [Line2D([], [], color=ARM_COL[a], marker="s", ls="", ms=5, label=lab) for a, lab in (("B", "B: standard recipe"), ("R", "R: revival of unused symbols"), ("P", "P: balance weight 0.1"))]
    handles += [Line2D([], [], color=INK, marker="o", markerfacecolor="white", ls="", ms=5, label="open: block E10 (g chosen after it)"),
                Line2D([], [], color=INK, marker="D", ls="", ms=5, label="filled: block E10b (new sizes)")]
    axs[0].legend(handles=handles, fontsize=6.2, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
