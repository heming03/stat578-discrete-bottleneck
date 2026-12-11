"""Figure of block E14 (the backbone's class access against the word's class information, two ways of filling the codebook), from runs_synth/syn14_*; no number is typed in.
    python make_e14_figure.py        ->  ../report/figs_core/fig_synth_backbone_word.pdf (+ .png)
(a) the 12,000-step runs: means over five seeds at every recorded step from step 1,000 on (before it all arms pass through a short excursion, listed in runs_core/posthoc_e14.txt), in the plane (word's I(M; class), exact over the clean states) x (Sender backbone's linear-probe class bits); a few steps are labelled.
(b) every run's end point at 6,000 steps (open circles) and 12,000 steps (filled diamonds).  Dotted: y = x (the backbone reads as many bits as the word carries).  Both are measured on clean states: the word exactly over all 5,184, the linear probe on a random sample of them.
Made after the E14 gate had been read (descriptive).
"""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import synth14_gate as G
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style
from posthoc_e14 import trajectories

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"B": INK, "R": BLUE, "P3": ORANGE}
LAB = {"B": "standard recipe", "R": "revival", "P3": "balance weight 0.3"}


def main():
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), sharex=True, sharey=True)
    top = math.log2(6)
    for ax in axs:
        ax.plot([0, top], [0, top], color=MUTED, lw=0.9, ls=":", zorder=1)
    ax = axs[0]
    for arm in ("B", "R", "P3"):
        tr = trajectories(12000, arm)
        steps = [s for s in sorted(tr[0]) if s >= 1000]
        x = [float(np.mean([t[s][1] for t in tr])) for s in steps]
        y = [float(np.mean([t[s][0] for t in tr])) for s in steps]
        ax.plot(x, y, color=COL[arm], lw=1.4, zorder=3)
        ax.scatter(x, y, s=11, color=COL[arm], zorder=4)
        for s, xv, yv in zip(steps, x, y):
            if (arm == "R" and s in (1000, 2500, 12000)) or (arm == "P3" and s in (6000, 9000, 12000)):
                dx, dy, ha = {("R", 1000): (7, 1, "left"), ("R", 2500): (-6, 2, "right"), ("R", 12000): (-4, 6, "right"),
                              ("P3", 6000): (6, -9, "left"), ("P3", 9000): (6, -6, "left"), ("P3", 12000): (6, -2, "left")}[(arm, s)]
                ax.annotate("%s" % format(s, ","), (xv, yv), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7, color=MUTED)
    ax.set_title("(a) from step 1,000 (12,000-step runs, means)", fontsize=9, loc="left")
    ax.set_ylabel("Sender backbone: class bits (linear probe)")
    ax = axs[1]
    for arm in ("B", "R", "P3"):
        for T, marker, kw in ((6000, "o", dict(facecolors="none", edgecolors=COL[arm], linewidths=1.0, s=22)), (12000, "D", dict(color=COL[arm], linewidths=0, s=20))):
            rows = [G.run_stats(HERE, T, arm, s) for s in G.SEEDS]
            ax.scatter([r["I_class"] for r in rows], [r["B"] for r in rows], marker=marker, zorder=3, **kw)
    ax.set_title("(b) each run at the end", fontsize=9, loc="left")
    for ax in axs:
        ax.set_xlim(-0.03, 1.05)
        ax.set_ylim(0, top * 1.0)
        ax.set_xlabel("word: $I(M;$ class$)$ (bit)")
    handles = [Line2D([], [], color=COL[a], lw=1.4, marker="o", ms=3.5, label=LAB[a]) for a in ("B", "R", "P3")]
    handles += [Line2D([], [], color=INK, marker="o", markerfacecolor="white", ls="", ms=5, label="6,000 steps"),
                Line2D([], [], color=INK, marker="D", ls="", ms=4.5, label="12,000 steps"),
                Line2D([], [], color=MUTED, lw=0.9, ls=":", label="$y=x$")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.07), handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig_synth_backbone_word")


if __name__ == "__main__":
    main()
