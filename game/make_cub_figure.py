"""Figure of block CUb (do the history effects of block CU survive a restart of the learning rate at the switch?), drawn from runs/*/readouts.json through the loaders of cub_gate.py; no number is typed in.
Written 2026-11-27 while block CUb was running, before any of its results was read.

    python make_cub_figure.py [--root DIR]     ->  ../report/figs_core/fig_curriculum_restart.pdf (+ .png)

The letters name the policy of the first and of the second half of the 100 epochs (F = full augmentation, C = crop and flip only); one word of V = 128.  Hollow: one cosine over the 100 epochs (block CU and the
main sweep); filled: the learning rate restarted at the switch, each half with its own warm-up and cosine (block CUb).
(a) the Sender's linear probe (%) of FF, CF, FC, CC under both schedules; dots = seeds 0-4, diamonds = means.  (b) the history contrasts under both schedules, per seed and as means with 95% t intervals: the
trace of a jittered first half FC - CC (rules CUb1, CUb4), the deficit of a jitter-free first half FF - CF (CUb2, CUb3) and the order at a fixed dose FC - CF (CUb5); the dashed line is the registered 3-point
threshold of CUb1, CUb2 and CUb5 (they are about the restart).  Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import cub_gate as G
from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
ORDERS = ("FF", "CF", "FC", "CC")
COL = {"FF": AQUA, "CF": INK, "FC": BLUE, "CC": ORANGE}
CONTRASTS = (("FC", "CC", "FC - CC\ntrace"), ("FF", "CF", "FF - CF\ndeficit"), ("FC", "CF", "FC - CF\norder, fixed dose"))


def dots(ax, x, vals, color, filled, size=12):
    kw = dict(color=color, linewidths=0) if filled else dict(facecolors="none", edgecolors=color, linewidths=0.8)
    ax.scatter([x] * len(vals), vals, s=size, alpha=0.65, zorder=3, **kw)


def build(root, name="fig_curriculum_restart"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in G.RULES):
        print("block CUb: runs missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    c = G.cells(root)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": (1.25, 1.0)})
    ax = axs[0]
    for i, k in enumerate(ORDERS):
        for off, key, filled in ((-0.14, k, False), (0.14, k + "r", True)):
            vals = [x for x in c[key] if x is not None]
            if not vals:
                continue
            dots(ax, i + off, vals, COL[k], filled)
            kw = dict(color=COL[k]) if filled else dict(facecolors="white", edgecolors=COL[k], linewidths=1.2)
            ax.scatter([i + off], [np.mean(vals)], s=40, marker="D", zorder=4, **kw)
    ax.set_xticks(range(len(ORDERS)))
    ax.set_xticklabels(ORDERS, fontsize=7.5)
    ax.set_ylabel("Sender linear probe (%)", fontsize=7.5)
    ax.set_title("(a) one word, V = 128: four policy orders", loc="left", fontsize=8)
    ax.legend(handles=[Line2D([], [], marker="D", ls="", mfc="white", mec=INK, label="one cosine (block CU)"),
                       Line2D([], [], marker="D", ls="", color=INK, label="restarted at the switch (CUb)")], fontsize=6.5, frameon=False, loc="best")
    ax = axs[1]
    for i, (a, b, lab) in enumerate(CONTRASTS):
        for off, ka, kb, filled in ((-0.14, a, b, False), (0.14, a + "r", b + "r", True)):
            if any(x is None for x in c[ka] + c[kb]):
                continue
            d = [x - y for x, y in zip(c[ka], c[kb])]
            dots(ax, i + off, d, MUTED, filled, size=9)
            m, lo, hi = G.interval(d)
            ax.errorbar([i + off], [m], yerr=[[m - lo], [hi - m]], fmt="D", ms=5, color=INK, mfc=INK if filled else "white", mec=INK, elinewidth=1.0, capsize=2, zorder=5)
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.axhline(3.0, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(CONTRASTS)))
    ax.set_xticklabels([lab for _, _, lab in CONTRASTS], fontsize=7)
    ax.set_xlim(-0.5, len(CONTRASTS) - 0.5)
    ax.set_ylabel("difference of the probe (points)", fontsize=7.5)
    ax.set_title("(b) history contrasts, both schedules", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
