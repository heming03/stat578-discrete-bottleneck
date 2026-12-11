"""Figure of block CU (does the order of the augmentation policies matter for a narrow channel on CIFAR-10?), drawn from runs/*/readouts.json through the loaders of cu_gate.py; no number is typed in.

    python make_cu_figure.py [--root DIR]     ->  ../report/figs_core/fig_curriculum_cifar.pdf (+ .png)

The letters name the policy of the first and of the second half of the 100 epochs (F = full augmentation, C = crop and flip only; the learning-rate schedule is one cosine over the 100 epochs in every cell).
(a) one word of V = 128: the Sender's linear probe (%) of FF, CF, FC, CC; dots = seeds 0-4, diamonds = means; (b) the continuous message: FF, FC, CC (seeds 0-2);
(c) the share of the gap between the constant policies that a full-augmentation first half keeps, S = (FC - CC) / (FF - CC), per seed, for the two channels (seeds 0-2).
Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cu_gate as G
from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
COL = {"FF": AQUA, "CF": INK, "FC": BLUE, "CC": ORANGE}


def build(root, name="fig_curriculum_cifar"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("CU1", "CU2", "CU3")):
        print("block CU: runs missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    c = G.cells(root)
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    for ax, ch, order, title in ((axs[0], "V128", ("FF", "CF", "FC", "CC"), "(a) one word, V = 128"), (axs[1], "cont", ("FF", "FC", "CC"), "(b) continuous message")):
        for i, k in enumerate(order):
            vals = [x for x in c["%s %s" % (ch, k)] if x is not None]
            if vals:
                ax.scatter([i] * len(vals), vals, s=10, color=COL[k], alpha=0.55, linewidths=0, zorder=3)
                ax.scatter([i], [np.mean(vals)], s=34, marker="D", color=COL[k], zorder=4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, fontsize=7.5)
        ax.set_ylabel("Sender linear probe (%)", fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=8)
    ax = axs[2]
    for j, (ch, lab, colr) in enumerate((("V128", "one word", BLUE), ("cont", "continuous", MUTED))):
        fc, cc, ff = c["%s FC" % ch][:3], c["%s CC" % ch][:3], c["%s FF" % ch][:3]
        if all(x is not None for x in fc + cc + ff):
            sh = [(a - b) / (d - b) for a, b, d in zip(fc, cc, ff)]
            ax.scatter([j] * len(sh), sh, s=10, color=colr, alpha=0.55, linewidths=0, zorder=3)
            ax.scatter([j], [np.mean(sh)], s=34, marker="D", color=colr, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["one word", "continuous"], fontsize=7.5)
    ax.set_xlim(-0.6, 1.6)
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.set_ylabel("share of the FF - CC gap kept by FC", fontsize=7.5)
    ax.set_title("(c) how much of the history is kept", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
