"""Figure of block LG (what stays and what moves when the augmentation is switched at epoch 50, one word of V = 128 on CIFAR-10): the four restart curricula, means over seeds 5-9 at every audited snapshot from
epoch 4 on, drawn from runs_core/stability/lg_V128_*.json and the untrained backbones of runs/floor_s0-4; no number is typed in.  Made after the LG gate had been read (descriptive).
    python make_lg_figure.py        ->  ../report/figs_core/fig_lg_switch.pdf (+ .png)       (FIG_OUT=<folder> writes it there instead)
(a) distinct symbols used on the 10,000 clean test images; (b) the word's excess information about saturation (five bins); (c) the same about the class; (d) the Sender backbone's linear probe (%), dotted: the
untrained backbones.  Colour: the augmentation of the first half (blue full, orange crop-and-flip); dashed: the other augmentation from epoch 50 on; the vertical line marks the switch and the restart of the
learning rate.  Figure 2 of the report: drawn at the width of the page in Computer Modern (paper_context of make_core_figures.py).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from make_core_figures import BLUE, ORANGE, PAPER_INK, PAPER_MUTED, PAPER_W, paper_context, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS = ["4", "10", "25", "26", "40", "49", "50", "51", "52", "55", "60", "75", "76", "90", "98", "99", "final"]
ARMS = [("FFr", BLUE, "-", "full, then full"), ("CCr", ORANGE, "-", "crop, then crop"), ("FCr", BLUE, "--", "full, then crop"), ("CFr", ORANGE, "--", "crop, then full")]
PANELS = [("(a) symbols in use", (0, 45), lambda c: c["used"]),
          ("(b) saturation (bit)", (0, 0.75), lambda c: c["excess_mi_bits"]["saturation"]),
          ("(c) class (bit)", (0, 1.1), lambda c: c["excess_mi_bits"]["class"]),
          ("(d) linear probe (%)", (30, 72), lambda c: 100 * c["probe"]["linear_acc"])]


def series(arm, fn):
    rows = []
    for s in range(5, 10):
        d = json.load(open(os.path.join(HERE, "runs_core", "stability", "lg_V128_%s_s%d.json" % (arm, s))))
        rows.append([fn(d["per_checkpoint"][e]) for e in EPOCHS])
    return np.mean(np.array(rows, float), axis=0)


def main():
    x = [100 if e == "final" else int(e) for e in EPOCHS]
    floor = float(np.mean([json.load(open(os.path.join(HERE, "runs", "floor_s%d" % s, "readouts.json")))["sender"]["linear"]["acc"] for s in range(5)]))
    floor = floor * 100 if floor <= 1 else floor
    ink, muted = PAPER_INK, PAPER_MUTED
    with paper_context({"axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9}):
        fig, axs = plt.subplots(1, 4, figsize=(PAPER_W, 2.3), sharex=True)
        fig.subplots_adjust(left=0.05, right=0.995, top=0.88, bottom=0.33, wspace=0.55)
        for ax, (title, ylim, fn) in zip(axs, PANELS):
            for arm, col, ls, _ in ARMS:
                ax.plot(x, series(arm, fn), color=col, ls=ls, lw=1.6, marker="o", ms=2.6, zorder=3)
            ax.axvline(50, color=muted, lw=0.9, ls=":", zorder=1)
            ax.set_title(title, loc="left", pad=5)
            ax.set_xlim(0, 103)
            ax.set_xticks([0, 50, 100])
            ax.set_ylim(*ylim)
            ax.set_xlabel("epoch")
        axs[3].axhline(floor, color=ink, lw=0.9, ls=(0, (1, 2)), zorder=2)
        handles = [Line2D([], [], color=c, ls=ls, lw=1.6, label=lab) for _, c, ls, lab in ARMS]
        handles += [Line2D([], [], color=ink, lw=0.9, ls=(0, (1, 2)), label="untrained backbone")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, handlelength=2.2, columnspacing=1.2, handletextpad=0.5)
        save(fig, "fig_lg_switch")


if __name__ == "__main__":
    main()
