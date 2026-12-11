"""Figure of the ladder from SimCLR to the referential game and on to narrow channels (block L), drawn from runs_core/ladder_verdict.json only.
    python make_ladder_figure.py   ->  ../report/figs_core/fig_ladder.pdf (+ .png)
Bars: Sender linear probe (%), seed means, dots = seeds; the numbers between the pipeline rungs are the cost of each change; the right part continues the ladder with narrower
channels (existing runs).  All runs use the full augmentation (blue).  One path, one order: the costs of the factors can interact."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from make_core_figures import BLUE, GRID, INK, MUTED, save

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    v = json.load(open(os.path.join(HERE, "runs_core", "ladder_verdict.json")))
    cells, stage = v["cells"], v["stage"]
    keys = list(cells)
    rungs = [("SimCLR\nT = 0.5", cells[keys[0]]), ("SimCLR\nT = 0.1", cells[keys[1]]), ("separate\nencoders", cells[keys[2]]), ("+ linear\nheads", cells[keys[3]]), ("+ one-sided\nloss (= game)", cells[keys[4]])]
    narrow = [("128 bits", stage["128 bits"]["mean"]), ("32 bits", stage["32 bits"]["mean"]), ("16 bits", stage["16 bits"]["mean"]), ("one word\nV = 2048", stage["one word, V = 2048"]["mean"]),
              ("one word\nV = 128", stage["one word, V = 128"]["mean"]), ("7 bits", stage["7 bits"]["mean"])]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    x = np.arange(len(rungs) + len(narrow))
    for i, (lab, c) in enumerate(rungs):
        ax.bar(i, c["mean"], color=BLUE, width=0.62, zorder=2)
        ax.scatter([i] * len(c["values"]), c["values"], s=9, color=INK, zorder=3, linewidths=0)
        ax.text(i, c["mean"] + 1.2, "%.1f" % c["mean"], ha="center", fontsize=8, color=INK)
    costs = v["costs"]
    for i, (k, lab) in enumerate((("c0_temperature", "temperature"), ("c1_weight_sharing", "no weight\nsharing"), ("c2_heads", "heads"), ("c3_loss", "loss"))):
        ax.annotate("-%.1f" % costs[k], xy=(i + 0.5, min(rungs[i][1]["mean"], rungs[i + 1][1]["mean"]) - 6.0), ha="center", fontsize=8, color=MUTED)
    for j, (lab, m) in enumerate(narrow):
        i = len(rungs) + j
        ax.bar(i, m, color=BLUE, alpha=0.55, width=0.62, zorder=2)
        ax.text(i, m + 1.2, "%.1f" % m, ha="center", fontsize=8, color=INK)
    ax.axvline(len(rungs) - 0.5, color=MUTED, lw=0.8, ls="--")
    ax.text(len(rungs) - 0.45, 5, "narrower channels\n(existing runs)", fontsize=8, color=MUTED, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in rungs] + [l for l, _ in narrow], fontsize=7.5)
    ax.set_ylabel("Sender linear probe, CIFAR-10 (%)")
    ax.set_ylim(0, 95)
    ax.grid(axis="x", visible=False)
    ax.set_title("From SimCLR to the referential game, one factor at a time, and on to narrow channels (full augmentation, seed means)", loc="left", fontsize=9)
    save(fig, "fig_ladder")


if __name__ == "__main__":
    main()
