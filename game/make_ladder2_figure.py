"""Figure of block L2 (the complete 2 x 2 x 2 factorial of the ladder from SimCLR to the game at temperature 0.1), drawn from the decision function of ladder2_gate.py
(runs/simclr_T0.1*_s<seed>/readouts.json); no number is typed in.

    python make_ladder2_figure.py [--root DIR]     ->  ../report/figs_core/fig_ladder2.pdf (+ .png)

Factors: A weight sharing (S shared encoder, U separate encoders), B head (M MLP, L linear), C loss (Sym symmetric NT-Xent, One the game's one-sided loss).
(a) the eight cells (Sender linear probe, %), ordered by how many factors are switched from SimCLR to the game; dots = the three seeds, bars = means; S/M/Sym is SimCLR itself, U/L/One the game's continuous channel.
(b) the seven factorial effects (mean of the cells at +1 minus the mean at -1, points) per seed (dots) with the 95% t interval over the three seeds; effects of interactions are the contrasts of the sign products.
(c) the Shapley attribution of the total gap SimCLR minus game over the three factors (the average over the six orders of the marginal cost of switching each factor), with the 95% t interval over seeds.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ladder2_gate as G
import make_core_figures as M
from make_core_figures import BLUE, INK, MUTED, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
ORDER = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
EFFECT_LABEL = {"A": "A  unshared encoders", "B": "B  linear heads", "C": "C  one-sided loss", "AB": "A x B", "AC": "A x C", "BC": "B x C", "ABC": "A x B x C"}
SHAPLEY_LABEL = {"A": "A  weight sharing", "B": "B  head", "C": "C  loss"}


def build(root, name="fig_ladder2"):
    v = G.decide(root)
    if not PARTIAL and "effects" not in v:
        print("block L2: cells without all three seeds under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return v
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), gridspec_kw={"width_ratios": [1.5, 1.1, 0.8]})
    ax = axs[0]
    for i, key in enumerate(ORDER):
        vals = v["cells"].get(G.LABEL[key])
        if vals and all(x is not None for x in vals):
            ax.bar(i, np.mean(vals), width=0.62, color=BLUE, alpha=0.85 if key in ((0, 0, 0), (1, 1, 1)) else 0.55, zorder=2)
            ax.scatter([i] * len(vals), vals, s=9, color=INK, linewidths=0, zorder=3)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([G.LABEL[k].split(" (")[0].replace("/", "\n") for k in ORDER], fontsize=6.5, linespacing=1.0)
    ax.set_ylabel("Sender linear probe, CIFAR-10 (%)")
    allv = [x for vals in v["cells"].values() for x in vals if x is not None]
    if allv:
        ax.set_ylim(max(0, min(allv) - 8), max(allv) + 3)
    ax.grid(axis="x", visible=False)
    ax.set_title("(a) the eight cells", loc="left", fontsize=8)
    bx = axs[1]
    if "effects" in v:
        for k, n in enumerate(G.NAMES):
            e = v["effects"][n]
            bx.scatter(e["per_seed"], [k] * len(e["per_seed"]), s=14, color=BLUE, alpha=0.6, linewidths=0, zorder=3)
            bx.plot([e["lo"], e["hi"]], [k, k], color=INK, lw=1.2, zorder=2)
            bx.plot([e["mean"]], [k], marker="|", color=INK, ms=10, zorder=4)
        bx.axvline(0, color=MUTED, lw=0.9)
        bx.set_yticks(range(len(G.NAMES)))
        bx.set_yticklabels([EFFECT_LABEL[n] for n in G.NAMES], fontsize=7)
        bx.invert_yaxis()
    else:
        bx.text(0.5, 0.5, "cells incomplete", transform=bx.transAxes, ha="center", color=MUTED, fontsize=8)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("effect on the probe (points)", fontsize=7.5)
    bx.set_title("(b) factorial effects", loc="left", fontsize=8)
    cx = axs[2]
    if "shapley_points" in v:
        for k, f in enumerate("ABC"):
            m, lo, hi = v["shapley_points"][f]
            cx.barh(k, m, height=0.55, color=BLUE, alpha=0.75, zorder=2)
            cx.plot([lo, hi], [k, k], color=INK, lw=1.2, zorder=3)
        cx.set_yticks(range(3))
        cx.set_yticklabels([SHAPLEY_LABEL[f] for f in "ABC"], fontsize=7)
        cx.invert_yaxis()
        cx.set_title("(c) Shapley share of the gap (%.1f pts)" % v["total_gap"], loc="left", fontsize=8)
    else:
        cx.text(0.5, 0.5, "cells incomplete", transform=cx.transAxes, ha="center", color=MUTED, fontsize=8)
    cx.grid(axis="y", visible=False)
    cx.set_xlabel("points of the gap", fontsize=7.5)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    a = p.parse_args()
    build(a.root)


if __name__ == "__main__":
    main()
