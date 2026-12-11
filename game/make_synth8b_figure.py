"""Figure of block E8b (the readability dose-response), drawn from runs_synth/syn8_*/ and runs_synth/syn8b_*/eval.json through the loaders of synth8b_gate.py; no number is typed in.

    python make_synth8b_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_readability.pdf (+ .png)

One point per run of world s6 (class and colour copied into both views): x = R, the Sender backbone's class bits minus colour bits at the start of the game (what the pretraining made readable); y = the class's share of the word.
Cells: none (random backbones), kb (colour pretrained), ckb (class and colour), pb, sb, psb (position, size, both: the class partly readable, the colour largely erased), cb (class pretrained, colour erased).
(a) V = 8, where the objective is tied between codes with and without the class; (b) V = 16, where the objective needs the class.  Diamonds = cell means.  Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth8b_gate as G
import synthx_lib as L
from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
COL = {"none": MUTED, "kb": ORANGE, "ckb": AQUA, "pb": "#9bbfee", "sb": "#6aa1e4", "psb": "#2a78d6", "cb": "#164a8c"}
LAB = {"none": "random", "kb": "colour", "ckb": "class+colour", "pb": "position", "sb": "size", "psb": "pos.+size", "cb": "class"}


def build(root, name="fig_synth_readability"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("EB0", "EB1", "EB2", "EB3")):
        print("block E8b: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3))
    for ax, V, ttl in zip(axs, (8, 16), ("(a) V = 8: the objective is tied", "(b) V = 16: the objective needs the class")):
        xs, ys = [], []
        for i in G.E8_INITS + G.E8B_INITS:
            rs = G.cell(root, V, i)
            if rs is None:
                continue
            x = [G.readability(r) for r in rs]
            y = [L.phi(r, "shape") for r in rs]
            ax.scatter(x, y, s=11, color=COL[i], alpha=0.5, linewidths=0, zorder=3)
            ax.scatter([np.mean(x)], [np.mean(y)], s=40, marker="D", color=COL[i], edgecolors="white", linewidths=0.6, zorder=4, label=LAB[i])
            xs += x
            ys += y
        ax.axvline(0, color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.set_xlabel("class bits minus colour bits in the Sender at the start (R)", fontsize=7.5)
        ax.set_ylabel("share of the class factor in the word", fontsize=7.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(ttl, loc="left", fontsize=8)
    axs[0].legend(fontsize=6.3, frameon=False, loc="upper left", ncol=1)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
