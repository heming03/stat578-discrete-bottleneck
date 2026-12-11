"""Figure of block E8 (is accessibility a cause of what the word takes?), drawn from runs_synth/syn8_*/{eval.json, codes.npy} through the loaders of synth8_gate.py; no number is typed in.

    python make_synth8_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_init.pdf (+ .png)

Initialisations of the backbones before the game: none (random), cs / cr = the class factor readable to the Sender only / the Receiver only, cb = to both, kb = the colour readable to both (the control for any pretraining),
ckb = class and colour readable to both.  Dots = seeds, diamonds = seed means.
(a) the class factor's share of the word (phi_c) at V = 8 in the colour-shared world s6, where the objective is tied between codes with and without the class;
(b) the share of the information-optimal objective that the learned code reaches (rho_obj = I(M; b) of the learned code / I_opt) at V = 16 in s6, where the objective needs the class;
(c) the strict world st (the class is strictly the better factor), V = 6: rho_obj (filled) and phi_c (hollow) for none, cb, kb.
Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth8_gate as G
import synthx_lib as L
from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
COL = {"none": MUTED, "cs": BLUE, "cr": BLUE, "cb": BLUE, "kb": ORANGE, "ckb": AQUA}
LAB = {"none": "random", "cs": "class\nSender", "cr": "class\nReceiver", "cb": "class\nboth", "kb": "colour\nboth", "ckb": "class+\ncolour"}
INITS = ("none", "cs", "cr", "cb", "kb", "ckb")


def dots(ax, x, vals, col, hollow=False):
    ax.scatter([x] * len(vals), vals, s=10, color=col, alpha=0.55, linewidths=0, zorder=3)
    ax.scatter([x], [np.mean(vals)], s=34, marker="D", facecolors="white" if hollow else col, edgecolors=col, linewidths=1.2, zorder=4)


def build(root, name="fig_synth_init"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("EA1", "EA2", "EA4", "EA5a", "EA5b")):
        print("block E8: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    th = G.theory(root)
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    ax = axs[0]
    for i, init in enumerate(INITS):
        rs = G.cell(root, "s6", 8, init)
        if rs:
            dots(ax, i, [L.phi(r, "shape") for r in rs], COL[init])
    ax.set_xticks(range(len(INITS)))
    ax.set_xticklabels([LAB[i] for i in INITS], fontsize=6.5)
    ax.set_ylabel("share of the class factor in the word", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("(a) V = 8: the objective is tied", loc="left", fontsize=8)
    ax = axs[1]
    for i, init in enumerate(INITS):
        r = G.rho_obj_cell(root, th, "s6", 16, init)
        if r:
            dots(ax, i, r, COL[init])
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.set_xticks(range(len(INITS)))
    ax.set_xticklabels([LAB[i] for i in INITS], fontsize=6.5)
    ax.set_ylabel("learned I(M; b) / best code's", fontsize=7.5)
    ax.set_title("(b) V = 16: the objective needs the class", loc="left", fontsize=8)
    ax = axs[2]
    for i, init in enumerate(("none", "cb", "kb")):
        r = G.rho_obj_cell(root, th, "st", 6, init)
        if r:
            dots(ax, i - 0.12, r, COL[init])
        rs = G.cell(root, "st", 6, init)
        if rs:
            dots(ax, i + 0.12, [L.phi(x, "shape") for x in rs], COL[init], hollow=True)
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels([LAB[i] for i in ("none", "cb", "kb")], fontsize=6.5)
    ax.set_ylabel("filled: I(M; b) ratio; hollow: class share", fontsize=7.5)
    ax.set_title("(c) strict world, V = 6", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
