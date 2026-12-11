"""Figure of block XT (cross-time play: does a later Receiver understand an earlier Sender of its own run? one word of V = 128 on CIFAR-10): drawn from runs_core/stability/xt_matrices.npz (xt_export.py matrices) and
runs_core/xt_verdict.json; no number is typed in.  Made after the XT gate had been read (descriptive).
    python make_xt_figure.py        ->  ../report/figs_core/fig_xt.pdf (+ .png)
Intelligibility kappa(a -> b) = (X(a -> b) - 1/128) / (W(b) - 1/128): the accuracy of the Sender at snapshot a with the Receiver at snapshot b, above chance, divided by what that Receiver reaches with its own
Sender (1: understood as well as its own Sender, 0: chance).  (a) and (b): kappa as spoken for every Sender snapshot (rows) and Receiver snapshot (columns), means over the five seeds of the restart curricula that keep their
augmentation (full, then full; crop, then crop); the snapshots are equally spaced on the axes (they are not equally spaced in epochs); the dotted lines mark epoch 50, where the learning rate restarts.  (c) The Receiver at the end listening to the Sender of epoch a: solid, as spoken; dashed, after each
symbol is replaced by the final symbol it most often shares images with; crosses, the same translation for the epoch-25 Sender of another seed (the strangers' floor of rule XT5).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
CHANCE = 1.0 / 128
ARMS = (("FFr", range(5, 10), BLUE, "full, then full"), ("CCr", range(5, 10), ORANGE, "crop, then crop"))


def kappa_matrices(z, arm, seeds):
    """mean over seeds of the literal and the translated intelligibility, (17, 17), rows = speaker, columns = listener"""
    lit, tr = [], []
    for s in seeds:
        run = "lg_V128_%s_s%d" % (arm, s)
        L, T = z[run + ":lit"], z[run + ":tr"]
        w = np.diag(L)
        lit.append((L - CHANCE) / (w[None, :] - CHANCE))
        tr.append((T - CHANCE) / (w[None, :] - CHANCE))
    return np.mean(lit, 0), np.mean(tr, 0)


def main():
    z = np.load(os.path.join(HERE, "runs_core", "stability", "xt_matrices.npz"), allow_pickle=False)
    v = json.load(open(os.path.join(HERE, "runs_core", "xt_verdict.json")))
    snaps = [str(s) for s in z["snapshots"]]
    epoch = [100 if s == "final" else int(s) for s in snaps]
    # the matrices must agree with the registered gate's numbers (two implementations: the compute machine's CPU export and the Mac's numpy)
    worst = 0.0
    for run, p in v["XT-D"]["runs"].items():
        L, T = z[run + ":lit"], z[run + ":tr"]
        w = np.diag(L)
        for (a, b), key, M in ((("25", "26"), "kappa_25-26", L), (("99", "final"), "kappa_99-final", L), (("25", "final"), "kappa_25-final", L), (("25", "final"), "kappa_T_25-final", T), (("50", "final"), "kappa_T_50-final", T)):
            i, j = snaps.index(a), snaps.index(b)
            worst = max(worst, abs((M[i, j] - CHANCE) / (w[j] - CHANCE) - p[key]))
    assert worst < 0.01, "the matrices and the gate disagree by %.4f" % worst
    fig = plt.figure(figsize=(7.6, 2.75))
    pos = {0: [0.075, 0.30, 0.20, 0.55], 1: [0.345, 0.30, 0.20, 0.55], "cb": [0.565, 0.30, 0.011, 0.55], "c": [0.69, 0.30, 0.295, 0.55]}
    ticks = [snaps.index(s) for s in ("4", "25", "50", "75", "final")]
    tick_labels = ["4", "25", "50", "75", "end"]
    for k, (arm, seeds, _, label) in enumerate(ARMS):
        ax = fig.add_axes(pos[k])
        lit, _tr = kappa_matrices(z, arm, seeds)
        im = ax.imshow(lit, vmin=0, vmax=1, cmap="Blues", origin="lower", interpolation="nearest")
        ax.axvline(snaps.index("50") - 0.5, color=INK, lw=0.7, ls=":")
        ax.axhline(snaps.index("50") - 0.5, color=INK, lw=0.7, ls=":")
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, fontsize=7.5)
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels, fontsize=7.5)
        ax.set_xlabel("Receiver at epoch", fontsize=8)
        ax.set_ylabel("Sender at epoch", fontsize=8)
        ax.set_title("(%s) %s" % ("ab"[k], label), fontsize=8.2, loc="left")
        if k == 1:
            cb = fig.colorbar(im, cax=fig.add_axes(pos["cb"]))
            cb.ax.tick_params(labelsize=7)
    ax = fig.add_axes(pos["c"])
    last = snaps.index("final")
    for arm, seeds, col, label in ARMS:
        lit, tr = kappa_matrices(z, arm, seeds)
        ax.plot(epoch[:-1], lit[:-1, last], color=col, lw=1.4, marker="o", ms=2.2, zorder=3)
        ax.plot(epoch[:-1], tr[:-1, last], color=col, lw=1.2, ls="--", marker="s", ms=2.0, zorder=3)
        ax.plot([25], [v["XT-D"]["arms"][arm]["floor_25-final"]], color=col, marker="x", ms=5, ls="none", zorder=4)
    ax.axvline(50, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.set_xlim(0, 103)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("epoch of the Sender", fontsize=8)
    ax.set_ylabel("understood by the final Receiver", fontsize=8)
    ax.set_title("(c) the final Receiver", fontsize=8.2, loc="left")
    ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], color=c, lw=1.4, label=lab) for _, _, c, lab in ARMS]
    handles += [Line2D([], [], color=INK, lw=1.4, label="as spoken"), Line2D([], [], color=INK, lw=1.2, ls="--", label="symbols renamed"),
                Line2D([], [], color=INK, marker="x", ls="none", ms=5, label="another seed, renamed")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.2, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.2)
    save(fig, "fig_xt")


if __name__ == "__main__":
    main()
