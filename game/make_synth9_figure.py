"""Figure of block E9 (is the early commitment reversible?), drawn from runs_synth/syn9_*/eval.json through the loaders of synth9_gate.py; no number is typed in.

    python make_synth9_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_curriculum.pdf (+ .png)

Schedules of two phases of 3,000 steps (the letters name the world of the first and of the second phase: U = colour redrawn in each view, S = colour copied; the final phase is the same in SS/US and in UU/SU).
(a) the class factor's share of the word at the end, V = 16; dots = seeds, diamonds = means;
(b) the trajectory of that share (mean over seeds; the dashed line is the switch at step 3000), V = 16;
(c) US with one component re-initialised at the switch (rsend: the Sender's backbone and head; rheads: the three heads; rrecv: the Receiver; rhead: the Sender's head only), final share, V = 16.
Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth9_gate as G
import synthx_lib as L
from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
COL = {"SS": ORANGE, "US": BLUE, "UU": AQUA, "SU": INK}


def build(root, name="fig_synth_curriculum"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("EC0", "EC1", "EC2", "EC4a", "EC4b", "EC4c")):
        print("block E9: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    ax = axs[0]
    for i, sched in enumerate(("SS", "US", "UU", "SU")):
        rs = G.cell(root, 16, sched)
        if rs:
            vals = [G.pc(r) for r in rs]
            ax.scatter([i] * len(vals), vals, s=10, color=COL[sched], alpha=0.55, linewidths=0, zorder=3)
            ax.scatter([i], [np.mean(vals)], s=34, marker="D", color=COL[sched], zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["SS", "US", "UU", "SU"], fontsize=7.5)
    ax.set_ylabel("share of the class factor in the word", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("(a) final share, V = 16", loc="left", fontsize=8)
    ax = axs[1]
    for sched in ("SS", "US", "UU", "SU"):
        rs = G.cell(root, 16, sched)
        if not rs:
            continue
        steps = sorted({d["step"] for r in rs for d in r["dynamics"] if "word" in d and not d.get("after_reset")})
        xs, ys = [], []
        for st in steps:
            vals = [G.phi_at(r, st) for r in rs]
            if all(x is not None for x in vals):
                xs.append(st)
                ys.append(np.mean(vals))
        ax.plot(xs, ys, color=COL[sched], lw=1.3, marker="o", ms=3, label=sched)
    ax.axvline(G.SWITCH, color=MUTED, lw=0.9, ls="--")
    ax.set_xlabel("training step", fontsize=7.5)
    ax.set_ylabel("share of the class factor in the word", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6.8, frameon=False, loc="center left")
    ax.set_title("(b) trajectories, V = 16", loc="left", fontsize=8)
    ax = axs[2]
    cells = [("US", None, "none"), ("US", "rsend", "Sender"), ("US", "rheads", "heads"), ("US", "rrecv", "Receiver"), ("US", "rhead", "send\nhead")]
    for i, (sched, rs_, lab) in enumerate(cells):
        rs = G.cell(root, 16, sched, rs_)
        if rs:
            vals = [G.pc(r) for r in rs]
            ax.scatter([i] * len(vals), vals, s=10, color=BLUE if rs_ is None else ORANGE, alpha=0.55, linewidths=0, zorder=3)
            ax.scatter([i], [np.mean(vals)], s=34, marker="D", color=BLUE if rs_ is None else ORANGE, zorder=4)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c[2] for c in cells], fontsize=7)
    ax.set_xlabel("component re-initialised at the switch (US)", fontsize=7.5)
    ax.set_ylabel("final share of the class factor", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("(c) where the commitment lives", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
