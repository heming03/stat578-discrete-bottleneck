"""Figure of block E9b (is the early commitment still there when the learning rate is restarted at the switch?), drawn from runs_synth/syn9b_*/ and runs_synth/syn9_*/ through the loaders of synth9b_gate.py and
synth9_gate.py; no number is typed in.

    python make_synth9b_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_restart.pdf (+ .png)

(a) the class factor's share of the word at the end, V = 16, for the four schedules (the letters name the world of the first and of the second phase of 3,000 steps; U = colour redrawn in each view, S = colour copied):
    block E9 (one cosine schedule over the 6,000 steps, hollow, seeds 50-54) beside block E9b (the schedule restarted at the switch, filled, seeds 70-74); dots = seeds, diamonds = means;
(b) the trajectory of that share after the switch for US and SU in the two blocks (means over seeds; the dashed line is the switch);
(c) the learning rate of the two schedules, as logged in metrics.csv of one run of each block, as a fraction of its peak.
Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth9_gate as G9
import synth9b_gate as G
from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
COL = {"SS": ORANGE, "US": BLUE, "UU": AQUA, "SU": INK}


def lr_curve(path):
    try:
        rows = list(csv.reader(open(path)))[1:]
    except OSError:
        return None
    return [int(r[0]) for r in rows], [float(r[3]) for r in rows]


def traj(rs, steps_from=3000):
    steps = sorted({d["step"] for r in rs for d in r["dynamics"] if "word" in d and not d.get("after_reset") and d["step"] >= steps_from})
    xs, ys = [], []
    for st in steps:
        vals = [G9.phi_at(r, st) for r in rs]
        if all(x is not None for x in vals):
            xs.append(st)
            ys.append(np.mean(vals))
    return xs, ys


def build(root, name="fig_synth_restart"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("ED0", "ED1", "ED2", "ED3", "ED4", "ED5a", "ED5b")):
        print("block E9b: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    ax = axs[0]
    for i, sched in enumerate(G.SCHEDS):
        for off, (rs, filled) in zip((-0.17, 0.17), ((G9.cell(root, 16, sched, None), False), (G.cell(root, 16, sched), True))):
            if rs:
                vals = [G.pc(r) for r in rs]
                ax.scatter([i + off] * len(vals), vals, s=10, color=COL[sched], alpha=0.5, linewidths=0, zorder=3)
                ax.scatter([i + off], [np.mean(vals)], s=34, marker="D", color=COL[sched] if filled else "white", edgecolors=COL[sched], linewidths=1.1, zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(G.SCHEDS, fontsize=7.5)
    ax.set_ylabel("share of the class factor in the word", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("(a) final share, V = 16: E9 (hollow) and E9b (filled)", loc="left", fontsize=7.5)
    ax = axs[1]
    for sched in ("US", "SU"):
        for rs, ls, lab in ((G9.cell(root, 16, sched, None), "--", "E9"), (G.cell(root, 16, sched), "-", "E9b")):
            if rs:
                xs, ys = traj(rs)
                ax.plot(xs, ys, color=COL[sched], lw=1.3, ls=ls, marker="o", ms=2.8, label="%s %s" % (sched, lab))
    ax.axvline(G.SWITCH, color=MUTED, lw=0.9, ls=":")
    ax.set_xlabel("training step", fontsize=7.5)
    ax.set_ylabel("share of the class factor in the word", fontsize=7.5)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6.5, frameon=False, loc="center left")
    ax.set_title("(b) trajectories after the switch, V = 16", loc="left", fontsize=8)
    ax = axs[2]
    for lab, path, ls in (("E9: one cosine over 6,000 steps", os.path.join(root, "runs_synth", G9.name(16, "SU", None, 50), "metrics.csv"), "--"), ("E9b: restarted at the switch", os.path.join(root, "runs_synth", G.name(16, "SU", 70), "metrics.csv"), "-")):
        c = lr_curve(path)
        if c:
            ax.plot(c[0], [x / max(c[1]) for x in c[1]], color=INK, lw=1.3, ls=ls, label=lab)
    ax.axvline(G.SWITCH, color=MUTED, lw=0.9, ls=":")
    ax.set_xlabel("training step", fontsize=7.5)
    ax.set_ylabel("learning rate / its peak", fontsize=7.5)
    ax.set_title("(c) the two schedules (dashed: E9; solid: E9b)", loc="left", fontsize=8)      # no legend box: it overlapped the curves (final manuscript review, 2026-12-06); the caption names the two schedules
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
