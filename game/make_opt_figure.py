"""Figure of block OPT (optimisation diagnostics and early/late retention: 200-epoch runs of the continuous channel and of one word V = 128, full and crop-only augmentation, seeds 0 and 1), drawn from the
decision function of opt_gate.py (runs/opt_*/readouts.json, runs/opt_*/gradlog.csv, runs_core/opt_*_e<epoch>/backbone_probes.json); no number is typed in.

    python make_opt_figure.py [--root DIR]     ->  ../report/figs_core/fig_opt.pdf (+ .png)

Colour follows the augmentation (blue = full, orange = crop and flip only), line style the channel (solid = one word V = 128, dashed with hollow markers = continuous); thin dots = the two seeds, lines = seed means.
(a) the interaction I = [p(V128, full) - p(V128, crop)] - [p(cont, full) - p(cont, crop)] (points of the Sender linear probe) at 100 epochs (existing runs) and at 200 epochs, per seed (rule OPT1).
(b) the frozen backbone's CLASS linear probe (%) at the checkpoints of epochs 20, 50, 100, 200.
(c) the frozen backbone's linear-probe bits about the six colour attributes (mean) at the same checkpoints (rule OPT3).
(d) the mean cosine between the Sender-backbone gradients of successive steps over epochs 181-200 (rule OPT2); one dot per seed.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_core_figures as M
import opt_gate as G
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
AUG_COLOUR = {"full": BLUE, "crop": ORANGE}
CH_STYLE = {"V128": dict(ls="-", mfc=None, label="V = 128"), "cont": dict(ls="--", mfc="white", label="continuous")}
EPOCHS = list(G.EPOCHS)


def traj_panel(ax, traj, key, ylabel, title):
    xs = np.arange(len(EPOCHS))
    for ch, st in CH_STYLE.items():
        for aug, col in AUG_COLOUR.items():
            per_seed = []
            for s in G.SEEDS:
                row = traj.get("%s %s s%d" % (ch, aug, s))
                ys = [None if row is None else row[str(e)][key] for e in EPOCHS]
                per_seed.append(ys)
                pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
                if pts:
                    ax.scatter(*zip(*pts), s=7, color=col, alpha=0.4, linewidths=0, zorder=3)
            mean = [np.mean([p[i] for p in per_seed if p[i] is not None]) if any(p[i] is not None for p in per_seed) else np.nan for i in range(len(EPOCHS))]
            ax.plot(xs, mean, color=col, ls=st["ls"], lw=1.2, marker="o", ms=4.5, mfc=st["mfc"] or col, mec=col, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(e) for e in EPOCHS], fontsize=7)
    ax.set_xlabel("epoch of the checkpoint", fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_title(title, loc="left", fontsize=8)


def build(root, name="fig_opt"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("OPT1", "OPT2", "OPT3")):
        print("block OPT: 200-epoch runs, gradient logs or checkpoint probes missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return v
    fig, axs = plt.subplots(2, 2, figsize=(7.8, 5.4))
    # (a) the interaction at 100 and 200 epochs
    ax = axs[0, 0]
    o1 = v["OPT1"]
    if o1["status"] != "INCOMPLETE":
        i200, i100 = o1["I200"], o1.get("I100_same_seeds")
        for k, s in enumerate(G.SEEDS):
            ys = [i100[k] if i100 else np.nan, i200[k]]
            ax.plot([0, 1], ys, color=INK, lw=0.9, marker="o", ms=5, zorder=3)
            ax.annotate("seed %d" % s, (1, i200[k]), xytext=(6, 0), textcoords="offset points", fontsize=6.5, color=MUTED, va="center")
        if i100:
            ax.plot([0, 1], [np.mean(i100), np.mean(i200)], color=MUTED, lw=2.0, alpha=0.5, zorder=2)
        ax.axhline(0, color=MUTED, lw=0.8)
    else:
        ax.text(0.5, 0.5, "200-epoch runs missing", transform=ax.transAxes, ha="center", color=MUTED, fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["100 epochs", "200 epochs"], fontsize=7.5)
    ax.set_xlim(-0.3, 1.5)
    ax.set_ylabel("interaction I (points)", fontsize=7.5)
    ax.set_title("(a) does doubling the training remove the interaction?", loc="left", fontsize=8)
    # (b), (c) trajectories
    tr = v["OPT4"]["trajectories"]
    traj_panel(axs[0, 1], tr, "class_probe", "class probe of the backbone (%)", "(b) class information over training")
    traj_panel(axs[1, 0], tr, "colour_group_bits", "colour-group probe bits", "(c) colour information over training")
    # (d) late gradient cosine
    ax = axs[1, 1]
    cos = v["OPT2"].get("late_cosine")
    cats = [("cont", "full"), ("V128", "full"), ("cont", "crop"), ("V128", "crop")]
    if cos:
        for i, (ch, aug) in enumerate(cats):
            vals = [cos["%s %s s%d" % (ch, aug, s)] for s in G.SEEDS]
            ax.scatter([i] * len(vals), vals, s=18, facecolors="white" if ch == "cont" else AUG_COLOUR[aug], edgecolors=AUG_COLOUR[aug], linewidths=1.0, zorder=3)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(["%s\n%s" % ("continuous" if ch == "cont" else "V = 128", "full" if aug == "full" else "crop-only") for ch, aug in cats], fontsize=7)
    else:
        ax.text(0.5, 0.5, "gradient logs missing", transform=ax.transAxes, ha="center", color=MUTED, fontsize=8)
    ax.set_ylabel("cosine of successive gradients", fontsize=7.5)
    ax.set_title("(d) late gradient agreement (epochs 181-200)", loc="left", fontsize=8)
    handles = [plt.Line2D([], [], color=BLUE, lw=2, label="full augmentation"), plt.Line2D([], [], color=ORANGE, lw=2, label="crop and flip only"),
               plt.Line2D([], [], color=MUTED, ls="-", marker="o", ms=4, label="one word, V = 128"), plt.Line2D([], [], color=MUTED, ls="--", marker="o", mfc="white", ms=4, label="continuous")]
    axs[0, 1].legend(handles=handles, loc="lower right", fontsize=6.3)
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
