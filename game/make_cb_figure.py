"""Figure of block CB (is the CIFAR-10 interaction of the one-word channel a matter of how many of its symbols the word uses?), drawn from runs/*/readouts.json and metrics.csv through the loaders of
cb_gate.py; no number is typed in.  Written 2026-11-27 before the first run of block CB.

    python make_cb_figure.py [--root DIR]     ->  ../report/figs_core/fig_codebook_cifar.pdf (+ .png)

(a) the Sender's linear probe (%) of the one word of V = 128 against the number of distinct symbols it uses on the test set, for the usage-balance weights 0.01 (references), 0.1 and 0.3 (labels), under the full
augmentation and crop-and-flip; dots = seeds 0-4, diamonds = means; the dotted lines are the means of the continuous message under the two policies; the dashed vertical line is the 96 symbols of the
manipulation check CB0a.  (b) the interaction I(w) = (full_w - crop_w) - (continuous full - continuous crop) per seed and its mean with a 95% t interval at the three weights; the dashed line is the 5-point
threshold of CB1 and CB4.  Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
Added 2026-11-28, after the CB gate had been read: the grey dash-dotted line in (a), the mean Sender probe of the untrained backbones (runs/floor_s0-4), drawn when all five read-outs exist.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cb_gate as G
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
WEIGHTS = ("0.01", "0.1", "0.3")
COL = {"full": BLUE, "crop": ORANGE}
LAB = {"full": "full augmentation", "crop": "crop and flip"}


def build(root, name="fig_codebook_cifar"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in G.RULES):
        print("block CB: runs missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    cells = {(pol, w): G.cell(root, pol, w) for pol in G.POLICIES for w in WEIGHTS + ("cont",)}
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": (1.35, 1.0)})
    ax = axs[0]
    for pol in G.POLICIES:
        xm, ym = [], []
        for w in WEIGHTS:
            c = cells[(pol, w)]
            pairs = [(u, p) for u, p in zip(c["used"], c["probe"]) if u is not None and p is not None]
            if not pairs:
                continue
            u, p = np.array(pairs).T
            ax.scatter(u, p, s=10, color=COL[pol], alpha=0.5, linewidths=0, zorder=3)
            xm.append(u.mean())
            ym.append(p.mean())
            ax.annotate(w, (u.mean(), p.mean()), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.5, color=INK)
        if xm:
            ax.plot(xm, ym, "-D", color=COL[pol], ms=5, lw=1.0, label=LAB[pol], zorder=4)
        cont = [x for x in cells[(pol, "cont")]["probe"] if x is not None]
        if cont:
            ax.axhline(np.mean(cont), color=COL[pol], ls=":", lw=1.0)
    floor = [G.probe(root, "floor_s%d" % s) for s in G.SEEDS]
    if all(x is not None for x in floor):
        ax.axhline(np.mean(floor), color=MUTED, ls="-.", lw=1.0, label="untrained backbone")
    ax.axvline(G.MIN_FILL, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(0, G.FIXED["vocab"] + 4)
    ax.set_xlabel("distinct symbols used on the test set (of 128)", fontsize=7.5)
    ax.set_ylabel("Sender linear probe (%)", fontsize=7.5)
    ax.set_title("(a) one word of V = 128 (dotted: continuous message)", loc="left", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.38))
    ax = axs[1]
    for i, w in enumerate(WEIGHTS):
        d = v["CB5"]["interaction"].get(w)
        if d is None:
            continue
        ax.scatter([i] * len(d["per_seed"]), d["per_seed"], s=10, color=MUTED, alpha=0.7, linewidths=0, zorder=3)
        m, (lo, hi) = d["mean"], d["ci95"]
        ax.errorbar([i + 0.12], [m], yerr=[[m - lo], [hi - m]], fmt="D", ms=5, color=INK, elinewidth=1.0, capsize=2, zorder=4)
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.axhline(G.THR, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(WEIGHTS)))
    ax.set_xticklabels(["w = %s" % w for w in WEIGHTS], fontsize=7.5)
    ax.set_xlim(-0.5, len(WEIGHTS) - 0.5)
    ax.set_ylabel("interaction (points)", fontsize=7.5)
    ax.set_title("(b) interaction against the continuous message", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
