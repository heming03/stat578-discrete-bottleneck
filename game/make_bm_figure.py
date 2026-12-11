"""Figure of block BM (the probability that the Sender gives to the symbols it does not send, at the epoch of a push of the usage-balance weight; blocks BT and BW): drawn from runs_core/stability/bm_stats.npz, the
stored symbols (bt_codes.npz, bw_codes.npz) and runs_core/bm_verdict.json; no number is typed in.  Made after the BM gate had been read (descriptive).
    python make_bm_figure.py [--root DIR] [--out DIR]        ->  ../report/figs_core/fig_bm.pdf (+ .png)
(a) The symbols that a push of the weight to 0.3 brings into use against the epoch of the push (dots: runs; lines: means of the full-augmentation runs); (b) m, the median over the symbols that no image gets at that
epoch of log10 of their mean probability, the same runs; (c) one run of each push (seed 0): log10 of the mean probability of every unused symbol, filled when the symbol was brought into use by the push, hollow when
it stayed unused; the dashed line is the threshold c* fitted to the full runs with the push at epoch 10 (rule BM5).  Blue: full augmentation, orange: crop-and-flip.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import bm_gate as G
import make_core_figures as M
from make_core_figures import BLUE, INK, MUTED, ORANGE         # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"full": BLUE, "crop": ORANGE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        M.OUT = args.out
    runs = G.load(args.root)
    assert all(r["ok"] for r in runs), "the export is incomplete"
    v = json.load(open(os.path.join(args.root, "runs_core", "bm_verdict.json")))
    c_star = v["BM-D"]["c_star"]
    rng = np.random.default_rng(0)
    epochs = [5, 10, 25, 50]
    pos = {p: i for i, p in enumerate(epochs)}
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), gridspec_kw={"width_ratios": [1, 1, 1.35], "wspace": 0.42})
    for k, (key, ylab) in enumerate((("births", "symbols brought into use"), ("m", r"median $\log_{10}$ probability, unused")), start=0):
        ax = axes[k]
        for pol in ("full", "crop"):
            rs = [r for r in runs if r["pol"] == pol]
            x = np.array([pos[r["P"]] for r in rs], float) + rng.uniform(-0.12, 0.12, len(rs)) + (0.0 if pol == "full" else 0.0)
            y = np.array([r[key] for r in rs], float)
            ax.plot(x, y, "o", color=COL[pol], ms=3.2, alpha=0.8, zorder=3, mec="white", mew=0.4)
            cells = sorted({r["P"] for r in rs})
            ax.plot([pos[p] for p in cells], [np.mean([r[key] for r in rs if r["P"] == p]) for p in cells], color=COL[pol], lw=1.2, zorder=2, ls="-" if pol == "full" else "--")
        ax.set_xticks(range(len(epochs)))
        ax.set_xticklabels([str(p) for p in epochs], fontsize=8)
        ax.set_xlabel("epoch of the push", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title("(%s)" % "ab"[k], fontsize=8.5, loc="left")
        ax.tick_params(labelsize=7.5)
    ax = axes[2]
    cells = [("full", 5), ("full", 10), ("full", 25), ("crop", 25), ("full", 50)]
    for i, (pol, p) in enumerate(cells):
        r = [r for r in runs if r["pol"] == pol and r["P"] == p and r["run"].endswith("_s0")][0]
        x = i + rng.uniform(-0.28, 0.28, len(r["s"]))
        born = r["born"]
        ax.plot(x[~born], r["s"][~born], "o", mfc="none", mec=MUTED, ms=2.6, mew=0.5, zorder=2)
        ax.plot(x[born], r["s"][born], "o", color=COL[pol], ms=2.8, mec="none", zorder=3)
    ax.axhline(c_star, color=INK, lw=0.9, ls=":", zorder=1)
    ax.text(len(cells) - 0.55, c_star, r" $c^*$", fontsize=8, va="bottom", ha="right")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(["%s\n%d" % ("full" if pol == "full" else "crop", p) for pol, p in cells], fontsize=7.5)
    ax.set_xlabel("policy, epoch of the push (seed 0)", fontsize=8)
    ax.set_ylabel(r"$\log_{10}$ mean probability of a symbol", fontsize=8)
    ax.set_title("(c)", fontsize=8.5, loc="left")
    ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], marker="o", color=BLUE, ls="-", ms=4, label="full"), Line2D([], [], marker="o", color=ORANGE, ls="--", ms=4, label="crop-and-flip"),
               Line2D([], [], marker="o", color=INK, ls="none", ms=3.5, label="brought into use"), Line2D([], [], marker="o", mfc="none", mec=MUTED, ls="none", ms=3.5, label="stayed unused")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.24), columnspacing=1.6)
    M.save(fig, "fig_bm")


if __name__ == "__main__":
    main()
