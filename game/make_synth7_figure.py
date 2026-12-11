"""Figure of block E7 (what sets the capacity edge of the narrow-word suppression?), drawn from runs_synth/syn7_*/eval.json through the loaders of synth7_gate.py; no number is typed in.

    python make_synth7_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_edge.pdf (+ .png)

(a) the Sender backbone's class bits against the size of the word V (log scale) in the six S-type worlds: d0 ... d4 = the position shared with an increasing probability (information in the position 0, 0.008, 0.25, 1.31, 3.17 bit;
darker = more), inv = size and background copied without noise (2.83 bit of extra information in factors the untrained backbone barely reads); lines = seed means; the dashed line is the level 1.29 bit that defines the edge.
(b) the edge of each world (mean over seeds of log2 V at the level, 95% t interval) against the total cross-view information (the literal H7: the edge tracks it with slope one on the log2 scale up to a constant);
(c) the same against the information in the factors that the untrained backbone reads (colour and position).  Filled markers = the three calibration worlds, hollow = the three held-out worlds.
Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth7_gate as G
import synthx_lib as L
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
SHADE = {"d0": "#c9dcf5", "d1": "#9bbfee", "d2": "#6aa1e4", "d3": "#2a78d6", "d4": "#164a8c", "inv": ORANGE}
NAMES = {"d0": "d0 (0 bit)", "d1": "d1 (0.008)", "d2": "d2 (0.25)", "d3": "d3 (1.31)", "d4": "d4 (3.17)", "inv": "inv (size, bg)"}


def build(root, name="fig_synth_edge"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("ER0", "ER1", "ER2a", "ER2b", "ER3", "ER4")):
        print("block E7: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    th = G.theory(root)
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.2))
    ax = axs[0]
    for w in G.GRIDS:
        c = G.curve(root, w)
        if not c:
            continue
        vs = sorted(c)
        ax.plot(vs, [np.mean([L.bits(r) for r in c[V]]) for V in vs], color=SHADE[w], lw=1.4, marker="o", ms=3.5, label=NAMES[w])
    ax.axhline(G.LEVEL, color=MUTED, lw=0.9, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("word size V", fontsize=7.5)
    ax.set_ylabel("Sender probe bits about the class factor", fontsize=7.5)
    ax.legend(fontsize=6, frameon=False, loc="upper left", ncol=1)
    ax.set_title("(a) class bits against V", loc="left", fontsize=8)
    for k, (key, lab) in enumerate((("x_info", "total cross-view information (bit)"), ("x_acc", "information in factors the untrained backbone reads (bit)"))):
        ax = axs[1 + k]
        if th is None:
            continue
        for w in G.GRIDS:
            e = G.edges(root, w)
            if e is None:
                continue
            m, lo, hi = L.ci(e[0])
            filled = w in G.CALIB
            ax.errorbar([th["worlds"][w][key]], [m], yerr=[[m - lo], [hi - m]], fmt="o", ms=5, color=SHADE[w] if w != "d0" else INK, mfc=(SHADE[w] if w != "d0" else INK) if filled else "white", capsize=2.5, lw=1.1, zorder=3)
            ax.annotate(w, (th["worlds"][w][key], m), textcoords="offset points", xytext=(5, -9), fontsize=6.5, color=MUTED)
        ax.set_xlabel(lab, fontsize=7.5)
        ax.set_ylabel("edge: log2 V at 1.29 bit", fontsize=7.5)
        ax.set_title("(%s) edge against %s" % ("bc"[k], "total information" if key == "x_info" else "readable information"), loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
