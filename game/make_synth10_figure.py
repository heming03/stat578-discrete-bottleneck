"""Figure of block E10 (does the number of symbols that a word uses decide when the class enters?), drawn from runs_synth/syn10_*/ through the loaders of synth10_gate.py; no number is typed in.

    python make_synth10_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_revival.pdf (+ .png)

Six cells (the worlds d0 and d4 at three vocabulary sizes; the negative controls are marked) and three panels: (a) the share of the vocabulary that the final word uses on the 5,184 clean states; (b) the Sender
backbone's class bits (dotted: the level of block E7, 1.29 bit); (c) rho_obj, the information of the learned code as a share of the best code of the same size.  Arm B (the recipe of E7, hollow), R (plus the revival of
unused symbols, filled), P (balance weight 0.1, two cells, filled orange); dots = seeds, diamonds = means.  Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth10_gate as G
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
RULES = ("E10-0", "E10-1", "E10-2", "E10-3", "E10-4", "E10-5", "E10-6", "E10-7a", "E10-7b")
ARM_STYLE = {"B": (INK, False, -0.22, "B: the recipe of E7"), "R": (BLUE, True, 0.02, "R: + revival of unused symbols"), "P": (ORANGE, True, 0.26, "P: balance weight 0.1")}
PANELS = (("kV", "share of the vocabulary in use", "(a) symbols in use / V"), ("B", "class bits in the Sender backbone", "(b) the class in the backbone"),
          ("rho", "I(M; b) / best code of size V", "(c) information of the word"))


def build(root, name="fig_synth_revival"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in RULES):
        print("block E10: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    th = G.theory(root)
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    controls = set(G.CONTROLS)
    for ax, (key, ylab, title) in zip(axs, PANELS):
        seen = set()
        for i, (w, V) in enumerate(G.CELLS):
            for arm in ("B", "R", "P"):
                if arm == "P" and (w, V) not in G.P_CELLS:
                    continue
                c = G.cell(root, th, w, V, arm)
                if c is None:
                    continue
                col, filled, off, lab = ARM_STYLE[arm]
                vals = [x[key] for x in c]
                ax.scatter([i + off] * len(vals), vals, s=9, color=col, alpha=0.45, linewidths=0, zorder=3)
                ax.scatter([i + off], [np.mean(vals)], s=30, marker="D", color=col if filled else "white", edgecolors=col, linewidths=1.1, zorder=4, label=None if arm in seen else lab)
                seen.add(arm)
        ax.set_xticks(range(len(G.CELLS)))
        ax.set_xticklabels(["%s\nV=%d%s" % (w, V, "\n(control)" if (w, V) in controls else "") for w, V in G.CELLS], fontsize=6.5)
        ax.axvline(2.5, color=MUTED, lw=0.6, ls="-", alpha=0.5)
        if key == "B":
            ax.axhline(G.LEVEL, color=MUTED, lw=0.9, ls=":")
            ax.set_ylim(-0.05, 2.65)
        else:
            ax.set_ylim(-0.03, 1.08)
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=8)
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
