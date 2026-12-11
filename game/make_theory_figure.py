"""Theory figure (THEORY_DERIVATIONS.md, THEORY_NOTES.md): rate allocation of the optimal finite-alphabet code, drawn from runs_core/synth_theory_predictions.json (synth_theory.py) and the
closed form of Proposition 3; no number is typed in.

    python make_theory_figure.py        ->  ../report/figs_core/fig_theory_alloc.pdf (+ .png)

(a) One factor under resample noise: the information added by the b-th bit of the best V-block quantiser, C_{2^b}(e) - C_{2^(b-1)}(e) with C_V(e) = log2 V - H_V(e), for several effective noise levels e
    (dotted: the limit 1 - e).  The marginal value of a bit rises with the resolution (the curve C_V is convex in log2 V; exactly 1 per bit only for e = 0), so bits are best spent on one factor at a time.
(b, c) The best known code on the synthetic world (v2 search): the share phi_j = I(g(f); f_j) / log2 K_j of each factor that the V-symbol code identifies, when the colour is copied into both views (b) and when
    each view draws its own colour (c).  Darker = larger share.  The class factor is `shape`.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from make_core_figures import BLUE, INK, MUTED, ORANGE, save          # importing sets the shared style
from synth_theory import closed_form

HERE = os.path.dirname(os.path.abspath(__file__))
FACTOR_LABEL = {"shape": "shape (class)", "colour": "colour", "pos": "position", "scale": "size", "bg": "background"}


def main():
    path = os.path.join(HERE, "runs_core", "synth_theory_predictions_v2.json")          # the corrected search (v2); v1 is the registered, superseded file
    if not os.path.exists(path):
        path = os.path.join(HERE, "runs_core", "synth_theory_predictions.json")
    if not os.path.exists(path):
        print("runs_core/synth_theory_predictions.json missing")
        return
    d = json.load(open(path))
    vs = d["vs"]
    fig = plt.figure(figsize=(9.2, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.55)

    ax = fig.add_subplot(gs[0])
    bits = np.arange(1, 9)
    for e, col in ((0.0, INK), (0.3, BLUE), (0.5, ORANGE), (0.8, MUTED)):
        inc = [closed_form(2 ** int(x), e) - closed_form(2 ** int(x - 1), e) for x in bits]
        ax.plot(bits, inc, marker="o", ms=3.5, lw=1.2, color=col, label="e = %.1f" % e)
        ax.axhline(1 - e, color=col, lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("the b-th bit spent on the factor")
    ax.set_ylabel("information it adds, bits")
    ax.set_title("(a) one factor: later bits are worth more", loc="left", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.93), ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax.set_xlim(0.7, 8.3)
    ax.set_ylim(0, 1.05)

    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", BLUE, "#0f2f5c"])
    for k, (cond, title) in enumerate((("colour_shared", "(b) colour copied into both views"), ("colour_unshared", "(c) colour drawn separately by each view"))):
        ax = fig.add_subplot(gs[1 + k])
        mat = np.array([[d["conditions"][cond]["per_V"][str(v)]["phi"][f] for v in vs] for f in d["factors"]])
        mat = np.clip(mat, 0, 1)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if mat[i, j] >= 0.05:
                    ax.text(j, i, "%.2f" % mat[i, j], ha="center", va="center", fontsize=6, color="white" if mat[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels([str(v) for v in vs], fontsize=7)
        ax.set_yticks(range(len(d["factors"])))
        ax.set_yticklabels([FACTOR_LABEL[f] for f in d["factors"]] if k == 0 else [], fontsize=7)
        ax.set_xlabel("vocabulary size V")
        ax.set_title(title, loc="left", fontsize=8.5)
    save(fig, "fig_theory_alloc")


if __name__ == "__main__":
    main()
