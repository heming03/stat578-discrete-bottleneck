"""Figure of the exchange rate (block E), drawn only from runs_core/exchange_verdict.json (exchange_analysis.py); no number is typed in.

    python make_exchange_figure.py        ->  ../report/figs_core/fig_exchange.pdf (+ .png)

One point per cell (seed means).  Colour follows the augmentation (blue = full, orange = crop and flip only, aqua = colour only, no crop; the validated slots of
make_core_figures.py), marker shape follows the channel (circle = one word of V symbols, square = a k-bit code).
  (a) class information of the word, I(W; class), against its entropy H(W): the slope through the origin is eta = I / H, the fraction of the word's entropy that the
      class explains; the grey rays are the pre-registered band 0.14-0.23 of HC1.
  (b) Sender linear probe against H(W);   (c) the same probe against I(W; class).  The rank correlations are those of the pre-registered rule HD (read from the file).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exchange_analysis import BAND, jload
from make_core_figures import AQUA, BLUE, GRID, INK, MUTED, ORANGE, save          # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "runs_core")
POLICY = {"full": ("full augmentation", BLUE), "crop": ("crop and flip only", ORANGE), "color": ("colour only (no crop)", AQUA)}
# labels placed by hand: only the cells the text talks about (cell -> (dx, dy) in points, text); everything else stays unlabelled so that nothing collides
TAGS = {
    "a": {"color V=128": (8, -3, "colour only"), "full 9 bits": (-4, -14, "9 bits"), "full 11 bits": (-6, -14, "11 bits")},
    "b": {"color V=128": (8, -3, "colour only")},
    "c": {"color V=128": (8, -3, "colour only")},
}


def pol(label):
    return label.split()[0]


def marker(label):
    return "s" if "bits" in label else "o"


def draw(ax, cells, xk, yk, tags):
    for lab, c in cells.items():
        p = pol(lab)
        ax.scatter(c[xk], c[yk], s=34, marker=marker(lab), color=POLICY[p][1], edgecolor="white", linewidth=0.8, zorder=3)
        if lab in tags:
            dx, dy, text = tags[lab]
            ax.annotate(text, (c[xk], c[yk]), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=MUTED, zorder=4)


def main():
    v = jload(os.path.join(CORE, "exchange_verdict.json"))
    if not v or "cells" not in v:
        print("runs_core/exchange_verdict.json missing: run exchange_analysis.py first")
        return
    cells = {k: c for k, c in v["cells"].items() if c}
    hd = v.get("HD", {})
    fig, axs = plt.subplots(1, 3, figsize=(8.8, 3.3))

    ax = axs[0]
    hmax = max(c["H"] for c in cells.values()) * 1.06
    xs = np.array([0.0, hmax])
    ytop = max(c["I"] for c in cells.values()) * 1.12
    for e in BAND:
        ax.plot(xs, e * xs, color=MUTED, lw=0.8, ls="--", zorder=1)
        x_lab = min(hmax * 0.985, 0.93 * ytop / e)                                   # where the ray meets the top of the panel, or its right end
        ax.text(x_lab, e * x_lab, "$\\eta$ = %.2f " % e, color=MUTED, fontsize=7, ha="right", va="bottom")
    draw(ax, cells, "H", "I", TAGS["a"])
    ax.set_xlim(0, hmax)
    ax.set_ylim(0, ytop)
    ax.set_xlabel("word entropy H(W), bits")
    ax.set_ylabel("I(W; class), bits")
    ax.set_title("(a) bits of class per bit of word", loc="left", fontsize=8.5)

    for ax, xk, ykey, lab, rho, ttl in ((axs[1], "H", "probe", "word entropy H(W), bits", hd.get("spearman_H"), "(b) the probe against H(W)"),
                                        (axs[2], "I", "probe", "class information I(W; class), bits", hd.get("spearman_I"), "(c) the probe against I(W; class)")):
        draw(ax, cells, xk, ykey, TAGS["b" if xk == "H" else "c"])
        ax.set_xlabel(lab)
        ax.set_title(ttl, loc="left", fontsize=8.5)
        if rho is not None and not (isinstance(rho, float) and np.isnan(rho)):
            ax.text(0.97, 0.05, "Spearman %.2f" % rho, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
        ax.set_xlim(0, max(c[xk] for c in cells.values()) * 1.08)
        ax.set_ylim(np.floor(min(c["probe"] for c in cells.values()) / 10) * 10 - 2, max(c["probe"] for c in cells.values()) + 6)
    axs[1].set_ylabel("Sender linear probe, %")

    handles = [plt.Line2D([], [], marker="o", ls="", color=col, markeredgecolor="white", markersize=6, label=name) for name, col in POLICY.values()]
    handles += [plt.Line2D([], [], marker="o", ls="", color=MUTED, markeredgecolor="white", markersize=6, label="one word, V symbols"),
                plt.Line2D([], [], marker="s", ls="", color=MUTED, markeredgecolor="white", markersize=6, label="k-bit code")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.05), handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout()
    save(fig, "fig_exchange")


if __name__ == "__main__":
    main()
