"""Figure of block X (heterogeneous parties), drawn from runs_core/het_verdict.json, runs_core/exchange_verdict.json and runs/*/readouts.json only.

    python make_het_figure.py        ->  ../report/figs_core/fig_het.pdf (+ .png)

(a) Sender linear probe against the message channel, three crop-and-flip-only regimes: both agents see RGB (orange, the views share colour), both see luminance only (grey, control),
    the Sender sees luminance and the Receiver the colour differences (black: the views share no colour by construction).  The heterogeneous and luminance probes are on luminance
    inputs, the RGB probes on RGB inputs: only the curves' shapes are compared, the floors (untrained backbone of the same input) are the dashed lines.
(b) eta = I(W; class) / H(W) of the word at V = 128 and V = 2048 for the four regimes (blue = RGB with full augmentation, the reference).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_core_figures import BLUE, GRID, INK, MUTED, ORANGE, probes, save          # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
CORE, RUNS = os.path.join(HERE, "runs_core"), os.path.join(HERE, "runs")
GREY = "#8e8d88"
XLAB = ["V = 128\n7 bits", "V = 2048\n11 bits", "32 bits", "128 bits", "continuous"]


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def mean_probe(base, aug, n):
    v = list(probes(base, aug).values())
    return float(np.mean(v)) if len(v) >= n else None


def main():
    het = jload(os.path.join(CORE, "het_verdict.json"))
    ex = jload(os.path.join(CORE, "exchange_verdict.json"))
    if not het or not ex:
        print("runs_core/het_verdict.json or exchange_verdict.json missing")
        return
    c = het["cells"]
    rgb = [mean_probe("V128", "crop", 5), mean_probe("V2048", "crop", 2), None, mean_probe("sigk128", "crop", 2), mean_probe("cont", "crop", 5)]
    lum = [None, c["lum-lum V=2048"]["sender"], None, None, c["lum-lum continuous"]["sender"]]
    hetc = [c["het V=128"]["sender"], c["het V=2048"]["sender"], c["het 32 bits"]["sender"], None, c["het continuous"]["sender"]]
    floor_rgb = [100 * jload(os.path.join(RUNS, "floor_s%d" % s, "readouts.json"))["sender"]["linear"]["acc"] for s in range(5) if jload(os.path.join(RUNS, "floor_s%d" % s, "readouts.json"))]
    floor_lum = het["floors"]["lum"]["sender"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.8, 3.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    x = np.arange(5)
    for ys, col, lab, mk in ((rgb, ORANGE, "both see RGB (the views share colour)", "o"), (lum, GREY, "both see luminance only (control)", "s"), (hetc, INK, "luminance against colour differences", "D")):
        idx = [i for i, y in enumerate(ys) if y is not None]
        ax.plot(x[idx], [ys[i] for i in idx], color=col, lw=1.3, marker=mk, ms=5.5, mec="white", mew=0.8, label=lab, zorder=3)
    if floor_rgb:
        ax.axhline(np.mean(floor_rgb), color=ORANGE, lw=0.8, ls="--", zorder=1)
        ax.text(5.55, np.mean(floor_rgb) + 0.2, "untrained RGB", color=MUTED, fontsize=7, va="bottom", ha="right")
    ax.axhline(floor_lum, color=INK, lw=0.8, ls="--", zorder=1)
    ax.text(5.55, floor_lum - 0.3, "untrained luminance", color=MUTED, fontsize=7, va="top", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(XLAB, fontsize=8)
    ax.set_xlim(-0.3, 5.6)
    ax.set_ylim(34, 88)
    ax.set_ylabel("Sender linear probe on CIFAR-10, %")
    ax.set_title("(a) what the Sender keeps, by channel", loc="left", fontsize=8.5)
    for ys, col, txt in ((hetc, INK, "luminance /\ncolour differences"), (lum, GREY, "luminance /\nluminance"), (rgb, ORANGE, "RGB / RGB")):
        i = max(k for k, y in enumerate(ys) if y is not None)
        ax.text(i + 0.14, ys[i], txt, color=col if col != GREY else MUTED, fontsize=7, va="center", ha="left", linespacing=1.05)
    handles, labels = ax.get_legend_handles_labels()

    rows = [("full augmentation, RGB", BLUE, ex["cells"]["full V=128"]["eta"], ex["cells"]["full V=2048"]["eta"]),
            ("crop only, RGB", ORANGE, ex["cells"]["crop V=128"]["eta"], ex["cells"]["crop V=2048"]["eta"]),
            ("luminance, luminance", GREY, None, c["lum-lum V=2048"]["eta"]),
            ("luminance, colour differences", INK, c["het V=128"]["eta"], c["het V=2048"]["eta"])]
    y = np.arange(len(rows))[::-1]
    for yy, (lab, col, e128, e2048) in zip(y, rows):
        if e128 is not None and e2048 is not None:
            bx.plot([e128, e2048], [yy, yy], color=col, lw=1.0, zorder=2)
        if e128 is not None:
            bx.scatter(e128, yy, s=38, marker="o", color=col, edgecolor="white", linewidth=0.8, zorder=3)
        if e2048 is not None:
            bx.scatter(e2048, yy, s=38, marker="s", color=col, edgecolor="white", linewidth=0.8, zorder=3)
    bx.set_yticks(y)
    bx.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    bx.set_xlim(0, 0.32)
    bx.set_xlabel("$\\eta$ = I(W; class) / H(W)")
    bx.grid(axis="y", visible=False)
    bx.set_title("(b) class share of the word", loc="left", fontsize=8.5)
    bx.scatter([], [], marker="o", color=MUTED, s=30, label="V = 128")
    bx.scatter([], [], marker="s", color=MUTED, s=30, label="V = 2048")
    bx.legend(loc="upper right", fontsize=7)
    fig.legend(handles, labels, loc="lower left", ncol=3, fontsize=7, bbox_to_anchor=(0.02, -0.07), columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout()
    save(fig, "fig_het")


if __name__ == "__main__":
    main()
