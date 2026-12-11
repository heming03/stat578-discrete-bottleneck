"""Figure of block BC (is the backbone's selection capacity-dependent?), drawn from runs_core/bc_verdict.json and runs_core/view_shared_info.json only.

    python make_bc_figure.py [--five]        ->  ../report/figs_core/fig_selection_capacity.pdf (+ .png); --five: bc5_verdict.json -> fig_selection_capacity5

One panel per channel, ordered by capacity.  Each point is one of the nine attributes:  x = what becomes shareable between two views when the colour augmentation is removed
(model-free, bits, crop-and-flip only minus full augmentation);  y = what the frozen Sender backbone gains in linear-probe bits about that attribute (same contrast, seed
means).  A narrow channel keeps one winner (saturation) and loses the rest; a wide channel moves with what became shareable.  rho = Spearman over the nine attributes.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_core_figures import INK, MUTED, ORANGE, save          # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "runs_core")
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
ORDER = [("V128", "one word, V = 128\n(7 bits)"), ("7 bits", "7-bit code"), ("V2048", "one word, V = 2048\n(11 bits)"), ("128 bits", "128-bit code"), ("continuous", "continuous\n(128 numbers)")]
TAG = {"saturation": (5, 4), "top_minus_bottom": (5, -3), "brightness": (-5, -2), "contrast": (4, 4)}
SHORT = {"saturation": "saturation", "top_minus_bottom": "top-bottom", "brightness": "red, green,\nblue, brightness", "contrast": "contrast"}


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--five", action="store_true", help="draw runs_core/bc5_verdict.json (block BC5: five seeds in every cell, after block G) as fig_selection_capacity5 instead of bc_verdict.json as fig_selection_capacity")
    cli = ap.parse_args()
    name = "bc5_verdict.json" if cli.five else "bc_verdict.json"
    v, sv = jload(os.path.join(CORE, name)), jload(os.path.join(CORE, "view_shared_info.json"))
    if not v or not sv or "channels" not in v:
        print("runs_core/%s or view_shared_info.json missing: run bc_gate.py%s first" % (name, " --seeds5" if cli.five else ""))
        return
    dS = {a: sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in ATTRS}
    chans = [(k, t) for k, t in ORDER if k in v["channels"]]
    fig, axs = plt.subplots(1, len(chans), figsize=(2.05 * len(chans) + 0.6, 2.9), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    ymin = min(min(v["channels"][k]["delta_bits"].values()) for k, _ in chans)
    ymax = max(max(v["channels"][k]["delta_bits"].values()) for k, _ in chans)
    for ax, (k, title) in zip(axs, chans):
        c = v["channels"][k]
        x = np.array([dS[a] for a in ATTRS])
        y = np.array([c["delta_bits"][a] for a in ATTRS])
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.scatter(x, y, s=24, color=ORANGE, edgecolor="white", linewidth=0.7, zorder=3)
        for a, (dx, dy) in TAG.items():
            i = ATTRS.index(a)
            ax.annotate(SHORT[a], (x[i], y[i]), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=MUTED, ha="left" if dx >= 0 else "right")
        ax.set_title(title, fontsize=8, linespacing=1.1)
        ax.text(0.04, 0.97, "$\\rho$ = %+.2f\nsat. share %.2f" % (c["rho"], c["saturation_share"]), transform=ax.transAxes, fontsize=7, color=INK, va="top", linespacing=1.2)
        ax.set_xlim(-0.05, 1.12)
        ax.set_ylim(ymin - 0.12, ymax + 0.2)
        ax.set_xlabel("shareable bits gained", fontsize=7.5)
    axs[0].set_ylabel("backbone probe bits gained", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_selection_capacity5" if cli.five else "fig_selection_capacity")


if __name__ == "__main__":
    main()
