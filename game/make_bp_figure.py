"""Figure of block B (the backbone side of the information ledger), drawn from runs_core/bp_verdict.json only.   python make_bp_figure.py -> ../report/figs_core/fig_backbone.pdf (+ .png)
Left: bits a LINEAR probe extracts from the frozen Sender backbone (rows: V = 128 and continuous channel; the three augmentations) and bits the WORD carries (plug-in mutual
information), for the nine attributes (5 equal-frequency bins; ceiling log2 5 = 2.32 bits); one sequential hue, darker = more bits.  Right: accuracy lost per class when the
colour augmentation is removed (full minus crop-only, seed means, percentage points)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from make_core_figures import BLUE, INK, MUTED, ORANGE, save

HERE = os.path.dirname(os.path.abspath(__file__))
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
SHORT = ["red", "green", "blue", "bright.", "contrast", "satur.", "edges", "top-bot.", "left-right"]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    v = json.load(open(os.path.join(HERE, "runs_core", "bp_verdict.json")))
    rows = [("backbone\nV = 128", [("full", v["table"]["V128 full"]), ("crop only", v["table"]["V128 crop"]), ("no crop", v["table"]["V128 color"])]),
            ("backbone\ncontinuous", [("full", v["table"]["cont full"]), ("crop only", v["table"]["cont crop"]), ("no crop", v["table"]["cont color"])]),
            ("word\nV = 128", [("full", v["words"]["V128 full"]), ("crop only", v["words"]["V128 crop"]), ("no crop", v["words"]["V128 color"])])]
    mat = np.array([[t[a] for a in ATTRS] for _, grp in rows for _, t in grp])
    labels = [(g, l) for g, grp in rows for l, _ in grp]
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", BLUE, "#0f2f5c"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1.7, aspect="auto")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "%.2f" % mat[i, j], ha="center", va="center", fontsize=7, color="white" if mat[i, j] > 0.85 else INK)
    ax.set_xticks(range(9))
    ax.set_xticklabels(SHORT, fontsize=7.5, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([l for _, l in labels], fontsize=7.5)
    for k, (g, grp) in enumerate(rows):
        ax.text(-0.27, 3 * k + 1, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, rotation=90, color=INK, linespacing=1.1)
        if k:
            ax.axhline(3 * k - 0.5, color="white", lw=3)
    ax.axvline(5.5, color="white", lw=3)
    ax.set_title("a  bits about each attribute: what the backbone keeps, what the word says", loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("bits", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    w = 0.38
    x = np.arange(10)
    for k, (chan, col) in enumerate((("V128", "#52514e"), ("cont", "#b4b3ad"))):
        loss = 100 * np.array(v["BP4"]["channels"][chan]["loss_by_class"])
        ax2.bar(x + (k - 0.5) * w, loss, width=w, color=col, label="V = 128" if chan == "V128" else "continuous", zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=7.5)
    ax2.set_ylabel("accuracy lost without the colour augmentation (points)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(fontsize=7.5, frameon=False)
    ax2.set_title("b  which classes lose most (full minus crop only)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.subplots_adjust(left=0.1)
    save(fig, "fig_backbone")


if __name__ == "__main__":
    main()
