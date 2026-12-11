"""Figures of the channel-by-augmentation experiment, drawn only from the analysis outputs (no number is typed in).

    python make_core_figures.py [name ...]   ->  ../report/figs_core/fig_shared_bits.pdf, fig_cells.pdf, fig_interaction.pdf, fig_selection.pdf (+ .png)

Reads runs_core/view_shared_info.json, runs_core/core_summary.json (interaction_analysis.py) and runs/*/readouts.json.  Colour follows the
entity: blue = full augmentation, orange = crop and flip only, in every figure (validated pair, dataviz skill); grey = references.  A panel
whose data are missing is skipped.

fig_interaction (Figure 1 of the report) and, in make_lg_figure.py, fig_lg_switch (Figure 2) are drawn in the style of the report: at the text
width of the report (6.5 in, so that the PDF is not rescaled), in Computer Modern, with all text at 8.5-10 pt (paper_context below).  The
environment variable FIG_OUT writes the figures to another folder (reproduce_figures.sh key uses it); core_summary.json can be recomputed from the
per-run files by interaction_analysis.py, which writes it to the path in CORE_SUMMARY if that is set; this script reads it from there.
"""
import contextlib
import json
import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)       # the bundled Computer Modern font has an old creation stamp; fontTools warns about it while embedding
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
CORE, RUNS = os.path.join(HERE, "runs_core"), os.path.join(HERE, "runs")
OUT = os.environ.get("FIG_OUT") or os.path.join(os.path.dirname(HERE), "report", "figs_core")
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"       # categorical slots 1-3 (validated all-pairs); aqua = colour-only, no crop
CHANNELS = [("continuous", "cont"), ("one-hot V=4", "V4"), ("one-hot V=128", "V128"), ("one-hot V=2048", "V2048"), ("7 bits", "sigk7"), ("128 bits", "sigk128")]
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
SHORT = {"mean_r": "red", "mean_g": "green", "mean_b": "blue", "brightness": "brightness", "contrast": "contrast", "saturation": "saturation",
         "edges": "edges", "top_minus_bottom": "top-bottom", "left_minus_right": "left-right"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


# The style of the report's two figures in the main text (Figure 1 and Figure 2): Computer Modern text at the width of the page.
PAPER_W = 6.5
PAPER_INK, PAPER_MUTED, PAPER_GRID = "#1b1b1b", "#575757", "#e4e4e4"
PAPER_STYLE = {"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
               "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 8.5, "legend.fontsize": 9,
               "axes.edgecolor": PAPER_MUTED, "axes.labelcolor": PAPER_INK, "xtick.color": PAPER_INK, "ytick.color": PAPER_INK, "text.color": PAPER_INK,
               "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": PAPER_GRID,
               "grid.linewidth": 0.7, "axes.axisbelow": True, "pdf.fonttype": 42, "figure.dpi": 150, "savefig.bbox": "tight"}


@contextlib.contextmanager
def paper_context(override=None):
    """Matplotlib's defaults plus PAPER_STYLE (and the overrides, a dict of rcParams), whatever the shared style above has set; the shared style is restored on exit."""
    with plt.style.context("default"):
        plt.rcParams.update(PAPER_STYLE)
        plt.rcParams.update(override or {})
        yield


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "%s.%s" % (name, ext)))
    plt.close(fig)
    print("wrote", name)


def fig_shared_bits():
    d = jload(os.path.join(CORE, "view_shared_info.json"))
    if not d:
        return
    full, crop = d["policies"]["full"], d["policies"]["crop"]
    order = sorted(ATTRS, key=lambda a: crop[a]["shared_bits"])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for off, pol, col, lab in ((0.19, full, BLUE, "full augmentation"), (-0.19, crop, ORANGE, "crop and flip only")):
        m = np.array([pol[a]["shared_bits"] for a in order])
        lo = np.array([pol[a]["min"] for a in order])
        hi = np.array([pol[a]["max"] for a in order])
        ax.barh(y + off, m, height=0.34, color=col, label=lab, zorder=2)
        ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt="none", ecolor=INK, elinewidth=0.8, capsize=0, zorder=3)
    ax.axvline(d["max_bits"], color=MUTED, lw=0.9, ls="--")
    ax.text(d["max_bits"], len(order) - 0.45, " ceiling log$_2$5", color=MUTED, ha="right", va="bottom", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[a] for a in order])
    ax.set_xlabel("bits that two augmented views share about the attribute")
    ax.set_xlim(0, d["max_bits"] * 1.02)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Quantity 1, model-free: what two views share", loc="left", fontsize=9)
    save(fig, "fig_shared_bits")


def probes(base, aug):
    pre = "crop_" if aug == "crop" else ""
    out = {}
    for s in range(5):
        r = jload(os.path.join(RUNS, "%s%s_s%d" % (pre, base, s), "readouts.json"))
        if r:
            out[s] = 100 * r["sender"]["linear"]["acc"]
    return out


def fig_cells():
    floor = [100 * jload(os.path.join(RUNS, "floor_s%d" % s, "readouts.json"))["sender"]["linear"]["acc"] for s in range(5) if jload(os.path.join(RUNS, "floor_s%d" % s, "readouts.json"))]
    simclr = [100 * jload(os.path.join(RUNS, "simclr_T0.5_s%d" % s, "readouts.json"))["sender"]["linear"]["acc"] for s in range(3) if jload(os.path.join(RUNS, "simclr_T0.5_s%d" % s, "readouts.json"))]
    fig, ax = plt.subplots(figsize=(6.9, 3.5))
    x = np.arange(len(CHANNELS))
    rng = np.random.default_rng(0)
    counts = {"full": [], "crop": []}
    for off, aug, col, lab in ((-0.19, "full", BLUE, "full augmentation"), (0.19, "crop", ORANGE, "crop and flip only")):
        means, pts = [], []
        for _, base in CHANNELS:
            p = probes(base, aug)
            means.append(np.mean(list(p.values())) if p else np.nan)
            pts.append(list(p.values()))
            counts[aug].append(len(p))
        ax.bar(x + off, means, width=0.34, color=col, alpha=0.9, label=lab, zorder=2)
        for xi, p in zip(x, pts):
            ax.scatter(xi + off + rng.uniform(-0.07, 0.07, len(p)), p, s=9, color=INK, zorder=3, linewidths=0)
    if floor:                                             # reference labels sit in the right margin (x in axes fraction, y in data)
        ax.axhline(np.mean(floor), color=MUTED, lw=0.9, ls="--")
        ax.text(1.01, np.mean(floor), "untrained\nbackbone %.1f" % np.mean(floor), color=MUTED, ha="left", va="center", fontsize=8, transform=ax.get_yaxis_transform(), clip_on=False)
    if simclr:
        ax.axhline(np.mean(simclr), color=MUTED, lw=0.9, ls=":")
        ax.text(1.01, np.mean(simclr), "SimCLR\n(T=0.5) %.1f" % np.mean(simclr), color=MUTED, ha="left", va="center", fontsize=8, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%d | %d runs" % (c.replace("one-hot ", "one-hot\n"), counts["full"][i], counts["crop"][i]) for i, (c, _) in enumerate(CHANNELS)], rotation=0, fontsize=7.5)
    ax.set_ylabel("Sender linear probe, CIFAR-10 (%)")
    ax.set_ylim(0, 92)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig_cells")


def fig_interaction():
    """Figure 1 of the report: the interaction (probe drop of the channel minus the drop of the continuous channel, full -> crop and flip) per channel,
    on three scales.  Bars: mean over the five paired seeds; whiskers: 95% t interval; dots: single seeds (filled: trained after the rule was written)."""
    s = jload(os.environ.get("CORE_SUMMARY") or os.path.join(CORE, "core_summary.json"))
    if not s or not s.get("interaction"):
        return
    data = s["interaction"]
    channels = [("one-hot V=4", "4"), ("one-hot V=128", "128"), ("one-hot V=2048", "2048"), ("7 bits", "7"), ("128 bits", "128")]
    scales = (("raw", "(a) raw scale (points)"), ("norm", "(b) floor-normalised"), ("logit", "(c) logit scale"))
    if any(c not in data for c, _ in channels):
        return
    onehot_fill, bits_fill, edge = "#6fb6ba", "#c8e2e4", "#2a7f84"          # one hue: darker teal for one-hot symbols, lighter for k-bit codes
    ink, muted = PAPER_INK, PAPER_MUTED
    with paper_context():
        fig, axes = plt.subplots(1, 3, figsize=(PAPER_W, 2.6))
        fig.subplots_adjust(left=0.075, right=0.995, top=0.89, bottom=0.32, wspace=0.50)
        x = np.arange(len(channels))
        for ai, (ax, (scale, title)) in enumerate(zip(axes, scales)):
            mean = np.array([data[c][scale]["all"][0] for c, _ in channels])
            lo = np.array([data[c][scale]["all"][1] for c, _ in channels])
            hi = np.array([data[c][scale]["all"][2] for c, _ in channels])
            ax.bar(x, mean, width=0.62, color=[onehot_fill] * 3 + [bits_fill] * 2, edgecolor=edge, linewidth=0.9, zorder=2)
            ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=ink, elinewidth=1.3, capsize=3.2, capthick=1.3, zorder=4)
            for xi, (c, _) in zip(x, channels):
                for k, v in data[c]["per_seed"][scale].items():
                    k = int(k)
                    ax.scatter(xi + (k - 2) * 0.11, v, s=20, zorder=5, linewidths=1.0, edgecolors=ink, facecolors=ink if k >= 2 else "white")   # one fixed slot per seed, no jitter
            ax.axhline(0, color=ink, lw=0.9, zorder=3)
            allv = np.concatenate([lo, hi] + [[v for v in data[c]["per_seed"][scale].values()] for c, _ in channels])
            pad = 0.10 * (allv.max() - allv.min())
            ax.set_ylim(min(allv.min(), 0) - pad, max(allv.max(), 0) + pad * (3.0 if ai == 0 else 1.0))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xticks(x)
            ax.set_xticklabels([t for _, t in channels])
            ax.tick_params(axis="x", length=0, pad=3)
            ax.set_title(title, loc="left", pad=6)
            ax.set_xlim(-0.6, len(channels) - 0.4)
            for a, b, label in ((-0.40, 2.40, r"one-hot, $V$ symbols"), (2.60, 4.40, r"$k$ bits")):      # family brackets under the categories
                ax.plot([a, b], [-0.115, -0.115], transform=ax.get_xaxis_transform(), color=muted, lw=0.9, clip_on=False)
                ax.text((a + b) / 2, -0.14, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=ink)
            if ai == 0:                                                      # the means are labelled once, on the raw scale
                span = ax.get_ylim()[1] - ax.get_ylim()[0]
                for xi, (c, _), m, h in zip(x, channels, mean, hi):
                    top = max(h, max(data[c]["per_seed"][scale].values()))   # above the whisker and above every seed dot
                    ax.text(xi, top + 0.035 * span, r"$%.1f$" % m, ha="center", va="bottom", fontsize=9)
        handles = [Line2D([], [], marker="o", ls="", mfc=ink, mec=ink, ms=5, label="seeds 2-4 (confirmatory)"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec=ink, ms=5, label="seeds 0-1 (seen before)"),
                   Line2D([], [], color=ink, lw=1.3, marker="_", ms=7, label=r"bar: mean; whisker: 95% $t$ interval")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.6)
        save(fig, "fig_interaction")


def fig_selection():
    s = jload(os.path.join(CORE, "core_summary.json"))
    if not s or "delta_S" not in s:
        return
    panels = []
    for tier, tag in (("selection_strict", "seeds 2-4"), ("selection_all", "all seeds")):
        for lab, v in s.get(tier, {}).items():
            if lab in ("one-hot V=4", "one-hot V=128") and tier == "selection_strict":
                panels.append((lab, tag, v))
            elif lab in ("one-hot V=2048", "7 bits") and tier == "selection_all":
                panels.append((lab, tag + " (exploratory)", v))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 3.1), sharex=True, sharey=True, squeeze=False)
    xs = np.array([s["delta_S"][a] for a in ATTRS])
    colour = ["mean_r", "mean_g", "mean_b", "brightness", "contrast"]
    idx = {a: i for i, a in enumerate(ATTRS)}
    for ax, (lab, tag, v) in zip(axes[0], panels):
        ys = np.array([v["dC"][a] for a in ATTRS])
        ax.scatter(xs, ys, s=30, color=BLUE, zorder=3, linewidths=0)
        # label the outlier, the layout attributes and the colour cluster once (no overlapping text)
        ax.annotate("saturation", (xs[idx["saturation"]], ys[idx["saturation"]]), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=MUTED)
        for a, dx, dy, ha_ in (("edges", 5, 4, "left"), ("top_minus_bottom", 5, -8, "left"), ("left_minus_right", 5, 5, "left")):
            ax.annotate(SHORT[a], (xs[idx[a]], ys[idx[a]]), xytext=(dx, dy), textcoords="offset points", ha=ha_, fontsize=7, color=MUTED)
        cx, cy = np.mean([xs[idx[a]] for a in colour]), np.mean([ys[idx[a]] for a in colour])
        ax.annotate("5 other colour\nattributes", (cx, cy), xytext=(16, 3), textcoords="offset points", ha="left", va="center", fontsize=7, color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-0.08, 1.15)
        ax.set_title("%s, %s\n%d full vs %d crop runs\nSpearman %+.2f; class %+.2f bit" % (lab, tag, v["n"][0], v["n"][1], v["spearman"], v["d_class"]), fontsize=7.5, loc="left")
    axes[0][0].set_ylabel("change of the word's information\nabout the attribute (bits)")
    axes[0][0].set_ylim(-0.42, 0.65)
    fig.supxlabel("change of the information the two views share about the attribute (bits, model-free)", fontsize=8.5, y=-0.02)
    save(fig, "fig_selection")


def fig_words():
    path = os.path.join(CORE, "word_montage.npz")
    if not os.path.exists(path):
        return
    d = np.load(path)
    names = {"V128_s0": ("full augmentation", BLUE), "crop_V128_s0": ("crop and flip only", ORANGE), "color_V128_s0": ("flip + colour, no crop", AQUA)}
    rows = len(d["names"])
    top = d["means"].shape[1]
    fig, axes = plt.subplots(rows, top, figsize=(1.0 * top + 1.6, 1.25 * rows + 0.5), squeeze=False)
    for r in range(rows):
        lab, col = names.get(str(d["names"][r]), (str(d["names"][r]), MUTED))
        for c in range(top):
            ax = axes[r][c]
            im = d["means"][r][c]
            im = (im - im.min()) / max(float(im.max() - im.min()), 1e-6)                       # stretch each mean image to the full range
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title("%s %d%%" % (str(d["classes"][d["dominant"][r][c]])[:8], round(100 * d["share"][r][c])), fontsize=6.5, color=MUTED, pad=2)
        axes[r][0].set_ylabel(lab, fontsize=8, rotation=0, ha="right", va="center", labelpad=22, color=INK)
        axes[r][0].plot([-0.09], [0.5], marker="s", ms=6, color=col, transform=axes[r][0].transAxes, clip_on=False, zorder=5)
    fig.suptitle("What the ten most frequent words look like (mean image of the pictures that get the word, V = 128, seed 0)", fontsize=8.5, x=0.01, ha="left", y=1.0)
    save(fig, "fig_words")


FIGURES = {"words": fig_words, "shared_bits": fig_shared_bits, "cells": fig_cells, "interaction": fig_interaction, "selection": fig_selection}


def main(names=None):
    """python make_core_figures.py [interaction] [cells] ...   draws the named figures (default: all five)."""
    names = names or list(FIGURES)
    for n in names:
        if n not in FIGURES:
            raise SystemExit("unknown figure %r; the figures are: %s" % (n, ", ".join(FIGURES)))
        FIGURES[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
