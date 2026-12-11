"""Figures of block E2 (a background-contrast dose-response and a second world), drawn from runs_synth/*/eval.json, runs_synth/accessibility_e2.json and the theory files only; no number is typed in.

    python make_synth2_figures.py [--root DIR] [--out DIR]    ->  ../report/figs_core/fig_synth_visibility.pdf, fig_synth_w2.pdf (+ .png)

fig_synth_visibility  (a) the manipulation: the share of the variance of the untrained Sender's features that varies with each factor, against the background contrast c (log scale; points = seeds, line = mean);
                      (b, c) the trained word at V = 4 and V = 8, colour shared: the share phi_j of each factor's entropy identified by the symbol against c (points = seeds, lines = means; dashed = the colour's
                      share in the best known code).  c = 1 is block E1.
fig_synth_w2          the second world: the best known code (top) and the trained words (bottom, seed means), colour shared (left) and unshared (right), V = 4, 8, 16, 64; right: the word's share of a factor
                      against the Sender backbone's change of probe bits relative to the untrained backbone of the same run, 24 runs, Spearman correlation per factor.
A cell with missing runs is drawn from the seeds that exist.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import synth_data as S
from exchange_analysis import spearman
from make_core_figures import BLUE, INK, MUTED, ORANGE         # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
CONTRASTS = (1.0, 0.5, 0.25, 0.1, 0.05)
COLOURS = {"shape": BLUE, "colour": ORANGE, "pos": MUTED, "scale": "#9b59b6", "bg": INK}
LABEL = {"shape": "shape (class)", "colour": "colour", "pos": "position", "scale": "size", "bg": "background"}


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def run_name(V, c, s):
    return "syn_cs_V%d_s%d" % (V, s) if c == 1.0 else "syn2_cs_V%d_c%02d_s%d" % (V, round(100 * c), s)


def load(root, name):
    return jload(os.path.join(root, "runs_synth", name, "eval.json"))


def save_to(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "%s.%s" % (name, ext)))
    plt.close(fig)
    print("wrote", name)


def fig_visibility(root, out):
    fig, axs = plt.subplots(1, 3, figsize=(9.8, 3.6), gridspec_kw={"width_ratios": [1.05, 1.0, 1.0], "wspace": 0.38})
    xs = np.arange(len(CONTRASTS))
    xt = [("%g" % c) for c in CONTRASTS]
    # (a) the manipulation
    ax = axs[0]
    rows = jload(os.path.join(root, "runs_synth", "accessibility_e2.json")) or []
    for f in ("shape", "colour", "pos", "scale", "bg"):
        mean = []
        for i, c in enumerate(CONTRASTS):
            vals = [r["sender"]["share"][f] for r in rows if abs(float(r["contrast"]) - c) < 1e-9 and r["run"].startswith(("syn_cs_V4", "syn2_cs_V4"))]
            mean.append(float(np.mean(vals)) if vals else float("nan"))
            if vals:
                ax.scatter([i] * len(vals), vals, s=6, color=COLOURS[f], alpha=0.45, zorder=2)
        ax.plot(xs, mean, color=COLOURS[f], lw=1.2, marker="o", ms=3, zorder=3, label=LABEL[f])
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(xt, fontsize=7.5)
    ax.set_xlabel("background contrast c")
    ax.set_ylabel("share of the initial feature variance")
    ax.set_title("(a) visibility of each factor at initialisation", loc="left", fontsize=7.5)
    # (b, c) the trained word
    theory = jload(os.path.join(root, "runs_core", "synth_theory_predictions_v2.json")) or jload(os.path.join(root, "runs_core", "synth_theory_predictions.json"))
    for ax, V, tag in ((axs[1], 4, "(b)"), (axs[2], 8, "(c)")):
        for f in ("shape", "scale", "pos", "colour", "bg"):
            mean = []
            for i, c in enumerate(CONTRASTS):
                rs = [r for r in (load(root, run_name(V, c, s)) for s in range(5)) if r]
                vals = [r["word"]["mi_frac"][f] for r in rs]
                mean.append(float(np.mean(vals)) if vals else float("nan"))
                if vals and f in ("colour", "bg", "pos"):
                    ax.scatter([i] * len(vals), vals, s=7, color=COLOURS[f], alpha=0.5, zorder=2)
            ax.plot(xs, mean, color=COLOURS[f], lw=1.2 if f in ("colour", "bg", "pos") else 0.7, marker="o", ms=3 if f in ("colour", "bg", "pos") else 2, zorder=3, label=LABEL[f])
        if theory:
            ax.axhline(theory["conditions"]["colour_shared"]["per_V"][str(V)]["phi"]["colour"], color=ORANGE, ls="--", lw=0.9, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(xt, fontsize=7.5)
        ax.set_xlabel("background contrast c")
        ax.set_ylabel("share of the factor in the word")
        ax.set_ylim(-0.04, 1.06)
        ax.set_title("%s trained word, V = %d, colour shared" % (tag, V), loc="left", fontsize=7.5)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.27, left=0.07, right=0.985, top=0.9)
    save_to(fig, out, "fig_synth_visibility")


def heat(ax, mat, vs, title, show_y):
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", BLUE, "#0f2f5c"])
    mat = np.clip(np.nan_to_num(mat), 0, 1)
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.05:
                ax.text(j, i, "%.2f" % mat[i, j], ha="center", va="center", fontsize=6, color="white" if mat[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(vs)))
    ax.set_xticklabels([str(v) for v in vs], fontsize=7)
    ax.set_yticks(range(len(S.FACTORS)))
    ax.set_yticklabels([LABEL[f] for f in S.FACTORS] if show_y else [], fontsize=7)
    ax.set_title(title, loc="left", fontsize=7.5)


def fig_w2(root, out):
    vs = (4, 8, 16, 64)
    theory = jload(os.path.join(root, "runs_core", "synth_theory_predictions_w2.json"))
    fig = plt.figure(figsize=(9.6, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.1], wspace=0.5, hspace=0.42)
    allx, ally = {f: [] for f in S.FACTORS}, {f: [] for f in S.FACTORS}
    for col, (tag, tcond, title) in enumerate((("w2cs", "w2_colour_shared", "colour shared"), ("w2cu", "w2_colour_unshared", "colour unshared"))):
        th = np.array([[theory["conditions"][tcond]["per_V"][str(v)]["phi"][f] for v in vs] for f in S.FACTORS]) if theory else np.full((5, len(vs)), np.nan)
        heat(fig.add_subplot(gs[0, col]), th, vs, "best known code: %s" % title, col == 0)
        mat, n = np.full((5, len(vs)), np.nan), 3
        for j, v in enumerate(vs):
            rs = [r for r in (load(root, "syn2_%s_V%d_s%d" % (tag, v, s)) for s in range(3)) if r]
            n = min(n, len(rs)) if rs else 0
            for i, f in enumerate(S.FACTORS):
                if rs:
                    mat[i, j] = np.mean([r["word"]["mi_frac"][f] for r in rs])
                for r in rs:
                    allx[f].append(r["word"]["mi_frac"][f])
                    ally[f].append(r["sender"][f]["bits"] - r["dynamics"][0]["sender"][f])
        ax = fig.add_subplot(gs[1, col])
        heat(ax, mat, vs, "trained words: %s (n = %d)" % (title, n), col == 0)
        ax.set_xlabel("vocabulary size V")
    ax = fig.add_subplot(gs[:, 2])
    for f in S.FACTORS:
        if allx[f]:
            rho = spearman(allx[f], ally[f])
            ax.scatter(allx[f], ally[f], s=9, color=COLOURS[f], alpha=0.65, label="%s  %+.2f" % (LABEL[f], rho) if rho == rho else LABEL[f])
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xlabel("share of the factor in the word")
    ax.set_ylabel("Sender probe bits minus untrained floor")
    ax.set_title("word share vs backbone change (24 runs)", loc="left", fontsize=7.5)
    ax.legend(fontsize=6.2, loc="upper left", handlelength=1.0, title="Spearman", title_fontsize=6.2)
    save_to(fig, out, "fig_synth_w2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "report", "figs_core"))
    a = p.parse_args()
    fig_visibility(a.root, a.out)
    fig_w2(a.root, a.out)


if __name__ == "__main__":
    main()
