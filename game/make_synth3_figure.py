"""Figure of block E3 (a perfectly shared class factor; world W3), drawn from runs_synth/syn3_w3_*/eval.json and runs_core/synth_theory_predictions_w3.json only; no number is typed in.

    python make_synth3_figure.py [--root DIR] [--out DIR]    ->  ../report/figs_core/fig_synth_w3.pdf (+ .png)

(a) the best known code (information only) in world W3 (shape eps 0: the class factor is copied into both views and carries 2.585 bit; colour unshared; position, size, background eps 0.3), V = 4 ... 64;
(b) the trained words (seed means) with the background at its original contrast; (c) the same with the background at contrast 0.05; (d) the game accuracy of the trained networks against the Bayes accuracy of the
best known code (128 candidates), for the two contrasts.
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
from make_core_figures import BLUE, INK, MUTED, ORANGE         # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
VS = (4, 8, 16, 64)
LABEL = {"shape": "shape (class)", "colour": "colour", "pos": "position", "scale": "size", "bg": "background"}


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def runs(root, V, tag):
    return [r for r in (jload(os.path.join(root, "runs_synth", "syn3_w3_V%d_%s_s%d" % (V, tag, s), "eval.json")) for s in range(5)) if r]


def heat(ax, mat, title, show_y):
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", BLUE, "#0f2f5c"])
    mat = np.clip(np.nan_to_num(mat), 0, 1)
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.05:
                ax.text(j, i, "%.2f" % mat[i, j], ha="center", va="center", fontsize=6, color="white" if mat[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(VS)))
    ax.set_xticklabels([str(v) for v in VS], fontsize=7)
    ax.set_yticks(range(5))
    ax.set_yticklabels([LABEL[f] for f in S.FACTORS] if show_y else [], fontsize=7)
    ax.set_title(title, loc="left", fontsize=7.5)
    ax.set_xlabel("vocabulary size V", fontsize=7.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "report", "figs_core"))
    a = p.parse_args()
    th = jload(os.path.join(a.root, "runs_core", "synth_theory_predictions_w3.json"))
    fig = plt.figure(figsize=(10.2, 3.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.35)
    mat = np.array([[th["conditions"]["w3_class_shared"]["per_V"][str(v)]["phi"][f] for v in VS] for f in S.FACTORS]) if th else np.full((5, len(VS)), np.nan)
    heat(fig.add_subplot(gs[0]), mat, "(a) best known code", True)
    for k, (tag, title) in enumerate((("c100", "(b) trained words, c = 1"), ("c05", "(c) trained words, c = 0.05"))):
        m = np.full((5, len(VS)), np.nan)
        for j, v in enumerate(VS):
            rs = runs(a.root, v, tag)
            if rs:
                for i, f in enumerate(S.FACTORS):
                    m[i, j] = np.mean([r["word"]["mi_frac"][f] for r in rs])
        heat(fig.add_subplot(gs[1 + k]), m, title, False)
    ax = fig.add_subplot(gs[3])
    xs = np.arange(len(VS))
    bayes = [th["conditions"]["w3_class_shared"]["per_V"][str(v)]["bayes_game_acc"] if th else np.nan for v in VS]
    for off, tag, lab, col in ((-0.17, "c100", "trained, c = 1", ORANGE), (0.17, "c05", "trained, c = 0.05", INK)):
        accs = [np.mean([r["game"]["acc"] for r in runs(a.root, v, tag)]) if runs(a.root, v, tag) else np.nan for v in VS]
        ax.bar(xs + off, accs, 0.32, color=col, label=lab)
    ax.plot(xs, bayes, color=MUTED, marker="_", ms=14, lw=0, mew=2, label="best known code (Bayes)")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in VS], fontsize=7)
    ax.set_xlabel("vocabulary size V", fontsize=7.5)
    ax.set_ylabel("game accuracy (128 candidates)")
    ax.set_title("(d) game accuracy", loc="left", fontsize=7.5)
    ax.legend(fontsize=6, loc="upper left")
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, "fig_synth_w3.%s" % ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_synth_w3")


if __name__ == "__main__":
    main()
