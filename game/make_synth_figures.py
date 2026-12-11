"""Figures of block E1 (the synthetic factorised world), drawn from runs_synth/*/eval.json and runs_core/synth_theory_predictions_v2.json (v1 if v2 is missing) only; no number is typed in.

    python make_synth_figures.py        ->  ../report/figs_core/fig_synth_word.pdf, fig_synth_backbone.pdf (+ .png)

fig_synth_word      the share phi_j of each factor's entropy identified by the test-time symbol: the finite-alphabet theory (top row) and the trained networks (bottom row, seed means), colour shared
                    (left) and colour unshared (right), V = 4 ... 256.  Darker = larger share.
fig_synth_backbone  (a) what the Sender backbone keeps relative to the untrained backbone of the same seed (probe bits minus floor), per factor, for one word V = 8, one word V = 256 and the continuous
                    channel, colour shared and unshared; (b) the share of the colour in the word at V = 8 against how much of the colour the two views share (eps_colour), with the theory's step; (c) the
                    training dynamics at V = 8, colour shared: probe bits of every factor at steps 0, 300, 1000, 2500 and 6000.
A cell with missing runs is drawn from the seeds that exist and annotated with their number.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import synth_data as S
from make_core_figures import BLUE, INK, MUTED, ORANGE, save          # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
FACTOR_LABEL = {"shape": "shape (class)", "colour": "colour", "pos": "position", "scale": "size", "bg": "background"}
TICK_LABEL = {"shape": "shape\n(class)", "colour": "colour", "pos": "position", "scale": "size", "bg": "back-\nground"}
VS = (4, 8, 16, 32, 64, 128, 256)
SEEDS = range(5)
GREYS = {"V8": "#b4b2ac", "V256": "#6f6d68", "cont": INK}


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def runs(prefix, seeds=SEEDS):
    return [r for r in (jload(os.path.join(HERE, "runs_synth", "%s_s%d" % (prefix, s), "eval.json")) for s in seeds) if r]


def mean_phi(rs, f):
    return float(np.mean([r["word"]["mi_frac"][f] for r in rs])) if rs else float("nan")


def draw_heat(ax, mat, title, show_y):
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
    ax.set_yticks(range(len(S.FACTORS)))
    ax.set_yticklabels([FACTOR_LABEL[f] for f in S.FACTORS] if show_y else [], fontsize=7)
    ax.set_title(title, loc="left", fontsize=8)


def fig_word(theory):
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.9), sharex=True)
    for col, (cond, tcond, title) in enumerate((("cs", "colour_shared", "colour shared"), ("cu", "colour_unshared", "colour unshared"))):
        th = np.array([[theory["conditions"][tcond]["per_V"][str(v)]["phi"][f] for v in VS] for f in S.FACTORS]) if theory else np.full((5, len(VS)), np.nan)
        draw_heat(axs[0, col], th, "best known code (theory v2): %s" % title, col == 0)
        ex = np.array([[mean_phi(runs("syn_%s_V%d" % (cond, v)), f) for v in VS] for f in S.FACTORS])
        n = min([len(runs("syn_%s_V%d" % (cond, v))) for v in VS])
        draw_heat(axs[1, col], ex, "trained networks: %s (n = %d seeds)" % (title, n), col == 0)
        axs[1, col].set_xlabel("vocabulary size V")
    fig.tight_layout()
    save(fig, "fig_synth_word")


def fig_backbone(theory):
    fig = plt.figure(figsize=(9.8, 3.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1.0, 1.25], wspace=0.42)
    # (a) retention relative to the floor
    ax = fig.add_subplot(gs[0])
    cells = [("cs", "V8", "V = 8"), ("cs", "V256", "V = 256"), ("cs", "cont", "continuous"), ("cu", "V8", "V = 8"), ("cu", "V256", "V = 256"), ("cu", "cont", "continuous")]
    width = 0.13
    xs = np.arange(len(S.FACTORS))
    for k, (cond, ch, lab) in enumerate(cells):
        rs = runs("syn_%s_%s" % (cond, ch))
        vals = [float(np.mean([r["sender"][f]["bits"] - r["dynamics"][0]["sender"][f] for r in rs])) if rs else float("nan") for f in S.FACTORS]
        off = (k - 2.5) * width
        ax.bar(xs + off, vals, width * 0.92, color=GREYS[ch], hatch="//" if cond == "cu" else None, edgecolor="white" if cond == "cs" else MUTED, linewidth=0.4,
               label=("shared: " if cond == "cs" else "unshared: ") + lab if cond else lab)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([TICK_LABEL[f] for f in S.FACTORS], fontsize=7)
    ax.set_ylabel("probe bits minus untrained floor")
    ax.set_title("(a) backbone gain over the floor", loc="left", fontsize=7.5)
    ax.legend(fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), handlelength=1.2, columnspacing=0.8)
    # (b) dose-response
    ax = fig.add_subplot(gs[1])
    doses = [(0.0, "syn_cs_V8"), (0.2, "syn_d0.2_V8"), (0.5, "syn_d0.5_V8"), (0.8, "syn_d0.8_V8"), (1.0, "syn_cu_V8")]
    pts = [(e, [r["word"]["mi_frac"]["colour"] for r in runs(p)]) for e, p in doses]
    pts = [(e, v) for e, v in pts if v]
    ax.plot([e for e, _ in pts], [np.mean(v) for _, v in pts], color=INK, marker="o", ms=4, lw=1.1, zorder=3)
    for e, v in pts:
        ax.scatter([e] * len(v), v, s=8, color=ORANGE, alpha=0.6, zorder=2)
    if theory:
        te = [0.0, 0.2, 0.5, 0.8, 1.0]
        tv = [theory["conditions"]["colour_shared"]["per_V"]["8"]["phi"]["colour"], theory["conditions"]["dose_colour_0.2"]["per_V"]["8"]["phi"]["colour"], theory["conditions"]["dose_colour_0.5"]["per_V"]["8"]["phi"]["colour"],
              theory["conditions"]["dose_colour_0.8"]["per_V"]["8"]["phi"]["colour"], theory["conditions"]["colour_unshared"]["per_V"]["8"]["phi"]["colour"]]
        ax.step(te, tv, where="post", color=MUTED, lw=1.0, ls="--", zorder=1, label="theory")
        ax.legend(fontsize=6.5, loc="upper right")
    ax.set_xlabel("$\\epsilon_{colour}$ (0 = copied, 1 = drawn separately)")
    ax.set_ylabel("colour share of the word, V = 8")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("(b) colour share vs sharing", loc="left", fontsize=7.5)
    # (c) dynamics
    ax = fig.add_subplot(gs[2])
    rs = runs("syn_cs_V8")
    if rs:
        steps = [q["step"] for q in rs[0]["dynamics"]]
        for f, col in zip(S.FACTORS, (BLUE, ORANGE, MUTED, "#9b59b6", INK)):
            ys = np.array([[q["sender"][f] for q in r["dynamics"]] for r in rs if len(r["dynamics"]) == len(steps)])
            ax.plot(range(len(steps)), ys.mean(0), marker="o", ms=3.5, lw=1.1, color=col, label=FACTOR_LABEL[f])
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels([str(s) for s in steps], fontsize=7)
        ax.legend(fontsize=6, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, handlelength=1.2)
    ax.set_xlabel("training step")
    ax.set_ylabel("Sender backbone probe bits")
    ax.set_title("(c) dynamics, colour shared, V = 8", loc="left", fontsize=7.5)
    save(fig, "fig_synth_backbone")


def main():
    theory = jload(os.path.join(HERE, "runs_core", "synth_theory_predictions_v2.json")) or jload(os.path.join(HERE, "runs_core", "synth_theory_predictions.json"))      # v2: the corrected search
    fig_word(theory)
    fig_backbone(theory)


if __name__ == "__main__":
    main()
