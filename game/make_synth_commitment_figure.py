"""Figure of the early commitment of the word (blocks E1 and E3; the time-resolved reading in report/REPORT_NOTES.md), drawn from runs_synth/*/eval.json only; no number is typed in.

    python make_synth_commitment_figure.py [--root DIR] [--out DIR]    ->  ../report/figs_core/fig_synth_commitment.pdf (+ .png)

The share phi_j of each factor's entropy that the word identifies, against the training step (log scale), colour shared, one panel per word size: (a) V = 4 and (b) V = 8, 6,000 steps (block E1, five seeds);
(c) V = 4 with 18,000 and 54,000 steps (block E3, only when those runs exist).  Thin lines = seeds, thick lines = seed means; colour, background and position are drawn, the other factors stay near zero.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_core_figures import BLUE, INK, MUTED, ORANGE         # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = (("bg", "background", INK), ("colour", "colour", ORANGE), ("pos", "position", MUTED))


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def runs(root, prefix, seeds=range(5)):
    return [r for r in (jload(os.path.join(root, "runs_synth", "%s_s%d" % (prefix, s), "eval.json")) for s in seeds) if r]


def curves(rs):
    """{step: {factor: [phi per run]}} from the dynamics (later entries of a repeated step win)."""
    out = {}
    for r in rs:
        by = {q["step"]: q for q in r["dynamics"] if "word" in q}
        for st, q in by.items():
            for f, _, _ in FACTORS:
                out.setdefault(st, {}).setdefault(f, []).append(q["word"]["mi_frac"][f])
    return out


def panel(ax, rs, title):
    c = curves(rs)
    steps = sorted(c)
    for f, lab, col in FACTORS:
        for i in range(len(rs)):
            ys = [c[st][f][i] if i < len(c[st][f]) else np.nan for st in steps if len(c[st][f]) == len(rs)]
            xs = [st for st in steps if len(c[st][f]) == len(rs)]
            if xs:
                ax.plot(xs, ys, color=col, lw=0.6, alpha=0.35, zorder=2)
        xs = [st for st in steps if len(c[st][f]) == len(rs)]
        if xs:
            ax.plot(xs, [np.mean(c[st][f]) for st in xs], color=col, lw=1.6, marker="o", ms=3, zorder=3, label=lab)
    ax.set_xscale("log")
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("training step")
    ax.set_title(title, loc="left", fontsize=7.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "report", "figs_core"))
    a = p.parse_args()
    long54, long18 = runs(a.root, "syn3_cs_V4_t54k"), runs(a.root, "syn3_cs_V4_t18k")
    n = 3 if long54 else 2
    fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.3), sharey=True, gridspec_kw={"wspace": 0.12})
    panel(axs[0], runs(a.root, "syn_cs_V4"), "(a) V = 4, colour shared, 6,000 steps")
    panel(axs[1], runs(a.root, "syn_cs_V8"), "(b) V = 8, colour shared, 6,000 steps")
    axs[0].set_ylabel("share of the factor in the word")
    axs[0].legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.02, 0.5), handlelength=1.2)
    if long54:
        panel(axs[2], long54, "(c) V = 4, colour shared, 54,000 steps")
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, "fig_synth_commitment.%s" % ext), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_synth_commitment")


if __name__ == "__main__":
    main()
