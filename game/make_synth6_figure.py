"""Figure of block E6 (the channel-by-augmentation interaction in a world where the class factor can be taken), drawn from runs_synth/syn6_*/eval.json through the loaders of synth6_gate.py; no number is typed in.

    python make_synth6_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_interaction.pdf (+ .png)

Two worlds that differ in one thing: U = world W5 (the class factor shared, the colour drawn separately in each view) and S = the same with the colour copied into both views.  Background contrast 0.05 unless stated.
(a) the Sender backbone's linear-probe bits about the class factor (at most 2.585) for one word of V = 4, 8, 16, 64 symbols and for the continuous message, in U (blue) and S (orange); dots = seeds, lines = seed means;
the dotted line is the untrained backbone of the same seeds (step 0 of the probe dynamics saved in each eval.json).
(b) the interaction I = [B(U) - B(S)] at the channel minus the same difference at the continuous channel (bit; positive = the backbone of the channel ends with fewer class bits than the continuous channel's when
the colour becomes shared), seed mean with its 95% t interval; the hollow point is the negative control at background contrast 1 (V = 8).
(c) the shares of the class factor (U, S) and of the colour (S) in the word, phi = the share of the factor's entropy identified by the word.
Written only when every rule of the gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_core_figures as M
import synth6_gate as G
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
CHANNELS = (4, 8, 16, 64, "cont")
LABELS = ["4", "8", "16", "64", "cont."]


def floor_bits(r):
    for e in r.get("dynamics") or []:
        if e.get("step") == 0:
            return e["sender"]["shape"]
    return float("nan")


def build(root, name="fig_synth_interaction"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("EI1", "EI2", "EI3", "EI4", "EI5", "EI6")):
        print("block E6: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.1))
    ax = axs[0]
    for w, col, dx, lab in (("u", BLUE, -0.1, "U: colour drawn separately"), ("s", ORANGE, 0.1, "S: colour copied")):
        means = []
        for i, ch in enumerate(CHANNELS):
            rs = G.cells(root, ch, G.C_MAIN)[w]
            vals = [G.bits(r) for r in rs] if rs else []
            means.append(np.mean(vals) if vals else np.nan)
            ax.scatter([i + dx] * len(vals), vals, s=9, color=col, alpha=0.55, linewidths=0, zorder=3)
        ax.plot(np.arange(len(CHANNELS)) + dx, means, color=col, lw=1.2, marker="o", ms=4.5, zorder=2, label=lab)
    ax.set_xticks(range(len(CHANNELS)))
    ax.set_xticklabels(LABELS, fontsize=7.5)
    ax.set_xlabel("channel: words of V symbols, or continuous", fontsize=7.5)
    ax.set_ylabel("Sender probe bits about the class factor", fontsize=7.5)
    fl = [floor_bits(r) for ch in CHANNELS for w in ("u", "s") for r in (G.cells(root, ch, G.C_MAIN)[w] or [])]
    fl = [x for x in fl if x == x]
    if fl:
        ax.axhline(float(np.mean(fl)), color=MUTED, lw=0.9, ls=":", zorder=1)
        ax.text(4.4, float(np.mean(fl)) - 0.05, "untrained backbone", fontsize=6.5, color=MUTED, ha="right", va="top")
    ax.set_ylim(-0.05, 2.75)
    ax.legend(fontsize=6.8, loc="center left", bbox_to_anchor=(0.0, 0.52), frameon=False)
    ax.set_title("(a) class bits in the Sender backbone", loc="left", fontsize=8)
    ax = axs[1]
    xs, ms, los, his = [], [], [], []
    for i, V in enumerate((4, 8, 16, 64)):
        I = G.interaction(root, V, G.C_MAIN)
        if I is not None:
            m, lo, hi = G.ci(I)
            xs.append(i)
            ms.append(m)
            los.append(m - lo)
            his.append(hi - m)
    ax.errorbar(xs, ms, yerr=[los, his], fmt="o", color=INK, capsize=3, ms=5, lw=1.2, zorder=3)
    Ic = G.interaction(root, 8, G.C_CTRL)
    if Ic is not None:
        m, lo, hi = G.ci(Ic)
        ax.errorbar([4.4], [m], yerr=[[m - lo], [hi - m]], fmt="o", mfc="white", mec=INK, color=INK, capsize=3, ms=5, lw=1.2, zorder=3)
        ax.text(4.2, m, "V = 8, contrast 1", fontsize=6.5, color=MUTED, ha="right", va="center")
    ax.axhline(0, color=MUTED, lw=0.9, zorder=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["4", "8", "16", "64", ""], fontsize=7.5)
    ax.set_xlim(-0.5, 5.0)
    ax.set_xlabel("one word of V symbols", fontsize=7.5)
    ax.set_ylabel("interaction (bit)", fontsize=7.5)
    ax.set_title("(b) interaction: channel minus continuous", loc="left", fontsize=8)
    ax = axs[2]
    for w, f, col, ls, lab in (("u", "shape", BLUE, "-", "class factor, U"), ("s", "shape", ORANGE, "--", "class factor, S"), ("s", "colour", ORANGE, "-", "colour, S")):
        means = []
        for i, V in enumerate((4, 8, 16, 64)):
            rs = G.cells(root, V, G.C_MAIN)[w]
            vals = [r["word"]["mi_frac"][f] for r in rs] if rs else []
            means.append(np.mean(vals) if vals else np.nan)
            ax.scatter([i] * len(vals), vals, s=8, color=col, alpha=0.4, linewidths=0, zorder=3)
        ax.plot(range(4), means, color=col, ls=ls, lw=1.2, marker="o", ms=4, zorder=2, label=lab)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["4", "8", "16", "64"], fontsize=7.5)
    ax.set_xlabel("one word of V symbols", fontsize=7.5)
    ax.set_ylabel("share of the factor in the word", fontsize=7.5)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(fontsize=6.8, loc="center right", frameon=False)
    ax.set_title("(c) share of each factor the word identifies", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    a = p.parse_args()
    build(a.root)


if __name__ == "__main__":
    main()
