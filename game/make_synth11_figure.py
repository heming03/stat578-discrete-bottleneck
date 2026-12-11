"""Figure of block E11 (at which colour noise does a trained word of V = 8 take the class?), drawn from runs_synth/syn11_* and runs_core/synth11_theory.json; no number is typed in.  Written after the gate.

    python make_synth11_figure.py [--root DIR]     ->  ../report/figs_core/fig_synth_price.pdf (+ .png)

(a) registered cells: the share of the class's entropy that the word identifies against the colour noise, random start and class readable to both agents at the start (dots: seeds; lines: means); under each
    noise level, the bits by which the objective prefers the best class code to the best code that ignores the class (theory file).
(b) post hoc: for every word that carries at most 0.05 bit about the colour and more about the class, its class information against the number of symbols it uses; steps: the most that a deterministic code
    with that many symbols can carry about six equiprobable classes.
Written only when every rule of the E11 gate can be evaluated (FIG_PARTIAL=1 gives an interim look).
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import synth11_gate as G
import synthx_lib as L
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style
from posthoc_e11 import ceiling_bits

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
ARM_COL = {"none": BLUE, "cb": ORANGE}
ARM_LAB = {"none": "random start", "cb": "class readable to both agents at the start"}


def build(root, name="fig_synth_price"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in G.RULES):
        print("block E11: cells missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    th = json.load(open(os.path.join(root, "runs_core", "synth11_theory.json")))["per_eps"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw={"width_ratios": [1.45, 1]})
    xs = list(range(len(G.EPS)))
    for arm, dx in (("none", -0.07), ("cb", 0.07)):
        means = []
        for i, e in enumerate(G.EPS):
            rs = G.cell(root, e, arm)
            if rs is None:
                means.append(float("nan"))
                continue
            vals = [L.phi(r, "shape") for r in rs]
            a.scatter([i + dx] * len(vals), vals, s=11, color=ARM_COL[arm], alpha=0.55, linewidths=0, zorder=3)
            means.append(sum(vals) / len(vals))
        a.plot([x + dx for x in xs], means, color=ARM_COL[arm], lw=1.6, marker="o", ms=4, zorder=4, label=ARM_LAB[arm])
    a.axhline(0.5, color=MUTED, lw=0.8, ls="--", zorder=1)
    a.set_xticks(xs)
    a.set_xticklabels(["%g\n%.1f" % (e, th["%.2f" % e]["delta_bits"]) for e in G.EPS], fontsize=6.8)
    a.set_ylim(-0.04, 1.06)
    a.set_xlabel("colour noise (below: bits by which the objective prefers the class)", fontsize=7.5)
    a.set_ylabel("share of the class's entropy in the word", fontsize=7.5)
    a.set_title("(a) registered cells", loc="left", fontsize=8)
    a.legend(fontsize=6.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.05))
    pts = {}
    for arm in G.ARMS:
        for e in G.EPS:
            rs = G.cell(root, e, arm)
            for r in rs or []:
                mc, mo = r["word"]["mi"]["shape"], r["word"]["mi"]["colour"]
                if mo <= 0.05 and mc > mo:
                    pts.setdefault((arm, int(r["word"]["used"])), []).append(mc)
    for (arm, k), vals in sorted(pts.items()):
        vals = sorted(vals)
        n = len(vals)
        off = -0.17 if arm == "none" else 0.17
        b.scatter([k + off + 0.2 * ((j / max(n - 1, 1)) - 0.5) for j in range(n)], vals, s=13, color=ARM_COL[arm], alpha=0.8, linewidths=0, zorder=3)
    ks = list(range(4, 9))
    for k in ks:
        b.hlines(ceiling_bits(k), k - 0.42, k + 0.42, color=MUTED, lw=1.2, zorder=2)
    b.axhline(math.log2(6), color=MUTED, lw=0.8, ls=":", zorder=1)
    b.set_xticks(ks)
    b.set_xlim(3.4, 8.6)
    b.set_ylim(0.6, 2.75)
    b.set_xlabel("symbols that the word uses (clean states)", fontsize=7.5)
    b.set_ylabel("class information of the word (bit)", fontsize=7.5)
    b.set_title("(b) post hoc: words about the class only", loc="left", fontsize=8)
    b.legend(handles=[Line2D([], [], color=MUTED, lw=1.2, label="most a code with these symbols can carry"),
                      Line2D([], [], color=MUTED, lw=0.8, ls=":", label="log$_2$6")], fontsize=6.3, frameon=False, loc="lower right")
    for ax_ in (a, b):
        ax_.tick_params(axis="y", labelsize=6.8)
    b.tick_params(axis="x", labelsize=6.8)
    fig.tight_layout()
    save(fig, name)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    build(p.parse_args().root)


if __name__ == "__main__":
    main()
