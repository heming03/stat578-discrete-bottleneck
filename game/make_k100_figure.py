"""Figure of block K100 (the first gate's channel-by-augmentation interaction on CIFAR-100), drawn from the decision function of k100_gate.py (runs/c100_*/readouts.json) and, as a reference row,
from runs_core/core_summary.json (the CIFAR-10 interaction of the first gate and block G); no number is typed in.

    python make_k100_figure.py [--root DIR]     ->  ../report/figs_core/fig_k100.pdf (+ .png)

(a) Sender linear probe (%) on CIFAR-100: bars = seed means (blue = full augmentation, orange = crop and flip only), dots = seeds, dashed line = the untrained backbone's probe.
(b) the paired interaction I = drop(target) - drop(continuous), drop = full minus crop-only, on the raw scale (points), per seed (dots) with the 95% t interval (n = 3) of rules K1 (V = 2048) and K2 (V = 128);
    the grey rows are the CIFAR-10 interactions (confirmatory seeds 2-4 of the first gate) for comparison.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import k100_gate as G
import make_core_figures as M
from make_core_figures import BLUE, INK, MUTED, ORANGE, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
ROWS = [("K1", "V2048", "one word V = 2048", "one-hot V=2048"), ("K2", "V128", "one word V = 128", "one-hot V=128")]


def build(root, name="fig_k100"):
    v = G.decide(root)
    if not PARTIAL and (v["K1"]["status"] == "INCOMPLETE" or v["K2"]["status"] == "INCOMPLETE"):
        print("block K100: CIFAR-100 runs or floors missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return v
    core = M.jload(os.path.join(root, "runs_core", "core_summary.json"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    cells = v["K3"].get("cells")
    rng = np.random.default_rng(0)
    if cells:
        x = np.arange(len(G.CHANNELS))
        for off, aug, col, lab in ((-0.19, "full", BLUE, "full augmentation"), (0.19, "crop", ORANGE, "crop and flip only")):
            ms = [cells["%s %s" % (c, aug)]["mean"] for c, _ in G.CHANNELS]
            ax.bar(x + off, ms, width=0.34, color=col, label=lab, zorder=2)
            for xi, (c, _) in zip(x, G.CHANNELS):
                pts = cells["%s %s" % (c, aug)]["seeds"]
                ax.scatter(xi + off + rng.uniform(-0.06, 0.06, len(pts)), pts, s=9, color=INK, linewidths=0, zorder=3)
        fl = v["K3"].get("floor")
        if fl:
            ax.axhline(fl["mean"], color=MUTED, lw=0.9, ls="--", label="untrained backbone (%.1f)" % fl["mean"])
        ax.set_xticks(x)
        ax.set_xticklabels([lab.replace("one word ", "one word\n") for _, lab in G.CHANNELS], fontsize=7.5)
        ax.legend(loc="upper right", fontsize=7, ncol=1)
    else:
        ax.text(0.5, 0.5, "CIFAR-100 runs missing", transform=ax.transAxes, ha="center", color=MUTED, fontsize=8)
    ax.set_ylabel("Sender linear probe, CIFAR-100 (%)")
    ax.set_title("(a) CIFAR-100: probes by channel and augmentation", loc="left", fontsize=8)
    ax.grid(axis="x", visible=False)
    # (b) the interaction
    ys, labels = [], []
    for k, (rule, key, lab, c10) in enumerate(ROWS):
        r = v[rule]
        yi = 2.0 * k
        labels.append(("CIFAR-100, " + lab, yi))
        if r["status"] != "INCOMPLETE":
            per = r["per_seed"]["raw"]
            bx.scatter(per, [yi] * len(per), s=24, color=BLUE, zorder=3)
            m, lo, hi, n = r["raw"]
            bx.plot([lo, hi], [yi, yi], color=INK, lw=1.2, zorder=2)
            bx.plot([m], [yi], marker="|", color=INK, ms=10, zorder=4)
            bx.annotate(r["status"].lower(), (hi, yi), xytext=(6, 0), textcoords="offset points", fontsize=6.5, color=MUTED, va="center")
        ref = (core or {}).get("interaction", {}).get(c10)
        if ref:
            per = [val for sd, val in ref.get("per_seed", {}).get("raw", {}).items() if int(sd) >= 2]
            if per:
                m, lo, hi, n = G.interval(per)
                yr = yi + 1.0
                labels.append(("CIFAR-10, " + lab, yr))
                bx.scatter(per, [yr] * len(per), s=20, color=MUTED, zorder=3)
                bx.plot([lo, hi], [yr, yr], color=MUTED, lw=1.0, zorder=2)
                bx.plot([m], [yr], marker="|", color=MUTED, ms=9, zorder=4)
    bx.axvline(0, color=MUTED, lw=0.9)
    bx.set_yticks([y for _, y in labels])
    bx.set_yticklabels([t for t, _ in labels], fontsize=7)
    bx.invert_yaxis()
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("interaction = drop(target) - drop(continuous), points", fontsize=7.5)
    bx.set_title("(b) paired interaction per seed, 95% t interval", loc="left", fontsize=8)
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
