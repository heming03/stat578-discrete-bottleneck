"""Figure of block DR (dose-response of the augmentation), drawn from runs/*/readouts.json and runs_core/view_shared_info_dose.json through the cell definitions and decision function of
dose_gate.py (the cells that the gate judges); no number is typed in.

    python make_dose_figure.py [--root DIR]     ->  ../report/figs_core/fig_dose.pdf (+ .png)

(a) colour axis: x = model-free shared bits (mean over the six colour attributes) of the four colour policies (crop and flip only, jit 0.25, jit 0.5, the full pipeline); y = Sender linear probe (%) of the
    continuous channel (grey, dashed) and of one word V = 128 (black, solid); dots = seeds, lines = seed means; the diamonds are the descriptive cell jit 2 (twice the default colour strength), if it was run.
(b) crop axis: x = model-free shared bits (mean over the three layout attributes) of the four crop policies (random resized crop with scale >= 0.2 = the full pipeline, >= 0.5, >= 0.8, no crop); y as in (a).
The Spearman correlations printed in the panels are those of the pre-registered rules DR3 and DR5 (shared bits against the drop of the V = 128 probe below the full pipeline), four points each.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dose_gate as G
import make_core_figures as M
from make_core_figures import INK, MUTED, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
STYLE = {"V128": dict(color=INK, ls="-", mfc=INK, label="one word, V = 128"), "cont": dict(color=MUTED, ls="--", mfc="white", label="continuous")}
COLOUR_LABEL = {"crop": "crop and\nflip only", "jit0.25": "jit 0.25", "jit0.5": "jit 0.5", "full": "full\npipeline"}
CROP_LABEL = {"full": "crop\n>= 0.2 (full)", "cs0.5": ">= 0.5", "cs0.8": ">= 0.8", "color": "no crop"}


def collect(root):
    sv = M.jload(os.path.join(root, "runs_core", "view_shared_info_dose.json"))
    out = {}
    for axis, levels, attrs in (("colour", G.COLOUR_AXIS, G.COLOUR), ("crop", G.CROP_AXIS, G.LAYOUT)):
        out[axis] = [{"lev": lev, "policy": pol, "x": G.shared(sv, pol, attrs), "V128": G.cell(root, prefix, "V128"), "cont": G.cell(root, prefix, "cont")} for lev, prefix, pol in levels]
    out["jit2"] = {"x": G.shared(sv, G.JIT2[1], G.COLOUR), "V128": G.cell(root, G.JIT2[0], "V128"), "cont": G.cell(root, G.JIT2[0], "cont")}
    return out


def panel(ax, rows, labels, xlabel, title, rho, extra=None):
    ok = [r for r in rows if r["x"] is not None]
    if not ok:
        ax.text(0.5, 0.5, "model-free shared bits missing", transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=8)
    for ch, st in STYLE.items():
        pts = [(r["x"], G.mean(r[ch])) for r in ok if G.mean(r[ch]) is not None]
        if pts:
            xs, ys = zip(*sorted(pts))
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=1.2, marker="o", ms=5, mfc=st["mfc"], mec=st["color"], label=st["label"], zorder=2)
        for r in ok:
            vals = [v for v in r[ch] if v is not None]
            ax.scatter([r["x"]] * len(vals), vals, s=7, color=st["color"], alpha=0.45, linewidths=0, zorder=3)
        if extra is not None and extra["x"] is not None and G.mean(extra[ch]) is not None:
            ax.plot([extra["x"]], [G.mean(extra[ch])], marker="D", ms=5, mfc=st["mfc"], mec=st["color"], ls="", zorder=4)
    if ok:
        top = ax.secondary_xaxis("top")
        top.set_xticks([r["x"] for r in ok])
        top.set_xticklabels([labels.get(r["policy"], r["policy"]) for r in ok], fontsize=6.3, color=MUTED, linespacing=1.0)
        top.tick_params(length=2, pad=1.5)
    if extra is not None and extra["x"] is not None and G.mean(extra["V128"]) is not None:
        ax.annotate("jit 2", (extra["x"], G.mean(extra["V128"])), xytext=(4, 4), textcoords="offset points", fontsize=6.3, color=MUTED)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, loc="left", fontsize=8.5, pad=24)
    if rho is not None:
        ax.text(0.03, 0.30, "Spearman = %+.2f over\nfour policies (shared bits\nagainst the drop of V = 128)" % rho, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8, color=INK, linespacing=1.2)


def build(root, name="fig_dose"):
    d = collect(root)
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("DR1", "DR3", "DR4", "DR5")):
        print("block DR: cells or model-free shared bits missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None, v
    if all(G.mean(r[ch]) is None for ax_ in ("colour", "crop") for r in d[ax_] for ch in ("V128", "cont")):
        return None, v
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
    panel(axs[0], d["colour"], COLOUR_LABEL, "bits shared about colour (model-free, mean of 6 attributes)", "(a) colour axis: from crop and flip only to the full pipeline",
          v["DR3"].get("spearman"), d["jit2"])
    panel(axs[1], d["crop"], CROP_LABEL, "bits shared about layout (model-free, mean of 3 attributes)", "(b) crop axis: from the full pipeline to no crop", v["DR5"].get("spearman"))
    axs[0].set_ylabel("Sender linear probe, CIFAR-10 (%)")
    if axs[0].get_legend_handles_labels()[0]:
        axs[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, name)
    return d, v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    a = p.parse_args()
    build(a.root)


if __name__ == "__main__":
    main()
