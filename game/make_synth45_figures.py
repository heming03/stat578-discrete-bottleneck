"""Figures of blocks E4 and E5 (the exchange rate between the colour's information and the background's visibility; the class factor against invisible or uninformative competitors), drawn from
runs_synth/syn4_*/eval.json, runs_synth/syn5_*/eval.json, runs_core/synth4_verdict.json (for the bootstrap intervals) and the prediction files only; no number is typed in.

    python make_synth45_figures.py [--root DIR] [--out DIR]    ->  ../report/figs_core/fig_synth_exchange.pdf, fig_synth_classonly.pdf (+ .png)

fig_synth_exchange   one panel per colour noise eps (information 3.0, 1.22, 0.44 bit): for each background contrast c the share of the five seeds in which the word's largest-share factor is the colour, the
                     background, the position or another factor (stacked bars); the equal-weights product predictor's switch c_50 (dotted vertical) and, where the colour is taken at all, the observed c_50 with its
                     bootstrap interval (solid vertical and bar).
fig_synth_classonly  the mean share phi_shape of the class factor in the word against the contrast of the background for V = 4 and 8 (points = seeds), with the contrast at which the pixel-level product predictor
                     changes from the background to the class factor (dotted vertical); the frozen reference of block E5.
Written only when at least 100 of the 105 runs of E4 (55 of the 60 of E5) are present, so that a partial interim look cannot stand in for a result (--partial overrides, for an interim look only).
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth_data as S
from make_core_figures import BLUE, INK, MUTED, ORANGE         # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
EPS4 = (0.0, 0.2, 0.4)
C4 = (0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
C5 = (1.0, 0.1, 0.05, 0.03, 0.02, 0.01)
EPS_COL = {0.0: ORANGE, 0.2: BLUE, 0.4: INK}


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def load(root, name):
    return jload(os.path.join(root, "runs_synth", name, "eval.json"))


def save_to(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "%s.%s" % (name, ext)), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


FACTOR_BARS = (("colour", "colour", ORANGE), ("bg", "background", MUTED), ("pos", "position", BLUE), ("other", "shape or size", "#d4d4d4"))


def fig_exchange(root, out):
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.2), sharey=True, gridspec_kw={"wspace": 0.09})
    pred = jload(os.path.join(root, "runs_core", "synth4_predictions.json"))
    v = jload(os.path.join(root, "runs_core", "synth4_verdict.json"))
    ex = v.get("EX7", {}) if v else {}
    idx = np.arange(len(C4))

    def at(c):                                   # position of a contrast on the categorical axis (log-linear interpolation between the grid points)
        return float(np.interp(np.log(c), np.log(np.asarray(C4[::-1])), idx[::-1]))

    handles = []
    for k, (ax, e) in enumerate(zip(axs, EPS4)):
        info = S.cross_view_information(dict(S.CONDITIONS["colour_shared"], colour=e))["colour"]
        bottom = np.zeros(len(C4))
        counts = {key: np.zeros(len(C4)) for key, _, _ in FACTOR_BARS}
        for j, c in enumerate(C4):
            rs = [r for r in (load(root, "syn4_V4_e%02d_c%02d_s%d" % (round(100 * e), round(100 * c), s)) for s in range(5, 10)) if r]
            for r in rs:
                top = max(S.FACTORS, key=lambda f: r["word"]["mi_frac"][f])
                counts[top if top in ("colour", "bg", "pos") else "other"][j] += 1.0 / max(len(rs), 1)
        for key, label, col in FACTOR_BARS:
            h = ax.bar(idx, counts[key], bottom=bottom, color=col, width=0.86, edgecolor="white", linewidth=0.8, zorder=2)
            if k == 0:
                handles.append((h, label))
            bottom += counts[key]
        ref = pred["c50_equal_weights_product"].get("%g" % e) if pred else None
        if ref:
            ax.axvline(at(ref), color=INK, ls=":", lw=1.1, zorder=3)
        c50 = ex.get("c50", {}).get(str(e))                                   # the verdict's keys are '0.0', '0.2', '0.4'
        ci = ex.get("c50_ci95", {}).get(str(e))
        ref_txt = "equal-weights product %.2f (dotted)" % ref if ref else ""
        if c50 is not None and c50 > min(C4) + 1e-9:                          # the colour is taken at some contrast of the grid: the observed switch is an estimate
            ax.plot([at(c50)] * 2, [0, 1.0], color=INK, lw=1.4, zorder=4)
            sub = "observed c$_{50}$ %.2f [%.2f, %.2f] (solid)\n%s" % (c50, ci[0], ci[1], ref_txt)
        else:
            sub = "the colour is never the largest share\n%s" % ref_txt
        ax.set_xticks(idx)
        ax.set_xticklabels(["%g" % c for c in C4], fontsize=6.5)
        ax.set_xlim(-0.6, len(C4) - 0.4)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("background contrast c")
        ax.grid(axis="x", visible=False)
        head = "(a) colour shared (%.2f bit)" % info if not e else "(%s) colour redrawn, p = %g (%.2f bit)" % ("abc"[k], e, info)
        ax.set_title(head + "\n" + sub, loc="left", fontsize=6.6, linespacing=1.35)
    axs[0].set_ylabel("share of the five seeds")
    fig.legend([h for h, _ in handles], [lab for _, lab in handles], loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.17), title="factor with the largest share in the word", title_fontsize=6.8)
    save_to(fig, out, "fig_synth_exchange")


def fig_classonly(root, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    pred = jload(os.path.join(root, "runs_core", "synth5_predictions.json"))
    for ax, V in zip(axs, (4, 8)):
        means = []
        for c in C5:
            rs = [r for r in (load(root, "syn5_V%d_c%02d_s%d" % (V, round(100 * c), s)) for s in range(10, 15)) if r]
            vals = [r["word"]["mi_frac"]["shape"] for r in rs]
            means.append(float(np.mean(vals)) if vals else float("nan"))
            if vals:
                ax.scatter([c] * len(vals), vals, s=8, color=BLUE, alpha=0.5, zorder=2)
        ax.plot(C5, means, color=INK, marker="o", ms=4, lw=1.3, zorder=3)
        if pred and pred.get("pixel_level_flip_to_class_factor"):
            ax.axvline(pred["pixel_level_flip_to_class_factor"], color=MUTED, ls=":", lw=1.0)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(C5)
        ax.set_xticklabels(["%g" % c for c in C5], fontsize=6, rotation=45)
        ax.minorticks_off()
        ax.set_ylim(-0.04, 1.06)
        ax.set_xlabel("background contrast c")
        ax.set_title("(%s) V = %d" % ("a" if V == 4 else "b", V), loc="left", fontsize=7.5)
    axs[0].set_ylabel("share of the class factor in the word")
    save_to(fig, out, "fig_synth_classonly")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "report", "figs_core"))
    p.add_argument("--partial", action="store_true", help="draw the figures even when the blocks are incomplete (interim look only: never for the report)")
    a = p.parse_args()
    for label, pattern, need, fn in (("E4", "syn4_*", 105, fig_exchange), ("E5", "syn5_*", 60, fig_classonly)):
        found = len(glob.glob(os.path.join(a.root, "runs_synth", pattern, "eval.json")))
        if found >= (1 if a.partial else need - 5):
            fn(a.root, a.out)
        else:
            print("block %s: %d of %d runs found under %s: figure not written (use --partial for an interim look)" % (label, found, need, a.root))


if __name__ == "__main__":
    main()
