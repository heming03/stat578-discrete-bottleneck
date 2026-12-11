"""Figure of the linear-Gaussian toy model (toy_gaussian.py, graded-spectrum version) beside the measured exchange rates.   python make_toy_figure.py
Panel a: class bits against the rate R for the three augmentations (the Gaussian information bottleneck spends bits first on the factors most predictable across
the views); panel b: the exchange rate eta against R, toy (lines) and measured (points at the measured word entropy H; full = blue, crop only = orange, no crop = aqua);
panel c: a planted shared tag of b bits at R = 7 bits (class bits against b, with the budget line eta0 (R - b)).  The toy is not fitted: its eta is far above the
measured one and falls with R where the measured one is constant; it explains the direction of the selection and the conservation of bits, nothing more."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from make_core_figures import AQUA, BLUE, INK, MUTED, ORANGE, save
import toy_gaussian as T

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"full": BLUE, "crop only": ORANGE, "no crop (colour + flip)": AQUA}
LAB = {"full": "full augmentation", "crop only": "crop and flip only", "no crop (colour + flip)": "no crop"}


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def measured():
    """eta and H of the measured cells (seed means): V = 4, 10, 32, 128, 512, 2048 full; V = 4, 128, 2048 crop; V = 128 colour-only (no crop)."""
    out = {"full": [], "crop only": [], "no crop (colour + flip)": []}
    for pol, prefix, bases in (("full", "", ("V4", "V10", "V32", "V128", "V512", "V2048")), ("crop only", "crop_", ("V4", "V128", "V2048")), ("no crop (colour + flip)", "color_", ("V128",))):
        for b in bases:
            hs, es = [], []
            for s in range(5):
                a = jload(os.path.join(HERE, "runs_core", "%s%s_s%d" % (prefix, b, s), "attributes.json"))
                w = a.get("word_info") if a else None
                if w:
                    hs.append(w["H_word"])
                    es.append(w["class"] / w["H_word"])
            if hs:
                out[pol].append((float(np.mean(hs)), float(np.mean(es))))
    return out


def main():
    T.SPECTRUM = "beta"
    rates = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 20, 30, 40])
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4))
    ax = axes[0]
    for pol in T.RHO2:
        ax.plot(rates, [T.shares(pol, r)["class"] for r in rates], color=COL[pol], lw=1.4, label=LAB[pol])
    ax.set_xlabel("message rate R (bits)")
    ax.set_ylabel("bits on the class factors")
    ax.set_title("a  bits go to what the views share", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax = axes[1]
    m = measured()
    for pol in T.RHO2:
        ax.plot(rates, [T.shares(pol, r)["eta"] for r in rates], color=COL[pol], lw=1.2, alpha=0.7)
        if m[pol]:
            ax.scatter([h for h, _ in m[pol]], [e for _, e in m[pol]], color=COL[pol], s=26, zorder=3, edgecolors=INK, linewidths=0.5)
    ax.set_xlabel("rate R (toy) / measured word entropy H (points), bits")
    ax.set_ylabel("exchange rate eta")
    ax.set_ylim(0, 1.05)
    ax.set_title("b  the toy does not reproduce the level", loc="left", fontsize=9)
    ax = axes[2]
    bs = np.arange(0, 7)
    cls = [T.shares("full", 7, tag_bits=float(b))["class"] for b in bs]
    eta0 = T.shares("full", 7)["eta"]
    ax.plot(bs, cls, color=BLUE, marker="o", ms=4, lw=1.3, label="toy")
    ax.plot(bs, [eta0 * (7 - b) for b in bs], color=MUTED, ls="--", lw=1.0, label="eta0 x (R - b)")
    ax.set_xlabel("bits of the planted shared tag (R = 7)")
    ax.set_ylabel("bits on the class factors")
    ax.set_title("c  bits are conserved", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    save(fig, "fig_toy")


if __name__ == "__main__":
    main()
