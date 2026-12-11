"""Charts for the Beamer talk, in the Illinois brand colours and the deck's fonts (Source Sans Pro).

   python3 make_beamer_figs.py        (from talk/beamer)   ->  figs/fig_*.pdf and figs/numbers_used.json

Every number on a chart comes from ../../game/runs/analysis/results.csv (written by ../../game/analysis.py) or from the paper
(Dessi, Kharitonov and Baroni 2021, Table 3), which is typed in below.  The same numbers are written to figs/numbers_used.json
so that the text of the slides can be checked against them (check_numbers.py).
"""
import csv
import glob
import json
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
RESULTS = os.path.join(HERE, "..", "..", "game", "runs", "analysis", "results.csv")
TEXMF = "/usr/local/texlive/2019/texmf-dist/fonts/opentype"

for pat in ("adobe/sourcesanspro/SourceSansPro-*.otf", "*/montserrat/Montserrat-SemiBold.otf", "*/montserrat/Montserrat-Bold.otf"):
    for f in glob.glob(os.path.join(TEXMF, pat)):
        fm.fontManager.addfont(f)

BLUE, ORANGE, STORM, STORM_B, STORM_C = "#13294B", "#FF5F05", "#707372", "#8E9090", "#C6C7C6"
INDUSTRIAL, ARCHES = "#1D58A7", "#009FD4"
plt.rcParams.update({
    "font.family": "Source Sans Pro", "font.size": 8.5, "pdf.fonttype": 3, "svg.fonttype": "none",
    "axes.edgecolor": STORM_B, "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000",
    "text.color": "#000000", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Source Sans Pro", "mathtext.it": "Source Sans Pro:italic", "mathtext.bf": "Source Sans Pro:bold",
})
CM = 1 / 2.54
USED = {}


def load():
    with open(RESULTS, newline="") as f:
        return list(csv.DictReader(f))


def sel(rows, kind, **kw):
    return [r for r in rows if r["kind"] == kind and all(str(r[k]) == str(v) for k, v in kw.items())]


def lin(r):
    return 100 * float(r["sender_linear"])


def mean(rs):
    return st.mean(lin(r) for r in rs)


def used_bits(r):
    """Bits the message really carries on the test images: log2 of the effective vocabulary for one symbol (50,000 training
    images for the large vocabularies), the sum of the bit or symbol entropies otherwise (bitstats.py)."""
    for key in ("syms_sum_entropy_bits", "bits_sum_bit_entropy"):
        if r.get(key, "") != "":
            return float(r[key])
    if r["kind"] in ("V", "bigV", "bal"):
        path = os.path.join(HERE, "..", "..", "game", "runs", r["run"], "symbol_entropy.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)["train"]["entropy_bits"]
        if r.get("exp_H", "") != "":
            return math.log2(float(r["exp_H"]))
    return None


def ref_lines(ax, floor, cont, xlim, label=True, right_label=True):
    ax.axhline(floor, color=STORM, ls=(0, (1.2, 2.2)), lw=1.1, zorder=1)
    ax.axhline(cont, color=STORM, ls=(0, (4, 2.5)), lw=1.1, zorder=1)
    if label:
        ax.text(xlim[1], floor - 0.8, "untrained network  %.1f%%" % floor, color=STORM, ha="right", va="top", fontsize=8)
        ax.text(xlim[1], cont + 0.8, "continuous message  %.1f%%" % cont, color=STORM, ha="right", va="bottom", fontsize=8)


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name), transparent=False, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- the sweep over V
def fig_sweep(rows):
    floor, cont = mean(sel(rows, "floor")), mean(sel(rows, "cont"))
    vs = (4, 10, 32, 128, 512, 2048)
    fig, ax = plt.subplots(figsize=(9.6 * CM, 5.9 * CM), dpi=300)
    for v in vs:
        ys = [lin(r) for r in sel(rows, "V", V=v)]
        ax.plot([v] * len(ys), ys, "o", color=BLUE, alpha=0.28, ms=3.2, mew=0, zorder=2)
    ms = [mean(sel(rows, "V", V=v)) for v in vs]
    ax.plot(vs, ms, "-o", color=BLUE, lw=2.0, ms=5.2, zorder=3)
    ax.axvline(10, color=ORANGE, lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.text(10.6, 80.6, "10 classes", color=ORANGE, fontsize=8, va="top", fontweight="semibold")
    ax.annotate("%.1f%%" % ms[0], (4, ms[0]), xytext=(6, -3), textcoords="offset points", ha="left", va="top", color=BLUE, fontsize=8.5, fontweight="semibold")
    ax.annotate("%.1f%%" % ms[-1], (2048, ms[-1]), xytext=(0, -12), textcoords="offset points", ha="center", color=BLUE, fontsize=8.5, fontweight="semibold")
    ax.annotate("%.1f%%" % ms[3], (128, ms[3]), xytext=(2, -12), textcoords="offset points", ha="center", color=BLUE, fontsize=8, fontweight="semibold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(vs)
    ax.set_xticklabels([str(v) for v in vs])
    ax.minorticks_off()
    ax.set_xlim(3.2, 2800)
    ax.set_ylim(38, 82)
    ax.set_yticks([40, 50, 60, 70, 80])
    ax.set_yticklabels(["40%", "50%", "60%", "70%", "80%"])
    ref_lines(ax, floor, cont, (3.2, 2800))
    ax.set_xlabel("vocabulary size V  (the message is one word out of V)")
    ax.set_ylabel("linear probe of the Sender's backbone")
    ax.grid(axis="y", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_sweep.pdf")
    USED["sweep_means"] = dict(zip(map(str, vs), ms))
    USED["floor"], USED["cont"] = floor, cont
    USED["gap_closed_2048_pct"] = 100 * (ms[-1] - floor) / (cont - floor)
    USED["game_acc_test"] = {str(v): 100 * st.mean(float(r["test_acc"]) for r in sel(rows, "V", V=v)) for v in vs}


# ---------------------------------------------------------------------------------------------------- one word against k bits
def fig_bits(rows, full=False):
    """One axis for both formats: the size of the message in bits.  A word out of V is log2 V bits, k bits are k bits.
    V = 32, 128, 512, 2048 and k = 5, 7, 9, 11 have the same size, so those four pairs sit at the same x.
    The slide stops at 16 bits (full=False, fig_bits.pdf); the backup slide shows everything up to 128 bits (full=True, fig_bits_full.pdf)."""
    floor, cont = mean(sel(rows, "floor")), mean(sel(rows, "cont"))
    fig, ax = plt.subplots(figsize=(9.8 * CM, 6.0 * CM), dpi=300)
    vs = [v for v in (4, 10, 32, 128, 512, 2048) if sel(rows, "V", V=v)]
    word = [(math.log2(v), mean(sel(rows, "V", V=v))) for v in vs]
    big = [(math.log2(v), mean(sel(rows, "bigV", V=v))) for v in (8192, 65536) if sel(rows, "bigV", V=v)]
    ks_all = sorted({int(r["k"]) for r in sel(rows, "sigk")})
    ks = ks_all if full else [k for k in ks_all if k <= 16]
    bit = [(k, mean(sel(rows, "sigk", k=k))) for k in ks]
    xlim = (1.6, 190) if full else (1.6, 24)
    ax.plot([p[0] for p in bit], [p[1] for p in bit], "-D", color=ORANGE, lw=2.0, ms=4.4, zorder=3, label="k bits (each bit a yes/no)")
    ax.plot([p[0] for p in word], [p[1] for p in word], "-o", color=BLUE, lw=2.0, ms=5.0, zorder=4, label="one word out of V")
    if big:
        ax.plot([word[-1][0]] + [p[0] for p in big], [word[-1][1]] + [p[1] for p in big], ":", color=BLUE, lw=1.6, zorder=3)
        ax.plot([p[0] for p in big], [p[1] for p in big], "o", color="white", mec=BLUE, mew=1.6, ms=5.2, zorder=4, label="V = 8192 and 65,536")
    if full:
        ax.text(4.0, 77.6, "one word stalls\nnear 70%", color=BLUE, fontsize=8.5, fontweight="semibold", va="top", ha="left", linespacing=1.05)
        ax.text(20, 61.5, "bits keep rising,\nreach the continuous\nmessage at 32 to 64 bits", color=ORANGE, fontsize=8.5, fontweight="semibold",
                va="top", ha="left", linespacing=1.05)
        leg = dict(loc="lower right", bbox_to_anchor=(1.0, 0.08))
        note_xy = (15.0, 46.0)
    else:
        # the two ends at 16 bits, labelled with their values (the point of the slide)
        b16, w16 = dict(bit)[16], big[-1][1]
        ax.annotate("%.1f%%" % b16, (16, b16), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", color=ORANGE, fontsize=8.5, fontweight="semibold")
        ax.annotate("%.1f%%" % w16, (16, w16), xytext=(8, -1), textcoords="offset points", ha="left", va="center", color=BLUE, fontsize=8.5, fontweight="semibold")
        leg = dict(loc="upper left", bbox_to_anchor=(0.0, 0.88))
        note_xy = (12.8, 49.5)
    if big:
        ax.annotate("the Sender uses only about\n12 of these 16 bits", xy=(big[-1][0], big[-1][1] - 1.1), xytext=note_xy, ha="right", va="center",
                    fontsize=7.6, color=BLUE, linespacing=1.05, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, shrinkA=1, shrinkB=2, relpos=(1.0, 1.0)))
    ax.set_xscale("log", base=2)
    ticks = [2, 4, 8, 16, 32, 64, 128] if full else [2, 4, 8, 16]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(*xlim)
    ax.set_ylim(38, 82)
    ax.set_yticks([40, 50, 60, 70, 80])
    ax.set_yticklabels(["40%", "50%", "60%", "70%", "80%"])
    ref_lines(ax, floor, cont, xlim)
    ax.set_xlabel("message size in bits   (one word out of V: log$_2$V bits)")
    ax.set_ylabel("linear probe of the Sender's backbone")
    ax.grid(axis="y", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(ncol=1, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3, **leg)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_bits_full.pdf" if full else "fig_bits.pdf")
    if full:
        return
    USED["bits_symbol"] = word
    USED["bits_bigV"] = big
    USED["bits_k"] = dict(zip(map(str, ks_all), [(k, mean(sel(rows, "sigk", k=k))) for k in ks_all]))
    USED["bits_used_V65536"] = st.mean(used_bits(r) for r in sel(rows, "bigV", V=65536)) if sel(rows, "bigV", V=65536) else None
    # the four pairs of equal size (V = 32, 128, 512, 2048 against k = 5, 7, 9, 11) and the pair at 16 bits: word minus bits, in points
    pairs = {}
    for v, k in ((32, 5), (128, 7), (512, 9), (2048, 11)):
        w, b = mean(sel(rows, "V", V=v)), mean(sel(rows, "sigk", k=k))
        pairs["%d bits" % k] = {"word": w, "bits": b, "word_minus_bits": w - b}
    w16, b16 = mean(sel(rows, "bigV", V=65536)), mean(sel(rows, "sigk", k=16))
    pairs["16 bits"] = {"word": w16, "bits": b16, "word_minus_bits": w16 - b16,
                        "per_seed_word": [lin(r) for r in sel(rows, "bigV", V=65536)], "per_seed_bits": [lin(r) for r in sel(rows, "sigk", k=16)]}
    USED["bits_pairs"] = pairs
    # forcing the Sender to use more of its 65,536 words (balance weight 0.03, 0.1, 0.3; the default of the main runs is 0.01): the probe does not rise
    bal = {}
    for w in sorted({r["w"] for r in sel(rows, "bal", V=65536)}, key=float):
        rs = [r for r in sel(rows, "bal", V=65536) if r["w"] == w]
        bal[w] = {"probe": mean(rs), "n": len(rs)}
    USED["bal_V65536"] = bal
    USED["bal_V65536_default"] = mean(sel(rows, "bigV", V=65536))
    # one run each at 200 epochs (backup slide: 'More bits'): the word at 65,536 catches up with 16 bits
    e_word, e_bits = sel(rows, "e200", V=65536), sel(rows, "sigk_e200", k=16)
    if e_word and e_bits:
        USED["e200_16bit"] = {"word65536": lin(e_word[0]), "bits16": lin(e_bits[0])}


# ---------------------------------------------------------------------------------------------------- augmentation
def fig_aug(rows):
    floor = mean(sel(rows, "floor"))
    full_rows = {2: None}
    # seeds 0 and 1 of the main recipe against the two crop-only seeds (the same two initialisations)
    def pair(kind_full, kind_crop, **kw):
        full = [r for r in sel(rows, kind_full, **kw) if int(r["seed"]) in (0, 1)]
        crop = sel(rows, kind_crop, **kw)
        return mean(full), mean(crop)

    chans = [("V = 4", pair("V", "crop_V", V=4)), ("V = 128", pair("V", "crop_V", V=128)), ("V = 2048", pair("V", "crop_V", V=2048)),
             ("128 bits", pair("sigk", "crop_sigk", k=128)), ("continuous", pair("cont", "crop_cont"))]
    fig, ax = plt.subplots(figsize=(8.6 * CM, 5.8 * CM), dpi=300)
    xs = list(range(len(chans)))
    for x, (name, (f, c)) in zip(xs, chans):
        ax.plot([x, x], [c, f], color=STORM_B, lw=1.6, zorder=1)
        ax.annotate("", xy=(x, c + 0.6), xytext=(x, f - 0.6), arrowprops=dict(arrowstyle="-|>", color=STORM_B, lw=0, mutation_scale=7), zorder=1)
        ax.plot([x], [f], "o", color=BLUE, ms=6.2, zorder=3)
        ax.plot([x], [c], "o", color=ORANGE, ms=6.2, zorder=3)
        ax.text(x + 0.14, (f + c) / 2, ("%+.0f" % (c - f)).replace("-", "\u2212"), color=ORANGE, fontsize=8.5, fontweight="semibold", va="center", ha="left")
    ax.axhline(floor, color=STORM, ls=(0, (1.2, 2.2)), lw=1.1, zorder=0)
    ax.text(len(chans) - 0.45, floor - 0.7, "untrained network %.1f%%" % floor, color=STORM, fontsize=8, ha="right", va="top")
    ax.plot([], [], "o", color=BLUE, ms=5, label="full augmentation")
    ax.plot([], [], "o", color=ORANGE, ms=5, label="crop + flip only")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), handletextpad=0.2, borderaxespad=0.0, labelspacing=0.25)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for n, _ in chans])
    ax.set_xlim(-0.5, len(chans) - 0.4)
    ax.set_ylim(24, 84)
    ax.set_yticks([30, 40, 50, 60, 70, 80])
    ax.set_yticklabels(["30%", "40%", "50%", "60%", "70%", "80%"])
    ax.set_ylabel("linear probe of the Sender's backbone")
    ax.grid(axis="y", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_aug.pdf")
    USED["aug"] = {n: {"full": f, "crop": c, "diff": c - f} for n, (f, c) in chans}


# ---------------------------------------------------------------------------------------------------- the collision ceiling
def ceiling(V, N=128):
    return 100 * (1 - (1 - 1 / V) ** N) * V / N


def fig_ceiling():
    fig, ax = plt.subplots(figsize=(8.8 * CM, 5.5 * CM), dpi=300)
    xs = [2 ** (i / 20) for i in range(20, 20 * 12 + 1)]
    ax.axvspan(2, 128, color=ORANGE, alpha=0.10, lw=0)
    ax.axvspan(512, 4096, color=BLUE, alpha=0.08, lw=0)                      # the vocabularies the paper tried: 512 to 4096
    ax.text(1448, 12, "the paper:\n512 to 4,096", color=BLUE, ha="center", va="center", fontsize=8.5, fontweight="semibold", linespacing=1.05)
    ax.plot(xs, [ceiling(v) for v in xs], color=BLUE, lw=2.0, zorder=3)
    pts = [4, 10, 32, 128, 512, 2048]
    ax.plot(pts, [ceiling(v) for v in pts], "o", color=BLUE, ms=4.6, zorder=4)
    ax.axvline(128, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
    ax.text(110, 98, "V < N", color=ORANGE, ha="right", va="top", fontsize=9, fontweight="semibold")
    ax.text(150, 98, "V > N", color=STORM, ha="left", va="top", fontsize=9, fontweight="semibold")
    for v, dx, dy, ha in ((4, 6, 9, "left"), (32, 0, 10, "center"), (128, -6, 9, "right"), (2048, 0, -13, "center")):
        ax.annotate("%.0f%%" % ceiling(v) if v > 4 else "%.1f%%" % ceiling(v), (v, ceiling(v)), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, color=BLUE, fontsize=8.5, fontweight="semibold")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 16, 64, 256, 1024, 4096])
    ax.set_xticklabels(["4", "16", "64", "256", "1024", "4096"])
    ax.minorticks_off()
    ax.set_xlim(2, 4096)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("vocabulary size V   (N = 128 candidates)")
    ax.set_ylabel("best possible game accuracy")
    ax.grid(axis="y", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_ceiling.pdf")
    USED["ceiling"] = {str(v): ceiling(v) for v in pts}


# ---------------------------------------------------------------------------------------------------- the paper's Table 3
PAPER = {  # Dessi, Kharitonov and Baroni 2021, Table 3: linear evaluation of the CNN (top-1; mAP for VOC07)
    "ImageNet": (76.5, 60.6, 59.0), "Places205": (53.2, 49.0, 47.9), "iNaturalist18": (46.7, 31.8, 30.8), "VOC07 (mAP)": (87.5, 78.7, 77.0)}
# the other numbers of the paper that the talk uses (typed from the paper; check_numbers.py compares the slides with this dictionary)
PAPER_NUMBERS = {
    "game_acc_val": 81.5, "game_acc_ood": 72.0, "chance": 0.8, "symbols_used_val": 2042,                    # Tables 1 and 2 (+aug, separate nets)
    "nmi": {"SimCLR, argmax of a layer": 0.49, "SimCLR, k-means (2,048 clusters)": 0.59, "game Sender: its word": 0.58},      # Table 2, ILSVRC val
    "noise": {"no augmentation, separate networks": 43.4, "no augmentation, shared network": 84.7, "with augmentation": 0.8},  # Table 1, noise images
    "noaug_game_acc_val": (91.2, 92.8),                                                                     # Table 1, trained without augmentation
    "vocab": {512: (68.8, 62.9), 1024: (76.3, 66.3), 2048: (81.5, 72.0), 3072: (81.5, 70.6), 4096: (77.7, 66.7)},     # appendix A.6: ILSVRC val, unseen categories
    "distractors": {1: (7.3, 7.4), 31: (63.2, 57.4), 63: (76.1, 66.0), 127: (81.5, 72.0)},                  # appendix A.5
}


def fig_game_acc():
    """How well does the game work?  (the paper's Tables 1 and 2: 128 candidates, the model of the paper)"""
    d = PAPER_NUMBERS
    names = ["ImageNet validation photos", "new categories, never seen", "chance (1 in 128)"]
    vals = [d["game_acc_val"], d["game_acc_ood"], d["chance"]]
    cols = (ORANGE, BLUE, STORM_B)
    fig, ax = plt.subplots(figsize=(7.6 * CM, 3.5 * CM), dpi=300)
    ys = [2, 1, 0]
    ax.barh(ys, vals, height=0.6, color=cols, zorder=3)
    for y, v, c in zip(ys, vals, cols):
        ax.text(v + 1.5, y, "%.1f%%" % v, va="center", ha="left", fontsize=9, fontweight="semibold", color=c if c != STORM_B else "#000000")
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("game accuracy")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_game_acc.pdf")


def fig_noise():
    """The noise test: game accuracy on random-noise images (the paper's Table 1; the model of the paper, trained with and without augmentation)."""
    d = PAPER_NUMBERS["noise"]
    names = ["without\naugmentation", "with\naugmentation"]
    vals = [d["no augmentation, separate networks"], d["with augmentation"]]
    fig, ax = plt.subplots(figsize=(7.6 * CM, 3.1 * CM), dpi=300)
    ys = [1, 0]
    cols = (ORANGE, BLUE)
    ax.barh(ys, vals, height=0.58, color=cols, zorder=3)
    ax.text(vals[0] + 1.5, ys[0], "%.1f%%" % vals[0], va="center", ha="left", fontsize=9, fontweight="semibold", color=ORANGE)
    ax.text(vals[1] + 1.5, ys[1], "%.1f%%  (chance)" % vals[1], va="center", ha="left", fontsize=9, fontweight="semibold", color=BLUE)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, linespacing=1.0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("accuracy on random-noise images")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_noise.pdf")


def collect_gradient_numbers(rows):
    """The numbers of the backup slide 'The gradient estimator matters too' (means over the seeds that exist) and of 'Three explanations'."""
    g = {}
    for kind in ("quantk", "clipk", "sigk"):
        for k in (3, 9, 128):
            rs = sel(rows, kind, k=k)
            if rs:
                g["%s_k%d" % (kind, k)] = mean(rs)
                g["%s_k%d_n" % (kind, k)] = len(rs)
    c3 = [r for r in sel(rows, "contk") if r["k"] == "3"]
    v4 = [r for r in sel(rows, "V", V=4) if int(r["seed"]) in (0, 1)]
    g["contk3_mean"], g["V4_seeds01_mean"] = mean(c3), mean(v4)
    USED["gradient_slide"] = g


def fig_ablate():
    """The paper's own ablations (appendix A.5 and A.6): game accuracy against the vocabulary size and the number of distractors."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.0 * CM, 5.2 * CM), dpi=300, gridspec_kw={"width_ratios": [5, 4]})
    vocab = PAPER_NUMBERS["vocab"]
    xs = list(range(len(vocab)))
    for j, (lab, col) in enumerate((("ImageNet validation images", BLUE), ("new categories, never seen", ORANGE))):
        ys = [v[j] for v in vocab.values()]
        a.plot(xs, ys, "-o", color=col, lw=2.0, ms=5, label=lab)
        for x, y in zip(xs, ys):
            a.annotate("%.1f" % y, (x, y), xytext=(0, 6 if j == 0 else -12), textcoords="offset points", ha="center", fontsize=7.5, color=col)
    a.set_xticks(xs)
    a.set_xticklabels(["512", "1,024", "2,048", "3,072", "4,096"])
    a.set_xlim(-0.4, len(vocab) - 0.6)
    a.set_ylim(50, 90)
    a.set_xlabel("vocabulary size |V|  (128 candidates)")
    a.set_ylabel("game accuracy (%)")
    a.legend(loc="lower right", handlelength=1.2, borderaxespad=0.2)
    distr = PAPER_NUMBERS["distractors"]
    xs = list(range(len(distr)))
    for j, col in enumerate((BLUE, ORANGE)):
        ys = [v[j] for v in distr.values()]
        b.plot(xs, ys, "-o", color=col, lw=2.0, ms=5)
        for x, y in zip(xs, ys):
            b.annotate("%.1f" % y, (x, y), xytext=(0, 6 if j == 0 else -12), textcoords="offset points", ha="center", fontsize=7.5, color=col)
    b.set_xticks(xs)
    b.set_xticklabels([str(k) for k in distr])
    b.set_xlim(-0.4, len(distr) - 0.6)
    b.set_ylim(-5, 92)
    b.set_xlabel("distractors in training")
    for ax in (a, b):
        ax.grid(axis="y", color=STORM_C, lw=0.5, alpha=0.7)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    save(fig, "fig_ablate.pdf")


def fig_paper():
    fig, ax = plt.subplots(figsize=(9.0 * CM, 5.6 * CM), dpi=300)
    names = list(PAPER)
    w = 0.26
    cols = (STORM_B, BLUE, ORANGE)
    labs = ("supervised (labels)", "SimCLR", "game Sender")
    for j in range(3):
        xs = [i + (j - 1) * w for i in range(len(names))]
        vals = [PAPER[n][j] for n in names]
        bars = ax.bar(xs, vals, width=w * 0.94, color=cols[j], label=labs[j], zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.2, "%.1f" % v if j else "%.1f" % v, ha="center", va="bottom", fontsize=6.4, color="#000000" if j != 2 else ORANGE,
                    fontweight="semibold" if j == 2 else "normal")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_ylabel("linear probe accuracy (%)")
    ax.grid(axis="y", color=STORM_C, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), handlelength=0.9, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_paper.pdf")


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    data = load()
    fig_sweep(data)
    fig_bits(data)
    fig_bits(data, full=True)
    fig_aug(data)
    fig_ceiling()
    fig_paper()
    fig_game_acc()
    fig_noise()
    fig_ablate()
    collect_gradient_numbers(data)
    USED["paper_table3"] = {k: list(v) for k, v in PAPER.items()}
    USED["paper"] = {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in PAPER_NUMBERS.items()}
    with open(os.path.join(FIGS, "numbers_used.json"), "w") as f:
        json.dump(USED, f, indent=1, default=float)
    print("wrote", sorted(os.path.basename(p) for p in glob.glob(os.path.join(FIGS, "fig_*.pdf"))))
