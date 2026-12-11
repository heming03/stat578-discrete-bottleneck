"""Figure of the planted-tag experiment (blocks F and T), drawn only from runs_core/*/tag.json, runs/*/readouts.json and the no-tag cells.
    python make_tag_figures.py     ->  ../report/figs_core/fig_tag.pdf (+ .png)
Panel a: where the word's entropy goes at V = 128 (class bits, tag bits, the rest) against the tag's bits; panel b: the Sender probe against the tag's bits for
V = 128, V = 2048 and the continuous channel (filled = seeds 2-3 of block T, open = seeds 0-1 of block F, which formally did not count); panel c: the budget
model, I_class predicted by eta0 x (H - I_tag) against observed, every run.  Blue = full augmentation, orange = crop-only (colour follows the augmentation).

    fig_tag_crop (blocks T and T9; written only when every crop-only cell b = 2, 4, 6 has its two runs): the same planted shared tag of b bits under full augmentation (blue) and under crop-only
    augmentation (orange), V = 128: a, bits of the word about the tag (the dotted diagonal is b, all the tag); b, how far the Sender backbone's linear probe of the tag is above chance (points);
    c, bits of the word about the class (b = 0 is the no-tag cell of each policy).  Dots = runs, lines = cell means."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from make_core_figures import BLUE, GRID, INK, MUTED, ORANGE, save

HERE = os.path.dirname(os.path.abspath(__file__))
CORE, RUNS = os.path.join(HERE, "runs_core"), os.path.join(HERE, "runs")
GREY, LIGHT = "#8a8984", "#d9d8d3"


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def probe(name):
    r = jload(os.path.join(RUNS, name, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def tagrun(prefix, b, chan, seed, shared=True):
    name = "tag%s%d%s_%s_s%d" % (prefix, b, "" if shared else "u", chan, seed)
    t = jload(os.path.join(CORE, name, "tag.json"))
    p = probe(name)
    return None if t is None or p is None else dict(t, probe=p, name=name, seed=seed)


def base(chan, seeds=range(5)):
    out = []
    for s in seeds:
        n = "%s_s%d" % (chan, s)
        p, a = probe(n), jload(os.path.join(CORE, n, "attributes.json"))
        w = a.get("word_info") if a else None
        out.append({"probe": p, "H_word": w["H_word"] if w else None, "I_class": w["class"] if w else None, "seed": s, "I_tag": 0.0})
    return [o for o in out if o["probe"] is not None]


def m(runs, key):
    v = [r[key] for r in runs if r.get(key) is not None]
    return float(np.mean(v)) if v else np.nan


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
    # a: allocation at V = 128
    ax = axes[0]
    bs = [0, 2, 4, 6]
    cells = {0: base("V128")}
    for b in bs[1:]:
        cells[b] = [r for s in range(4) for r in [tagrun("", b, "V128", s)] if r]
    for i, b in enumerate(bs):
        c = cells[b]
        H, It, Ic = m(c, "H_word"), m(c, "I_tag"), m(c, "I_class")
        ax.bar(i, Ic, color=BLUE, width=0.62, zorder=2, label="class bits" if i == 0 else None)
        ax.bar(i, It, bottom=Ic, color=GREY, width=0.62, zorder=2, label="tag bits" if i == 0 else None)
        ax.bar(i, max(H - It - Ic, 0), bottom=Ic + It, color=LIGHT, width=0.62, zorder=2, label="the rest" if i == 0 else None)
        ax.text(i, H + 0.12, "H=%.1f" % H, ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["no tag", "2 bits", "4 bits", "6 bits"])
    ax.set_ylabel("bits of the word (V = 128)")
    ax.set_ylim(0, 6.4)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=7.5, ncol=1)
    ax.set_title("a  where the word's bits go", loc="left", fontsize=9)
    # b: probe against tag bits
    ax = axes[1]
    styles = {"V128": ("o", "-", "V = 128"), "V2048": ("s", "--", "V = 2048"), "cont": ("^", ":", "continuous")}
    for chan, (mk, ls, lab) in styles.items():
        b0 = base(chan)
        pts = {0: [b0]}
        for b in (2, 4, 6):
            for conf, seeds in ((False, (0, 1)), (True, (2, 3))):
                rs = [r for s in seeds for r in [tagrun("", b, chan, s)] if r]
                if rs:
                    pts.setdefault(b, []).append((conf, rs))
        xs, ys = [0], [m(b0, "probe")]
        for b in (2, 4, 6):
            allr = [r for conf, rs in pts.get(b, []) for r in rs]
            if allr:
                xs.append(b)
                ys.append(m(allr, "probe"))
        ax.plot(xs, ys, color=BLUE, ls=ls, lw=1.2, zorder=2)
        ax.scatter(xs[:1], ys[:1], marker=mk, s=34, color=BLUE, zorder=3, label=lab)
        for b in (2, 4, 6):
            for conf, rs in pts.get(b, []):
                ax.scatter([b] * len(rs), [r["probe"] for r in rs], marker=mk, s=30, facecolors=BLUE if conf else "none", edgecolors=BLUE, zorder=3, linewidths=1.0)
        if len(xs) > 1:
            ax.text(xs[-1] + 0.15, ys[-1] + (3.0 if chan == "V2048" else 0.0), lab, fontsize=7.5, color=MUTED, va="center")
    un = [r for s in range(4) for r in [tagrun("", 4, "V128", s, shared=False)] if r]
    if un:
        ax.scatter([4] * len(un), [r["probe"] for r in un], marker="x", s=36, color=INK, zorder=4, label="unshared tag (placebo)")
    floor = [probe("floor_s%d" % s) for s in range(5)]
    floor = [f for f in floor if f is not None]
    if floor:
        ax.axhline(np.mean(floor), color=MUTED, lw=0.8, ls="--")
        ax.text(0.05, np.mean(floor) + 1.0, "untrained %.1f" % np.mean(floor), fontsize=7, color=MUTED)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlim(-0.4, 7.6)
    ax.set_xlabel("bits of the planted shared tag")
    ax.set_ylabel("Sender linear probe, CIFAR-10 (%)")
    ax.set_title("b  what the tag does to the backbone", loc="left", fontsize=9)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    # c: budget model
    ax = axes[2]
    eta0 = {"V128": m(base("V128"), "I_class") / m(base("V128"), "H_word"), "V2048": m(base("V2048"), "I_class") / m(base("V2048"), "H_word")}
    lim = 1.1
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.9)
    for chan, mk in (("V128", "o"), ("V2048", "s")):
        for b in (2, 4, 6):
            for conf, seeds in ((False, (0, 1)), (True, (2, 3))):
                for s in seeds:
                    r = tagrun("", b, chan, s)
                    if r and r.get("I_class") is not None:
                        pred = eta0[chan] * (r["H_word"] - r["I_tag"])
                        ax.scatter([pred], [r["I_class"]], marker=mk, s=30, facecolors=BLUE if conf else "none", edgecolors=BLUE, linewidths=1.0, zorder=3)
    for s in range(2):
        r = tagrun("c", 2, "V128", s)
        if r:
            c0 = base("crop_V128")
            e = m(c0, "I_class") / m(c0, "H_word")
            ax.scatter([e * (r["H_word"] - r["I_tag"])], [r["I_class"]], marker="o", s=30, color=ORANGE, zorder=4)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("predicted: eta0 x (H - I_tag)  (bits)")
    ax.set_ylabel("observed class bits")
    ax.set_title("c  the budget model, no free parameter", loc="left", fontsize=9)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, label="V = 128"), plt.Line2D([], [], marker="s", ls="", mfc="none", mec=BLUE, label="V = 2048"),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="crop-only, V = 128")]
    ax.legend(handles=h, loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig_tag")


def fig_tag_crop():
    full = {b: [r for s in range(4) for r in [tagrun("", b, "V128", s)] if r] for b in (2, 4, 6)}
    crop = {b: [r for s in range(2) for r in [tagrun("c", b, "V128", s)] if r] for b in (2, 4, 6)}
    if any(len(crop[b]) < 2 for b in crop) or any(len(full[b]) < 2 for b in full):
        print("fig_tag_crop: the crop-only cells b = 2, 4, 6 do not all have two runs under %s: figure not written" % CORE)
        return
    nofull, nocrop = base("V128"), base("crop_V128")
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2))
    bs = (2, 4, 6)
    for pol, cells, col, lab in (("full", full, BLUE, "full augmentation"), ("crop", crop, ORANGE, "crop-only")):
        ax = axes[0]
        ax.scatter([b for b in bs for r in cells[b]], [r["I_tag"] for b in bs for r in cells[b]], s=14, color=col, alpha=0.6, linewidths=0, zorder=3)
        ax.plot(bs, [m(cells[b], "I_tag") for b in bs], color=col, lw=1.3, marker="o", ms=4, zorder=4, label=lab)
        ax = axes[1]
        ax.scatter([b for b in bs for r in cells[b]], [100 * (r["tag_probe_sender"] - r["tag_chance"]) for b in bs for r in cells[b]], s=14, color=col, alpha=0.6, linewidths=0, zorder=3)
        ax.plot(bs, [100 * (m(cells[b], "tag_probe_sender") - m(cells[b], "tag_chance")) for b in bs], color=col, lw=1.3, marker="o", ms=4, zorder=4)
        ax = axes[2]
        no = nofull if pol == "full" else nocrop
        xs = [0] + list(bs)
        ax.scatter([0] * len(no) + [b for b in bs for r in cells[b]], [r["I_class"] for r in no] + [r["I_class"] for b in bs for r in cells[b]], s=14, color=col, alpha=0.6, linewidths=0, zorder=3)
        ax.plot(xs, [m(no, "I_class")] + [m(cells[b], "I_class") for b in bs], color=col, lw=1.3, marker="o", ms=4, zorder=4)
    axes[0].plot([0, 6.4], [0, 6.4], color=MUTED, ls=":", lw=1.0, zorder=1)
    axes[0].text(5.4, 5.5, "b bits = all of the tag", fontsize=7, color=MUTED, ha="right", va="bottom")
    axes[0].set_ylabel("bits of the word about the tag")
    axes[0].set_title("a  bits of the word about the tag", loc="left", fontsize=8.5)
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    axes[1].axhline(0, color=MUTED, lw=0.9)
    axes[1].set_ylabel("tag probe above chance (points)")
    axes[1].set_title("b  the backbone's probe of the tag", loc="left", fontsize=8.5)
    axes[2].set_ylabel("bits of the word about the class")
    axes[2].set_title("c  bits of the word about the class", loc="left", fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("bits of the planted shared tag")
        ax.set_xticks([0, 2, 4, 6] if ax is axes[2] else list(bs))
        ax.set_xlim(-0.4, 6.6)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.3, 6.6)
    fig.tight_layout()
    save(fig, "fig_tag_crop")


if __name__ == "__main__":
    main()
    fig_tag_crop()
