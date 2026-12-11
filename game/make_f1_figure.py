"""Figure of blocks H and F1 (SimCLR with a quantised projection: 7 bits = block H; 32 and 128 bits = block F1; continuous = the SimCLR reference), drawn from runs/*/readouts.json,
runs_core/<run>/backbone_probes.json and runs_core/view_shared_info.json through the run names and loaders of f1_gate.py (the cells that the gate judges); the game's channels are shown for comparison
from the same kinds of files (runs/*, runs_core/bc_verdict.json).  No number is typed in.

    python make_f1_figure.py [--root DIR]     ->  ../report/figs_core/fig_simclr_quant.pdf (+ .png)

x = the channel of SimCLR's projection, in order of capacity.  Black = quantised SimCLR (dots = seeds, marker = seed mean); grey hollow squares = the game's channel of the same capacity (seed means), where one exists.
(a) the drop of the Sender's (encoder's) linear probe from the full pipeline to crop-and-flip only, in points; the tick labels give the interaction I_S = drop(k) - drop(continuous) of rule F1a.
(b) the mean change (crop-only minus full) of the frozen backbone's linear-probe bits over the five colour attributes other than saturation (the registered rule F1b uses the six-attribute colour group, which includes
saturation and whose large gain hides this change; the five-attribute mean is the post hoc statistic G5 of block F2, `posthoc_f1_changes.py`).
(c) rho, the Spearman correlation over the nine attributes between the model-free change of shared bits and the change of the backbone's probe bits (rule F1c).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import f1_gate as G
import make_core_figures as M
from make_core_figures import INK, MUTED, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
CHS = ["7 bits", "32 bits", "128 bits", "continuous"]
GAME_BASE = {"7 bits": "sigk7", "128 bits": "sigk128", "continuous": "cont"}            # the game's run names (runs/<base>_s<seed>, runs/crop_<base>_s<seed>)
COLOUR5 = [a for a in G.COLOUR if a != "saturation"]
COLOUR_IDX = [G.ATTRS.index(a) for a in COLOUR5]


def game_drop(root, base):
    out = []
    for s in range(5):
        f = M.jload(os.path.join(root, "runs", "%s_s%d" % (base, s), "readouts.json"))
        c = M.jload(os.path.join(root, "runs", "crop_%s_s%d" % (base, s), "readouts.json"))
        if f and c:
            out.append(100.0 * (f["sender"]["linear"]["acc"] - c["sender"]["linear"]["acc"]))
    return out


def collect(root):
    sv = M.jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    dS = None if sv is None else np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in G.ATTRS])
    out = {"drop": {}, "colour": {}, "rho": {}}
    for ch in CHS:
        pf = [G.probe(root, G.name(ch, "full", s)) for s in G.SEEDS]
        pc = [G.probe(root, G.name(ch, "crop", s)) for s in G.SEEDS]
        out["drop"][ch] = [a - b for a, b in zip(pf, pc) if a is not None and b is not None]
        bf = [G.bits(root, G.name(ch, "full", s)) for s in G.SEEDS]
        bc = [G.bits(root, G.name(ch, "crop", s)) for s in G.SEEDS]
        d = [b - a for a, b in zip(bf, bc) if a is not None and b is not None]
        out["colour"][ch] = [float(np.mean(x[COLOUR_IDX])) for x in d]
        out["rho"][ch] = [G.spearman(dS, x) for x in d] if dS is not None else []
    game = {"drop": {ch: game_drop(root, b) for ch, b in GAME_BASE.items()}, "colour": {}, "rho": {}}
    bc = M.jload(os.path.join(root, "runs_core", "bc5_verdict.json")) or M.jload(os.path.join(root, "runs_core", "bc_verdict.json"))
    if bc and "channels" in bc:
        for ch in GAME_BASE:
            c = bc["channels"].get(ch)
            if c:
                game["colour"][ch] = [float(np.mean([c["delta_bits"][a] for a in COLOUR5]))]
                game["rho"][ch] = [c["rho"]]
    out["game"] = game
    return out


def panel(ax, data, game, ylabel, title, zero=False, xlabels=None):
    xs = np.arange(len(CHS))
    means = []
    for i, ch in enumerate(CHS):
        vals = data[ch]
        means.append(np.mean(vals) if vals else np.nan)
        ax.scatter([i] * len(vals), vals, s=9, color=INK, alpha=0.5, linewidths=0, zorder=3)
    ax.plot(xs, means, color=INK, lw=1.1, marker="o", ms=5, zorder=2, label="quantised SimCLR")
    gx = [i + 0.2 for i, ch in enumerate(CHS) if game.get(ch)]
    gy = [float(np.mean(game[ch])) for ch in CHS if game.get(ch)]
    if gx:
        ax.plot(gx, gy, ls="", marker="s", ms=5, mfc="white", mec=MUTED, label="game (same capacity)", zorder=4)
    if zero:
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels or CHS, fontsize=7)
    ax.set_xlim(-0.5, len(CHS) - 0.4)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_title(title, loc="left", fontsize=8)


def build(root, name="fig_simclr_quant"):
    v = G.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("F1a", "F1b", "F1c")):
        print("blocks H/F1: runs, backbone probes or the model-free file missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    d = collect(root)
    if not any(d["drop"][ch] or d["colour"][ch] for ch in CHS):
        return None
    cont = np.mean(d["drop"]["continuous"]) if d["drop"]["continuous"] else np.nan
    xl = ["%s\nI = %+.1f" % (ch, np.mean(d["drop"][ch]) - cont) if (ch != "continuous" and d["drop"][ch]) else ch for ch in CHS]
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.0))
    panel(axs[0], d["drop"], d["game"]["drop"], "probe lost without colour jitter (points)", "(a) Sender probe: full minus crop-only", xlabels=xl)
    panel(axs[1], d["colour"], d["game"]["colour"], "change of probe bits (crop-only minus full)", "(b) the 5 colour attributes other than saturation", zero=True)
    panel(axs[2], d["rho"], d["game"]["rho"], "Spearman rho over nine attributes", "(c) rank agreement with the model-free change", zero=True)
    axs[0].legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    save(fig, name)
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    a = p.parse_args()
    build(a.root)


if __name__ == "__main__":
    main()
