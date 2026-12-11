"""Figure of block F2 (the temperature-matched replication of block F1: SimCLR with a quantised projection at temperature 0.1, the game's score temperature), drawn from runs/*/readouts.json,
runs_core/<run>/backbone_probes.json and runs_core/view_shared_info.json through the run names and loaders of f2_gate.py (the cells that the gate judges) and f1_gate.py (the temperature-0.5 cells of block F1);
the game's channels are shown for comparison from the same kinds of files (runs/*, runs_core/bc5_verdict.json).  No number is typed in.

    python make_f2_figure.py [--root DIR]     ->  ../report/figs_core/fig_f2_profile.pdf (+ .png)

x = the channel of SimCLR's projection, in order of capacity.  Black = SimCLR at temperature 0.1 (block F2; dots = seeds, marker = seed mean), grey = SimCLR at temperature 0.5 (block F1), hollow squares = the game's
channel of the same capacity (temperature 0.1; seed means), where one exists.
(a) the drop of the Sender's (encoder's) linear probe from the full pipeline to crop-and-flip only, in points (rules F2d and F2e).
(b) the mean change (crop-only minus full) of the frozen backbone's linear-probe bits over the five colour attributes other than saturation, G5 (rules F2a, F2b, F2c).
(c) rho, the Spearman correlation over the nine attributes between the model-free change of shared bits and the change of the backbone's probe bits (descriptive).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import f1_gate as G1
import f2_gate as G2
import make_core_figures as M
import make_f1_figure as F1
from make_core_figures import INK, MUTED, save           # importing sets the shared style

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIAL = os.environ.get("FIG_PARTIAL") == "1"
CHS = ["7 bits", "32 bits", "128 bits", "continuous"]
IDX5 = [G2.ATTRS.index(a) for a in G2.COLOUR5]
LIGHT = "#a9a8a2"


def series(root, gate, dS):
    out = {"drop": {}, "g5": {}, "rho": {}}
    for ch in CHS:
        pf = [gate.probe(root, gate.name(ch, "full", s)) for s in gate.SEEDS]
        pc = [gate.probe(root, gate.name(ch, "crop", s)) for s in gate.SEEDS]
        out["drop"][ch] = [a - b for a, b in zip(pf, pc) if a is not None and b is not None]
        bf = [gate.bits(root, gate.name(ch, "full", s)) for s in gate.SEEDS]
        bc = [gate.bits(root, gate.name(ch, "crop", s)) for s in gate.SEEDS]
        d = [b - a for a, b in zip(bf, bc) if a is not None and b is not None]
        out["g5"][ch] = [float(np.mean(x[IDX5])) for x in d]
        out["rho"][ch] = [gate.spearman(dS, x) for x in d] if dS is not None else []
    return out


def collect(root):
    sv = M.jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    dS = None if sv is None else np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in G2.ATTRS])
    f1c = F1.collect(root)                                                                     # the game's values (and F1's drop) in the loaders of the F1 figure
    return {"t01": series(root, G2, dS), "t05": series(root, G1, dS), "game": f1c["game"]}


def panel(ax, key, d, ylabel, title, zero=False):
    xs = np.arange(len(CHS))
    for gate_key, col, dx, lab in (("t05", LIGHT, -0.12, "SimCLR, T = 0.5 (block F1)"), ("t01", INK, 0.0, "SimCLR, T = 0.1 (block F2)")):
        data = d[gate_key][key]
        means = []
        for i, ch in enumerate(CHS):
            vals = data[ch]
            means.append(np.mean(vals) if vals else np.nan)
            ax.scatter([i + dx] * len(vals), vals, s=9, color=col, alpha=0.55, linewidths=0, zorder=3)
        ax.plot(xs + dx, means, color=col, lw=1.1, marker="o", ms=5, zorder=2, label=lab)
    game = d["game"].get({"g5": "colour", "drop": "drop", "rho": "rho"}[key], {})
    gx = [i + 0.2 for i, ch in enumerate(CHS) if game.get(ch)]
    gy = [float(np.mean(game[ch])) for ch in CHS if game.get(ch)]
    if gx:
        ax.plot(gx, gy, ls="", marker="s", ms=5, mfc="white", mec=MUTED, label="game (T = 0.1, same capacity)", zorder=4)
    if zero:
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(CHS, fontsize=7)
    ax.set_xlim(-0.5, len(CHS) - 0.4)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_title(title, loc="left", fontsize=8)


def build(root, name="fig_f2_profile"):
    v = G2.decide(root)
    if not PARTIAL and any(v[k]["status"] == "INCOMPLETE" for k in ("F2a", "F2b", "F2c", "F2d", "F2e")):
        print("block F2: runs, backbone probes or the model-free file missing under %s: figure not written (FIG_PARTIAL=1 for an interim look)" % root)
        return None
    d = collect(root)
    if not any(d["t01"]["drop"][ch] or d["t01"]["g5"][ch] for ch in CHS):
        return None
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.0))
    panel(axs[0], "drop", d, "probe lost without colour jitter (points)", "(a) Sender probe: full minus crop-only")
    panel(axs[1], "g5", d, "change of probe bits (crop-only minus full)", "(b) the 5 colour attributes other than saturation", zero=True)
    panel(axs[2], "rho", d, "Spearman rho over nine attributes", "(c) rank agreement with the model-free change", zero=True)
    axs[0].legend(fontsize=6.5, loc="upper right", frameon=False)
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
