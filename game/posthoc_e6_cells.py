"""POST HOC (exploratory, written after the E6 gate was applied; no rule of block E6 depends on it): the cells behind the verdict of block E6, read from runs_synth/syn6_*/eval.json
through the loaders of synth6_gate.py.

    python posthoc_e6_cells.py [--root DIR] > runs_core/posthoc_e6_cells.txt

1. B per world, channel and seed, with the untrained backbone's probe bits (dynamics step 0, the floor) for the same seed.
2. The interaction per seed at V = 4, 8, 16, 64 (the gate gives only means and intervals).
3. The word's shares phi per seed (class factor in U and S; colour in S) next to the theory's optimal code (synth_theory_predictions_w6.json, information only).
4. Spearman(phi_shape, B) pooled (the registered EI5), within U and within S.
5. The negative control at contrast 1: the four cells behind the interaction.
Nothing here is a test; the point is to see what the verdict summarises.
"""
import argparse
import json
import os

import numpy as np

import synth6_gate as G
from exchange_analysis import spearman

HERE = os.path.dirname(os.path.abspath(__file__))


def floor_bits(r):
    d = r.get("dynamics") or []
    for e in d:
        if e.get("step") == 0:
            return e["sender"]["shape"]
    return float("nan")


def fmt(x, nd=2):
    return " ".join(("%*.*f" % (5, nd, v)) for v in x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    root = p.parse_args().root
    th = json.load(open(os.path.join(root, "runs_core", "synth_theory_predictions_w6.json")))["conditions"]
    print("POST HOC reading of the cells of block E6 (seeds 20-24; the five numbers of a row are the five seeds in order)")
    print("B = the Sender backbone's linear-probe bits about the class factor (at most 2.585); floor = the same for the untrained backbone of the same seed (dynamics step 0)\n")
    for c in (G.C_MAIN, G.C_CTRL):
        print("== background contrast %g" % c)
        chans = [4, 8, 16, 64, "cont"] if c == G.C_MAIN else [8, "cont"]
        for ch in chans:
            cells = G.cells(root, ch, c)
            for w in ("u", "s"):
                rs = cells[w]
                if not rs:
                    continue
                b = [G.bits(r) for r in rs]
                f = [floor_bits(r) for r in rs]
                print("  %s %-5s B   %s   mean %.2f   | floor %s   mean %.2f" % (w.upper(), "V%d" % ch if ch != "cont" else "cont", fmt(b), np.mean(b), fmt(f), np.mean(f)))
        print()
    print("== the interaction per seed, c = 0.05 (bit; [B(U) - B(S)] at the channel minus the same at the continuous channel)")
    for V in G.VS:
        I = G.interaction(root, V, G.C_MAIN)
        if I is not None:
            m, lo, hi = G.ci(I)
            print("  V%-3d  per seed %s   mean %.2f   95%% t interval [%.2f, %.2f]   min %.2f   max %.2f" % (V, fmt(I), m, lo, hi, min(I), max(I)))
    for V in (8,):
        I = G.interaction(root, V, G.C_CTRL)
        if I is not None:
            m, lo, hi = G.ci(I)
            print("  V%-3d c=1 (negative control) per seed %s   mean %.2f   95%% t interval [%.2f, %.2f]" % (V, fmt(I), m, lo, hi))
    print("\n== what the word identifies (phi = share of the factor's entropy identified by the word), c = 0.05, with the theory's optimal code (information only)")
    for V in G.VS:
        cells = G.cells(root, V, G.C_MAIN)
        pu = [r["word"]["mi_frac"]["shape"] for r in cells["u"]]
        ps = [r["word"]["mi_frac"]["shape"] for r in cells["s"]]
        pc = [r["word"]["mi_frac"]["colour"] for r in cells["s"]]
        tu = th["w5_class_only"]["per_V"][str(V)]["phi"]["shape"]
        ts = th["w6_colour_shared"]["per_V"][str(V)]["phi"]
        print("  V%-3d  class factor in U %s  mean %.2f (theory %.2f) | class factor in S %s  mean %.2f (theory %.2f) | colour in S %s  mean %.2f (theory %.2f)"
              % (V, fmt(pu), np.mean(pu), tu, fmt(ps), np.mean(ps), ts["shape"], fmt(pc), np.mean(pc), ts["colour"]))
    print("\n== Spearman(phi_shape, B) over the discrete runs at c = 0.05")
    rows = {"u": [], "s": []}
    for V in G.VS:
        cells = G.cells(root, V, G.C_MAIN)
        for w in ("u", "s"):
            for r in cells[w]:
                rows[w].append((r["word"]["mi_frac"]["shape"], G.bits(r)))
    for lab, rr in (("pooled (the registered EI5)", rows["u"] + rows["s"]), ("within U", rows["u"]), ("within S", rows["s"])):
        if len(rr) >= 3:
            a = np.array(rr)
            print("  %-28s n = %2d   Spearman %.2f" % (lab, len(rr), spearman(a[:, 0], a[:, 1])))
    print("  (within U the backbone is at the ceiling in nearly every run, so the ranks there carry little information)")
    print("\n== the cells of the negative control (c = 1, V = 8): what the word takes and what the backbone keeps")
    cells = G.cells(root, 8, G.C_CTRL)
    for w in ("u", "s"):
        rs = cells[w]
        if rs:
            for f in ("shape", "colour", "bg"):
                v = [r["word"]["mi_frac"][f] for r in rs]
                print("  %s  phi_%-6s %s  mean %.2f" % (w.upper(), f, fmt(v), np.mean(v)))
            b = [G.bits(r) for r in rs]
            print("  %s  B (class)     %s  mean %.2f" % (w.upper(), fmt(b), np.mean(b)))


if __name__ == "__main__":
    main()
