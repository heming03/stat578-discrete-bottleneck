"""Post hoc, exploratory (2026-11-26): in the narrow-word runs of blocks E7 and E7b, how does the class (the Sender backbone's linear-probe bits B) go with the number of symbols k that the final word actually uses
(the distinct entries of codes.npy over the 5,184 clean latent states), as opposed to the nominal vocabulary V?

    python posthoc_e7_usedk.py > runs_core/posthoc_e7_usedk.txt          (CPU, seconds; no GPU, no network)

A. Per world: the largest k of a run below the level of E7 (B < 1.29 bit) and the smallest k of a run above it; the single threshold on k that puts the fewest runs on the wrong side, and the same for a
   threshold on the nominal V (within a world k grows with V, so the two are close to collinear: a better threshold on k says little by itself).
B. Inside the cells (the same world and the same V, five seeds): the association of k and B across seeds, which the nominal vocabulary cannot produce.  Reported: the pooled within-cell slope and
   correlation (cell means removed), and the number of cells with both outcomes in which every run above the level uses at least as many symbols as every run below it.
The direction is not identified: a run that comes to read the class has more distinct things worth a symbol, so the class can raise k as easily as k can admit the class.  Block E10 intervenes on k.
"""
import json
import math
import os

import numpy as np

import synth7b_gate as G7b          # the extended grids of block E7b (importing it sets synth7_gate's grids)
import synth7_gate as G

HERE = os.path.dirname(os.path.abspath(__file__))
COMPETITORS = {"d0": "colour 8 (position redrawn)", "d1": "colour 8 (position eps .8)", "d2": "colour 8 (position eps .5)", "d3": "colour x position 72 (position eps .2)",
               "d4": "colour x position 72 (position copied)", "inv": "colour 8; size and background copied (hardly readable at init)"}


def runs(w):
    out = []
    for V in G.GRIDS[w]:
        for s in G.SEEDS:
            nm = G.name(w, "s", V, s)
            p = os.path.join(HERE, "runs_synth", nm)
            r = json.load(open(os.path.join(p, "eval.json")))
            k = int(np.unique(np.load(os.path.join(p, "codes.npy"))).size)
            out.append((V, s, k, float(r["sender"]["shape"]["bits"])))
    return out


def best_threshold(x, y):
    """The cut t on x (predict 'above' when x >= t) with the fewest errors against the labels y; returns (errors, smallest such t, largest such t)."""
    cands = sorted(set(x)) + [max(x) + 1]
    errs = [(sum((a >= t) != bool(b) for a, b in zip(x, y)), t) for t in cands]
    e = min(errs)[0]
    ts = [t for er, t in errs if er == e]
    lo = max([v for v in set(x) if v < min(ts)], default=0)
    idx = [cands.index(t) for t in ts]
    block = 1
    while block < len(idx) and idx[block] == idx[block - 1] + 1:
        block += 1
    extra = "" if block == len(ts) else " (also at %s)" % ",".join(str(t) for t in ts[block:])
    return e, lo, ts[block - 1], extra          # every cut in (lo, hi] gives the e errors; other optimal cuts are listed separately


def main():
    print("POST HOC, EXPLORATORY: class bits against the number of symbols used (blocks E7 + E7b, S cells; level %.2f bit; %d seeds per cell)\n" % (G.LEVEL, len(G.SEEDS)))
    allcells = {}
    print("A. Per world")
    for w in G.GRIDS:
        rr = runs(w)
        lab = [b >= G.LEVEL for _, _, _, b in rr]
        ks, Vs = [r[2] for r in rr], [r[0] for r in rr]
        below_k = [k for k, l in zip(ks, lab) if not l]
        above_k = [k for k, l in zip(ks, lab) if l]
        ek = best_threshold(ks, lab)
        ev = best_threshold(Vs, lab)
        print("  %-4s %-62s runs %3d, above the level %3d | k below: max %4d, k above: min %4d | best cut on k: %2d errors (any cut in (%d, %d]%s) | best cut on V: %2d errors (any cut in (%d, %d]%s)" % (
            w, COMPETITORS[w], len(rr), sum(lab), max(below_k) if below_k else -1, min(above_k) if above_k else -1, ek[0], ek[1], ek[2], ek[3], ev[0], ev[1], ev[2], ev[3]))
        for V in sorted(set(Vs)):
            allcells[(w, V)] = [(k, b) for v, _, k, b in rr if v == V]
    print("\n   cell means (k used, class bits B)")
    for w in G.GRIDS:
        print("   %-4s " % w + "  ".join("V%d: k %.0f B %.2f" % (V, np.mean([k for k, _ in c]), np.mean([b for _, b in c])) for (ww, V), c in allcells.items() if ww == w))
    print("\nB. Inside the cells (same world, same V; seeds differ)")
    for sel_name, sel in (("all cells", lambda key: True), ("all cells without inv", lambda key: key[0] != "inv")):
        dk, db = [], []
        for key, c in allcells.items():
            if not sel(key):
                continue
            k = np.array([x[0] for x in c], float)
            b = np.array([x[1] for x in c], float)
            dk.extend(k - k.mean())
            db.extend(b - b.mean())
        dk, db = np.array(dk), np.array(db)
        rel = []
        for key, c in allcells.items():          # the same in units of the cell's mean k, so that the large cells do not carry the correlation
            if not sel(key):
                continue
            k = np.array([x[0] for x in c], float)
            b = np.array([x[1] for x in c], float)
            rel.extend((k - k.mean()) / k.mean())
        rel = np.array(rel)
        print("  %-22s n %4d   within-cell corr(k, B) %+.2f   corr(k / cell mean - 1, B) %+.2f   slope of B per 10%% more symbols %+.3f bit" % (
            sel_name, dk.size, np.corrcoef(dk, db)[0, 1], np.corrcoef(rel, db)[0, 1], 0.1 * float(rel @ db) / float(rel @ rel)))
    both, ordered, listed = 0, 0, []
    for key, c in allcells.items():
        up = [k for k, b in c if b >= G.LEVEL]
        dn = [k for k, b in c if b < G.LEVEL]
        if up and dn:
            both += 1
            ok = min(up) >= max(dn)
            ordered += ok
            listed.append("%s V%d: above k %s, below k %s%s" % (key[0], key[1], sorted(up), sorted(dn), "" if ok else "  (not ordered)"))
    print("\n  cells with runs on both sides of the level: %d; ordered by k (every run above uses at least as many symbols as every run below): %d" % (both, ordered))
    for s in listed:
        print("    " + s)
    print("\nNot identified: whether more symbols admit the class or a class-reading run keeps more symbols alive (block E10 intervenes on k).")


if __name__ == "__main__":
    main()
