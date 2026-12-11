"""Post hoc reading of block E7b (exploratory; the rules of E7 on the extended grids of E7b: V = 4, 8 added for d0, d1, d2 and V = 4096, 8192 for inv; every number is computed from runs_synth/syn7_*/eval.json, none is typed in).

    python posthoc_e7b_edges.py > runs_core/posthoc_e7b_edges.txt          (no GPU, no network)

Why.  The gate of E7 refuted its prerequisite ER0 in the world d1 (the Sender backbone already reads 1.38 bit of the class at the smallest V) and made ER1-ER5 INCOMPLETE or VOID because the edge of d0 (two seeds), d1 (four seeds),
d2 (one seed) and inv (one seed) lies outside its grid: the lower end of the grid (V = 16) was too high for the worlds without a visible competitor.  This script (A) lists the edges seed by seed with the censoring flag; (B) says what can
be said about the registered contrasts although the rule is INCOMPLETE: a left-censored edge is an UPPER bound on the true edge and a right-censored one a LOWER bound, so a difference whose censoring moves it away from zero in every seed is
bounded from below by its observed value (this is a bound, not a verdict); (C) shows the B curves (the Sender backbone's class bits against V) with their intervals; (D) the word's shares of the class, colour and position at each V; (E) the
four registered predictors against the observed edges (n = 6 worlds: ranks only); (F) whether the order of the edges survives other choices of the level that defines the edge (the registered level 1.29 bit is half of the maximum).
Intervals are 95% t intervals over the five seeds (60-64); differences are taken seed by seed (the same seed has the same initial weights and training batches in every world).
"""
import json
import math
import os

import numpy as np

import synth7b_gate  # noqa: F401  (replaces the grids of synth7_gate by the extended grids of block E7b)
import synth7_gate as G
import synthx_lib as L
from exchange_analysis import spearman

ROOT = G.HERE
WORLDS = ("d0", "d1", "d2", "d3", "d4", "inv")
INFO = {"d0": "position redrawn (the world S of E6)", "d1": "position kept w.p. 0.2 (0.008 bit)", "d2": "position kept w.p. 0.5 (0.25 bit)", "d3": "position kept w.p. 0.8 (1.31 bit)", "d4": "position copied (3.17 bit)", "inv": "position redrawn, size and background copied without noise (2.83 bit in factors the untrained backbone barely reads)"}


def edge_level(vs, bs, level):
    below = [i for i, b in enumerate(bs) if b < level]
    if not below:
        return math.log2(vs[0]), "low"
    i = below[-1]
    if i == len(vs) - 1:
        return math.log2(vs[-1]) + 0.5, "high"
    x0, x1 = math.log2(vs[i]), math.log2(vs[i + 1])
    return x0 + (level - bs[i]) / (bs[i + 1] - bs[i]) * (x1 - x0), ""


def edges_level(w, level):
    c = G.curve(ROOT, w)
    vs = sorted(c)
    res = [edge_level(vs, [L.bits(c[V][k]) for V in vs], level) for k in range(len(G.SEEDS))]
    return np.array([r[0] for r in res]), [r[1] for r in res]


def fmt(d, nd=2):
    return " ".join(("%+." + str(nd) + "f") % x for x in d)


def main():
    print("POST HOC READING OF BLOCK E7b (exploratory; computed from the stored runs; seeds 60-64, paired across worlds; intervals 95%% t over five seeds)\n")
    E = {w: edges_level(w, G.LEVEL) for w in WORLDS}
    print("A. Edges (log2 of the V at which the Sender backbone's class bits first stay above %.2f; 'low' = already above at the smallest grid V, 'high' = still below at the largest + 0.5), per seed" % G.LEVEL)
    for w in WORLDS:
        e, fl = E[w]
        m, lo, hi = L.ci(e)
        print("   %-4s grid V = %d..%d   per seed %s   flags %s   mean %.2f [%.2f, %.2f]  (V about %d)   %s" % (w, min(G.GRIDS[w]), max(G.GRIDS[w]), " ".join("%5.2f" % x for x in e), "".join(("%s " % (f or "-")) for f in fl).strip(), m, lo, hi, round(2 ** m), INFO[w]))
    print("   (the flagged values are bounds: 'low' means the true edge is at or below the value shown, 'high' at or above it)\n")

    print("B. The registered contrasts, bounded where the censoring only moves them away from zero (these are bounds, NOT verdicts: the registered status stays INCOMPLETE)")

    def diff(a, b):
        return E[a][0] - E[b][0]

    for a, b, nm, reg in (("d3", "d0", "ER1   edge(d3) - edge(d0)", ">= 2.0 bit, lower end > 0"), ("inv", "d0", "ER3/ER3x edge(inv) - edge(d0)", "ER3: <= 1.0; ER3x: >= 2.0, lower end > 0"), ("d4", "d0", "      edge(d4) - edge(d0)", "(not registered)"),
                          ("d1", "d0", "ER2a  edge(d1) - edge(d0)", ">= 1.5 bit, lower end > 0"), ("d2", "d0", "ER2b  edge(d2) - edge(d0)", ">= 1.5 bit, lower end > 0"), ("d4", "d3", "      edge(d4) - edge(d3)", "(not registered)"), ("inv", "d4", "      edge(inv) - edge(d4)", "(not registered)")):
        d = diff(a, b)
        m, lo, hi = L.ci(d)
        fa, fb = E[a][1], E[b][1]
        # the observed difference is a lower bound of the true one when a is not left-censored and b is not right-censored in the seed ('low' of b raises the true difference, 'high' of a does too)
        away = all((fa[k] != "low") and (fb[k] != "high") for k in range(5))
        print("   %-34s mean %+.2f [%+.2f, %+.2f]   per seed %s   registered %s   -> %s" % (nm, m, lo, hi, fmt(d), reg, "a LOWER bound (every censoring pushes it up)" if (away and (a, b) in (("d3", "d0"), ("inv", "d0"), ("d4", "d0"))) or (away and any(f for f in fa + fb) and (a, b) in (("inv", "d4"),)) else "exact: neither world is censored" if not any(f for f in fa + fb) else "censoring can bias it either way: no bound"))
    print("   censored seeds per world (low / high): " + "  ".join("%s %d / %d" % (w, sum(1 for f in E[w][1] if f == "low"), sum(1 for f in E[w][1] if f == "high")) for w in WORLDS) + "   (a contrast against d0 whose censoring only pushes it away from zero is a lower bound; where neither world is censored it is exact)\n")

    print("C. B(V): the Sender backbone's class bits (mean over seeds, with the 95% interval) at each grid V; the U twin at V = 256")
    for w in WORLDS:
        c = G.curve(ROOT, w)
        row = []
        for V in sorted(c):
            b = [L.bits(r) for r in c[V]]
            m, lo, hi = L.ci(b)
            row.append("%d: %.2f [%.2f, %.2f]" % (V, m, lo, hi))
        u = L.cell(ROOT, lambda s, w=w: G.name(w, "u", G.U_V, s), G.SEEDS)
        print("   %-4s %s   | U twin V=256: %.2f" % (w, "  ".join(row), np.mean([L.bits(r) for r in u])))
    print()

    print("D. The word's shares of the class / colour / position factors (mean over seeds) at each grid V")
    for w in WORLDS:
        c = G.curve(ROOT, w)
        print("   %-4s " % w + "  ".join("%d: %.2f/%.2f/%.2f" % (V, np.mean([L.phi(r, "shape") for r in c[V]]), np.mean([L.phi(r, "colour") for r in c[V]]), np.mean([L.phi(r, "pos") for r in c[V]])) for V in sorted(c)))
    print("   (class / colour / position)")
    c = G.curve(ROOT, "inv")
    print("   inv, the factors that inv copies without noise: share of the size factor / of the background factor in the word: " + "  ".join("%d: %.2f/%.2f" % (V, np.mean([L.phi(r, "scale") for r in c[V]]), np.mean([L.phi(r, "bg") for r in c[V]])) for V in sorted(c)))
    c = G.curve(ROOT, "d0")
    print("   d0, for comparison (the same factors, redrawn with noise): " + "  ".join("%d: %.2f/%.2f" % (V, np.mean([L.phi(r, "scale") for r in c[V]]), np.mean([L.phi(r, "bg") for r in c[V]])) for V in sorted(c)) + "\n")

    th = G.theory(ROOT)
    print("E. The four registered predictors against the observed mean edges (n = 6 worlds; ranks only; the d0, d1, d2 edges are upper bounds in some seeds)")
    y = [float(np.mean(E[w][0])) for w in WORLDS]
    print("   %-8s " % "world" + " ".join("%7s" % w for w in WORLDS) + "   Spearman with the observed edges")
    print("   %-8s " % "observed" + " ".join("%7.2f" % v for v in y))
    for p in G.PREDICTORS:
        xs = [th["worlds"][w][p] for w in WORLDS]
        print("   %-8s " % p + " ".join("%7.2f" % v for v in xs) + "   %+.2f" % spearman(xs, y))
    xs = [th["worlds"][w]["x_info"] for w in WORLDS]
    print("   (x_info is log2 of the total cross-view information in bits: H7 literally says edge = x_info; the observed edge minus x_info is %s for the six worlds)" % " ".join("%+.2f" % (a - b) for a, b in zip(y, xs)))
    print("   the ordering of the observed edges: " + " < ".join(w for w, _ in sorted(zip(WORLDS, y), key=lambda t: t[1])) + "; of x_info: " + " < ".join(w for w, _ in sorted(zip(WORLDS, xs), key=lambda t: t[1])))
    print("   ER4 and ER5 computed as if the flagged edges were not bounds (the registered rule is INCOMPLETE because of them; this is the registered calculation on the observed means: least squares edge = a + b x on d0, d3, d4, then the absolute errors on d1, d2, inv)")
    yy = dict(zip(WORLDS, y))
    for p in G.PREDICTORS:
        xs_c = np.array([th["worlds"][w][p] for w in G.CALIB], float)
        ys_c = np.array([yy[w] for w in G.CALIB], float)
        if np.ptp(xs_c) < 1e-9:
            a_, b_ = float(ys_c.mean()), 0.0
        else:
            b_, a_ = np.polyfit(xs_c, ys_c, 1)
        err = {w: abs(a_ + b_ * th["worlds"][w][p] - yy[w]) for w in G.HELD}
        print("     %-7s a = %+.2f  b = %+.2f   absolute errors on d1, d2, inv: %s   mean %.2f bit%s" % (p, a_, b_, " ".join("%.2f" % err[w] for w in G.HELD), np.mean(list(err.values())), "   (the registered ER4 asks whether this is >= 1.5 for x_info)" if p == "x_info" else ""))
    print()

    print("F. Does the order of the edges survive another level (the registered level is half of the maximum, 1.29 bit)?  Mean edge, log2 V")
    print("   %-6s " % "level" + " ".join("%7s" % w for w in WORLDS) + "   n censored seeds (d0 d1 d2 d3 d4 inv)")
    for level in (0.8, 1.0, 1.29, 1.6, 2.0):
        es = {w: edges_level(w, level) for w in WORLDS}
        print("   %-6.2f " % level + " ".join("%7.2f" % np.mean(es[w][0]) for w in WORLDS) + "   " + " ".join(str(len([f for f in es[w][1] if f])) for w in WORLDS) + "     order: " + " < ".join(w for w, _ in sorted(((w, np.mean(es[w][0])) for w in WORLDS), key=lambda t: t[1])))
    print("\nWhat these tables do not show: a capacity law (six worlds, one small CNN), that the position's presence rather than its information sets the edge (d1 and d2 are censored), or anything about natural images.")


if __name__ == "__main__":
    main()
