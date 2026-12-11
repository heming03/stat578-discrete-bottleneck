"""Post hoc reading of block E8b (exploratory; every number is computed from runs_synth/syn8_*/ and runs_synth/syn8b_*/eval.json, none is typed in).

    python posthoc_e8b_cells.py > runs_core/posthoc_e8b_cells.txt          (no GPU, no network)

Why.  The gate of E8b ended with EB0 (the manipulation check) REFUTED in three cells, so EB1-EB3 are VOID by the registered rule.  This script (A) recomputes EB0 run by run with its own code and says WHICH of its three conditions each
failing run violated, (B) lists the cells as they are (R, the two backbones' readability at the start, the word's shares), (C) says what the registered statistics of EB1/EB3 would have been (they are VOID: the numbers are descriptive),
and (D) asks the question that the cells suggest, with a statistic that was not registered: does the word's class share follow the class's OWN readability (the Sender's class bits at the start) rather than the difference R?
Spearman correlations are over the 35 runs of the seven cells (seeds 40-44 x none, cb, kb, ckb, pb, sb, psb); intervals are 95% t intervals over the five seeds.
"""
import numpy as np

import synth8b_gate as G
import synthx_lib as L
from exchange_analysis import spearman

ROOT = G.HERE
SEEDS = G.SEEDS
ORDER = ("none", "kb", "ckb", "pb", "sb", "psb", "cb")


def runs(V, i):
    return G.cell(ROOT, V, i)


def d0(r, agent, f):
    """probe bits of the agent's backbone at step 0 of the game (after the pretraining if the run has one)."""
    d = [x for x in r["dynamics"] if x["step"] == 0 and not x.get("after_reset")][0]
    return d[agent][f]


def line(label, d):
    m, lo, hi = L.ci(d)
    return "  %-52s %+.3f [%+.3f, %+.3f]   per seed %s" % (label, m, lo, hi, " ".join("%+.2f" % x for x in d))


def main():
    print("POST HOC READING OF BLOCK E8b (exploratory; computed from the stored runs; seeds 40-44; intervals 95%% t over five seeds)\n")

    print("A. The manipulation check EB0, recomputed run by run (registered conditions, for each pretrained agent: colour bits after <= 1.0, class bits after <= 1.5, class bits before <= 1.0)")
    bad_cells = []
    for V in (8, 16):
        for i in G.E8B_INITS:
            rs = runs(V, i)
            viol = {"colour_after>1.0": 0, "class_after>1.5": 0, "class_before>1.0": 0}
            worst = {"colour_after": 0.0, "class_after": 0.0, "class_before": 0.0}
            n_ag = 0
            for r in rs:
                for ag in r["pretrain"]["agents"].values():
                    n_ag += 1
                    a, b = ag["after"], ag["before"]
                    viol["colour_after>1.0"] += a["colour"] > 1.0
                    viol["class_after>1.5"] += a["shape"] > 1.5
                    viol["class_before>1.0"] += b["shape"] > 1.0
                    worst["colour_after"] = max(worst["colour_after"], a["colour"])
                    worst["class_after"] = max(worst["class_after"], a["shape"])
                    worst["class_before"] = max(worst["class_before"], b["shape"])
            ok = not any(viol.values())
            if not ok:
                bad_cells.append("V%d %s" % (V, i))
            print("   V=%-2d %-4s agents checked %2d   violations %s   largest values: colour after %.2f, class after %.2f, class before %.2f   -> %s" % (V, i, n_ag, dict(viol), worst["colour_after"], worst["class_after"], worst["class_before"], "passes" if ok else "FAILS"))
    print("   failing cells recomputed here: %s   (the gate reports %s)" % (bad_cells, "['V8 sb', 'V8 psb', 'V16 sb']"))
    print("   (the registered bound on the class after the pretraining, 1.5 bit, was meant to say 'only partly readable'; the failing runs are ones whose class readability came out HIGHER than the bound, not lower)\n")

    print("B. The cells as they are: R (Sender class bits - colour bits at step 0), the Sender's and the Receiver's class bits at step 0, phi_c, phi_colour, rho (mean over the five seeds)")
    print("   %-4s %-4s %6s %8s %8s %8s %8s %7s %9s" % ("V", "init", "R", "Sclass", "Rclass", "Scolour", "Rcolour", "phi_c", "phi_col"))
    for V in (8, 16):
        for i in ORDER:
            rs = runs(V, i)
            R = np.mean([G.readability(r) for r in rs])
            sc = np.mean([d0(r, "sender", "shape") for r in rs])
            rc = np.mean([d0(r, "receiver", "shape") for r in rs])
            sk = np.mean([d0(r, "sender", "colour") for r in rs])
            rk = np.mean([d0(r, "receiver", "colour") for r in rs])
            print("   %-4d %-4s %+6.2f %8.2f %8.2f %8.2f %8.2f %7.3f %9.3f" % (V, i, R, sc, rc, sk, rk, np.mean([L.phi(r, "shape") for r in rs]), np.mean([L.phi(r, "colour") for r in rs])))
    print()

    print("C. What the registered statistics of EB1 and EB3 are (the rules are VOID; these are descriptive numbers, not verdicts): Spearman over the 35 runs of R against phi_c")
    for V in (8, 16):
        xs, ys, sc = [], [], []
        for i in ORDER:
            for r in runs(V, i):
                xs.append(G.readability(r))
                ys.append(L.phi(r, "shape"))
                sc.append(d0(r, "sender", "shape"))
        print("   V = %-2d  Spearman(R, phi_c) = %+.3f   [the registered threshold was 0.80]   Spearman(Sender class bits at step 0, phi_c) = %+.3f   (not registered)" % (V, spearman(xs, ys), spearman(sc, ys)))
    print()

    print("D. phi_c against the class's own readability, cells sorted by the Sender's class bits at step 0 (mean of five seeds); the colour's bits beside them; one more row per V: the cell's R")
    for V in (8, 16):
        rows = []
        for i in ORDER:
            rs = runs(V, i)
            rows.append((np.mean([d0(r, "sender", "shape") for r in rs]), i, np.mean([d0(r, "sender", "colour") for r in rs]), np.mean([G.readability(r) for r in rs]), np.mean([L.phi(r, "shape") for r in rs])))
        rows.sort()
        print("   V = %d" % V)
        for cb_, i, ck, R, ph in rows:
            print("      class bits %.2f  colour bits %.2f  R %+.2f  %-4s  phi_c %.3f" % (cb_, ck, R, i, ph))
    print()

    print("E. Pairs of cells that the registered rules would have compared or that isolate one change (paired by seed; exploratory)")
    for V in (8, 16):
        print("  -- V = %d" % V)
        print(line("phi_c(ckb) - phi_c(sb): class bits 1.9-2.6 vs ~1 (R -0.4 vs +1.0)", L.paired(runs(V, "ckb"), runs(V, "sb"), lambda r: L.phi(r, "shape"))))
        print(line("phi_c(ckb) - phi_c(psb)", L.paired(runs(V, "ckb"), runs(V, "psb"), lambda r: L.phi(r, "shape"))))
        print(line("phi_c(sb) - phi_c(none)", L.paired(runs(V, "sb"), runs(V, "none"), lambda r: L.phi(r, "shape"))))
        print(line("phi_c(pb) - phi_c(none)", L.paired(runs(V, "pb"), runs(V, "none"), lambda r: L.phi(r, "shape"))))
        print(line("phi_c(psb) - phi_c(none)", L.paired(runs(V, "psb"), runs(V, "none"), lambda r: L.phi(r, "shape"))))
        print(line("phi_c(cb) - phi_c(ckb)   (EB2; VOID; E8 had given V = 8)", L.paired(runs(V, "cb"), runs(V, "ckb"), lambda r: L.phi(r, "shape"))))
    print()
    print("F. The early predictors of E8's exploratory EA8 (P1 = Sender probe bits class - colour at step 0 = R; P2 = Sender gradient share rho_adj class - colour at steps 25 and 50), on the cells of E8b")
    print("   (winner as in EA8: the factor with the larger word share if that share is >= 0.30, else 'none'; the new cells are pb, sb, psb; the cells none, cb, kb, ckb are the ones EA8 scored)")
    print("   %-4s %-5s %7s %7s %-7s %8s %8s   %-12s %-12s" % ("V", "init", "phi_c", "phi_k", "winner", "P1", "P2", "P1 right", "P2 right"))
    tally = {"old": [0, 0, 0, 0], "new": [0, 0, 0, 0]}
    for V in (8, 16):
        for i in ORDER:
            rs = runs(V, i)
            pc = np.mean([L.phi(r, "shape") for r in rs])
            pk = np.mean([L.phi(r, "colour") for r in rs])
            win = "none" if max(pc, pk) < 0.30 else ("class" if pc > pk else "colour")
            p1 = np.mean([G.readability(r) for r in rs])
            g = [[x for x in r.get("grad_signal", []) if x["step"] in (25, 50)] for r in rs]
            p2 = np.mean([np.mean([x["sender"]["shape"]["rho_adj"] - x["sender"]["colour"]["rho_adj"] for x in gg]) for gg in g if gg])
            r1 = None if win == "none" else (("class" if p1 > 0 else "colour") == win)
            r2 = None if win == "none" else (("class" if p2 > 0 else "colour") == win)
            grp = "new" if i in G.E8B_INITS else "old"
            if win != "none":
                tally[grp][0] += 1
                tally[grp][1] += bool(r1)
                tally[grp][3] += bool(r2)
            print("   %-4d %-5s %7.3f %7.3f %-7s %+8.2f %+8.3f   %-12s %-12s" % (V, i, pc, pk, win, p1, p2, "-" if r1 is None else ("yes" if r1 else "NO"), "-" if r2 is None else ("yes" if r2 else "NO")))
    for grp, nm in (("old", "cells of E8 (none, cb, kb, ckb)"), ("new", "cells of E8b (pb, sb, psb)")):
        n, a, _, c = tally[grp]
        print("   %-34s cells with a realised winner: %d   P1 right in %d   P2 right in %d" % (nm, n, a, c))
    print("   (a cell whose winner is 'none' is not scored; a winner of 'colour' with phi_c < 0.05 and R > 0 is a miss of P1 by construction: R > 0 names the class)")
    print("\nWhat these tables do not show: that the word follows the class's own readability (cells differ in several readabilities at once and in the pretraining's other effects), or anything outside this synthetic world.")


if __name__ == "__main__":
    main()
