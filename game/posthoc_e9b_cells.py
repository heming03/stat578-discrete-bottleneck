"""Post hoc reading of block E9b (exploratory unless a line quotes a registered threshold; every number is computed from runs_synth/syn9b_*/ and runs_synth/syn9_*/{eval.json, codes.npy, metrics.csv}, none is typed in).

    python posthoc_e9b_cells.py > runs_core/posthoc_e9b_cells.txt          (no GPU, no network)

Why.  Block E9 ran one warm-up + cosine learning-rate schedule over its 6,000 steps, so its second phase was trained at a quarter of the first phase's step size on average.  Block E9b repeats the four schedules with the schedule
restarted at the switch (warm-up and cosine inside each phase).  This script (A) re-derives every registered contrast with its own code and checks it against the stored verdict; (B) reads the learning rates that the runs actually used
from metrics.csv; (C) lists the cells of the two blocks side by side (the seeds differ: 50-54 against 70-74, so the comparisons between blocks are unpaired, with the conservative t value of four degrees of freedom); (D) the Sender's probe
state at the switch and at the end; (E) the cost of the first phase in the final world (information of the code and game accuracy); (F) the trajectories and the recovery of SU.  Paired contrasts are per-seed differences of the same
seeds with 95% t intervals over the five seeds.
"""
import csv
import json
import math
import os

import numpy as np

import synth9_gate as G9
import synth9b_gate as G
import synthx_lib as L

ROOT = G.HERE
TH = G9.theory(ROOT)
VERDICT = json.load(open(os.path.join(ROOT, "runs_core", "synth9b_verdict.json")))
T4 = 2.776


def cell(V, sched):
    return G.cell(ROOT, V, sched)


def e9(V, sched):
    return G9.cell(ROOT, V, sched, None)


def vec(rs, fn):
    return np.array([fn(r) for r in rs])


def rho(V, sched, block):
    if block == "E9b":
        return np.array(G.rho_obj(ROOT, TH, V, sched))
    return np.array(G9.rho_obj(ROOT, TH, V, sched, None))


def fmt(d, nd=2):
    return " ".join(("%+." + str(nd) + "f") % x for x in d)


def line(label, d, thr=None, rel=">="):
    m, lo, hi = L.ci(d)
    t = "" if thr is None else "   [registered: mean %s %+.2f]" % (rel, thr)
    return "  %-58s %+.3f [%+.3f, %+.3f]   per seed %s%s" % (label, m, lo, hi, fmt(d), t)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - T4 * se, d + T4 * se


def lr_of(path):
    rows = list(csv.reader(open(path)))[1:]
    return [int(r[0]) for r in rows], [float(r[3]) for r in rows]


def main():
    print("POST HOC READING OF BLOCK E9b (exploratory unless it quotes a registered threshold; seeds 70-74 for E9b and 50-54 for E9; intervals 95%% t over five seeds; between blocks: Welch with t = %.3f)\n" % T4)
    print("A. The registered contrasts, re-derived here (phi_c = the class factor's share of the word at the end)")
    d1 = vec(cell(16, "US"), G.pc) - vec(cell(16, "SS"), G.pc)
    d4 = vec(cell(8, "US"), G.pc) - vec(cell(8, "SS"), G.pc)
    d2 = vec(cell(16, "UU"), G.pc) - vec(cell(16, "SU"), G.pc)
    d3 = rho(16, "US", "E9b") - rho(16, "SS", "E9b")
    print(line("ED1  phi_c(US) - phi_c(SS), V = 16", d1, 0.25))
    print(line("ED4  phi_c(US) - phi_c(SS), V = 8", d4, 0.25))
    print(line("ED2  phi_c(UU) - phi_c(SU), V = 16   (registered: <= 0.30, and phi_c(SU) >= 0.50)", d2))
    print("       phi_c(SU) per seed: %s   mean %.3f" % (fmt(vec(cell(16, "SU"), G.pc)), vec(cell(16, "SU"), G.pc).mean()))
    print(line("ED3  rho_obj(US) - rho_obj(SS), V = 16", d3, 0.10))
    for key, d in (("ED1", d1), ("ED4", d4), ("ED3", d3)):
        print("   check against the stored verdict, %s: here %+.9f, stored %+.9f" % (key, float(np.mean(d)), VERDICT[key]["mean"]))
    print("   check ED2: gap here %+.9f, stored %+.9f" % (float(np.mean(d2)), VERDICT["ED2"]["gap_UU_minus_SU"]))
    for key, a, b in (("ED5a", vec(cell(16, "SU"), G.pc), vec(e9(16, "SU"), G.pc)), ("ED5b", vec(e9(16, "US"), G.pc), vec(cell(16, "US"), G.pc))):
        d, lo, hi = welch(a, b)
        print("   %s: here %+.9f [%+.3f, %+.3f], stored %+.9f   [registered: >= +0.20 with the lower end above 0]" % (key, d, lo, hi, VERDICT[key]["mean"]))
    print()

    print("B. The learning rates that the runs used (metrics.csv of one SU run of each block; fraction of the peak at the step)")
    for lab, path in (("E9 ", os.path.join(ROOT, "runs_synth", G9.name(16, "SU", None, 50), "metrics.csv")), ("E9b", os.path.join(ROOT, "runs_synth", G.name(16, "SU", 70), "metrics.csv"))):
        try:
            st, lr = lr_of(path)
            pk = max(lr)
            frac = {s: x / pk for s, x in zip(st, lr)}
            second = [x / pk for s, x in zip(st, lr) if s > G.SWITCH]
            first = [x / pk for s, x in zip(st, lr) if s <= G.SWITCH]
            print("   %s  " % lab + "  ".join("%d: %.2f" % (s, frac[s]) for s in (100, 1000, 2000, 3000, 3100, 3300, 4000, 5000, 6000) if s in frac) + "   | mean over the logged steps of the first / second phase: %.2f / %.2f" % (np.mean(first), np.mean(second)))
        except OSError:
            print("   %s  (metrics.csv is not on this machine)" % lab)
    print()

    print("C. Cells side by side, phi_c at the end (mean over five seeds; per seed in brackets); E9b minus E9 is unpaired")
    for V in (16, 8):
        print("  -- V = %d" % V)
        for sched in G.SCHEDS:
            a, b = vec(cell(V, sched), G.pc), vec(e9(V, sched), G.pc)
            d, lo, hi = welch(a, b)
            print("     %-3s E9b %.3f [%s]   E9 %.3f [%s]   E9b - E9 %+.3f [%+.3f, %+.3f]" % (sched, a.mean(), " ".join("%.2f" % x for x in a), b.mean(), " ".join("%.2f" % x for x in b), d, lo, hi))
    print()

    print("D. The Sender's probe bits (class / colour) at the switch (step 3000) and at the end, V = 16, E9b (E9 in brackets for the end)")
    for sched in G.SCHEDS:
        rs, rs9 = cell(16, sched), e9(16, sched)
        out = []
        for st in (3000, 6000):
            ds = [G9.at_step(r, st) for r in rs]
            out.append("step %d: %.2f / %.2f" % (st, np.mean([d["sender"]["shape"] for d in ds]), np.mean([d["sender"]["colour"] for d in ds])))
        d9 = [G9.at_step(r, 6000) for r in rs9]
        print("   %-3s  %s   (E9 end: %.2f / %.2f)" % (sched, "   ".join(out), np.mean([d["sender"]["shape"] for d in d9]), np.mean([d["sender"]["colour"] for d in d9])))
    print()

    print("E. What the first phase costs in the FINAL world, V = 16 and V = 8 (E9b; paired; E9 in the line below for the same contrast)")
    for V in (16, 8):
        print("  -- V = %d" % V)
        for a, b, nm in (("US", "SS", "final S: US - SS"), ("UU", "SU", "final U: UU - SU")):
            print(line("E9b rho_obj(%s) - rho_obj(%s)   (%s)" % (a, b, nm), rho(V, a, "E9b") - rho(V, b, "E9b")))
            print(line("E9  rho_obj(%s) - rho_obj(%s)" % (a, b), rho(V, a, "E9") - rho(V, b, "E9")))
            print(line("E9b game accuracy(%s) - accuracy(%s)" % (a, b), vec(cell(V, a), lambda r: r["game"]["acc"]) - vec(cell(V, b), lambda r: r["game"]["acc"])))
            print(line("E9  game accuracy(%s) - accuracy(%s)" % (a, b), vec(e9(V, a), lambda r: r["game"]["acc"]) - vec(e9(V, b), lambda r: r["game"]["acc"])))
    print()

    print("F. Trajectories of phi_c after the switch (means over five seeds), V = 16: E9b above, E9 below")
    steps = (3000, 3100, 3300, 3600, 4000, 5000, 6000)
    print("   %-10s " % "step" + " ".join("%6d" % s for s in steps))
    for blk, getter in (("E9b", cell), ("E9", e9)):
        for sched in G.SCHEDS:
            rs = getter(16, sched)
            print("   %-3s %-6s " % (blk, sched) + " ".join("%6.3f" % np.mean([G9.phi_at(r, s) for r in rs]) for s in steps))
    print("   recovery of SU in E9b (first evaluation after the switch with phi_c >= 0.5; None = not within the run): V = 16 %s, V = 8 %s" % (VERDICT["ED6"]["recovery_step_SU"].get("V16 SU"), VERDICT["ED6"]["recovery_step_SU"].get("V8 SU")))
    print("   phi_c(SU) per seed at 4000 / 5000 / 6000 (V = 16, E9b): %s | %s | %s" % (fmt([G9.phi_at(r, 4000) for r in cell(16, "SU")]), fmt([G9.phi_at(r, 5000) for r in cell(16, "SU")]), fmt([G9.phi_at(r, 6000) for r in cell(16, "SU")])))
    print("\nWhat these tables do not show: that a commitment is irreversible, that a warm restart is a neutral operation (it raises the step size from near zero to the peak at the start of the second phase), that the mechanism is the one of the CIFAR runs, or anything outside this synthetic world.")


if __name__ == "__main__":
    main()
