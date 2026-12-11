"""Post hoc reading of block E9 (exploratory unless a line says 'EC...' and quotes the registered threshold; every number is computed from runs_synth/syn9_*/{eval.json, codes.npy}, none is typed in).

    python posthoc_e9_cells.py > runs_core/posthoc_e9_cells.txt          (no GPU, no network)

Why.  The gate of E9 gave five rules supported (EC0, EC1, EC4a, EC4b, EC5) and three refuted (EC2, EC3, EC4c).  This script (A) re-derives every registered contrast from the stored runs with its own code and checks it against the
stored verdict, with the per-seed vectors; (B) reads the second phase as what it is: a schedule whose learning rate is already at 54% of its peak at the switch and at 7% by step 5,000 (warm-up + cosine over the 6,000 steps, the same
in every schedule), so 'not undone within the second phase' is not 'not undoable'; (C) compares the Sender's probe state at the switch with the 'cb' state of block E8; (D) states what the first phase costs in the final
world, in the information of the learned code and in the game's accuracy; (E) lists the trajectories.  Contrasts are per-seed differences of the same seeds (paired); intervals are 95% t intervals over the five seeds.
"""
import json
import math
import os

import numpy as np

import synth9_gate as G
import synthx_lib as L

ROOT = G.HERE
SEEDS = G.SEEDS
TH = G.theory(ROOT)
VERDICT = json.load(open(os.path.join(ROOT, "runs_core", "synth9_verdict.json")))


def lr_frac(step, total=6000, warmup=300):
    """the schedule of train_synth.lr_scale (steps 1 .. total): linear warm-up over `warmup` steps, then a cosine to zero at the last step"""
    return step / warmup if step <= warmup else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def cell(V, sched, rs=None):
    return G.cell(ROOT, V, sched, rs)


def vec(V, sched, rs, fn):
    return np.array([fn(r) for r in cell(V, sched, rs)])


def pc(r):
    return L.phi(r, "shape")


def acc(r):
    return r["game"]["acc"]


def rho(V, sched, rs=None):
    return np.array(G.rho_obj(ROOT, TH, V, sched, rs))


def fmt(d, nd=2):
    return " ".join(("%+." + str(nd) + "f") % x for x in d)


def line(label, d, thr=None, rel=">="):
    m, lo, hi = L.ci(d)
    t = "" if thr is None else "   [registered: mean %s %+.2f]" % (rel, thr)
    return "  %-58s %+.3f [%+.3f, %+.3f]   per seed %s%s" % (label, m, lo, hi, fmt(d), t)


def step_of(r, s):
    return G.at_step(r, s)


def main():
    print("POST HOC READING OF BLOCK E9 (exploratory unless it quotes a registered threshold; computed from the stored runs; seeds 50-54, paired; intervals 95%% t over five seeds)\n")

    print("A. The registered contrasts, re-derived here (phi_c = the class factor's share of the word at the end of training)")
    d1 = vec(16, "US", None, pc) - vec(16, "SS", None, pc)
    d5 = vec(8, "US", None, pc) - vec(8, "SS", None, pc)
    d2 = vec(16, "UU", None, pc) - vec(16, "SU", None, pc)
    d3 = rho(16, "US") - rho(16, "SS")
    d4a = vec(16, "US", "rsend", pc) - vec(16, "US", None, pc)
    d4b = vec(16, "US", "rheads", pc) - vec(16, "US", None, pc)
    d4c = vec(16, "US", "rrecv", pc) - vec(16, "US", None, pc)
    print(line("EC1  phi_c(US) - phi_c(SS), V = 16", d1, 0.25))
    print(line("EC5  phi_c(US) - phi_c(SS), V = 8", d5, 0.25))
    print(line("EC2  phi_c(UU) - phi_c(SU), V = 16   (registered: <= 0.30, and phi_c(SU) >= 0.50)", d2))
    print("       phi_c(SU) per seed: %s   mean %.3f" % (fmt(vec(16, "SU", None, pc)), vec(16, "SU", None, pc).mean()))
    print(line("EC3  rho_obj(US) - rho_obj(SS), V = 16", d3, 0.10))
    print(line("EC4a phi_c(US_rsend) - phi_c(US)", d4a, -0.25, "<="))
    print(line("EC4b phi_c(US_rheads) - phi_c(US)   (registered: |mean| <= 0.25)", d4b))
    print(line("EC4c phi_c(US_rrecv) - phi_c(US)", d4c, -0.15, "<="))
    for key, d, nm in (("EC1", d1, "mean"), ("EC5", d5, "mean"), ("EC3", d3, "mean"), ("EC4a", d4a, "mean"), ("EC4b", d4b, "mean"), ("EC4c", d4c, "mean")):
        print("   check against the stored verdict, %s: here %+.9f, stored %+.9f" % (key, float(np.mean(d)), VERDICT[key][nm]))
    print("   check EC2: gap here %+.9f, stored %+.9f" % (float(np.mean(d2)), VERDICT["EC2"]["gap_UU_minus_SU"]))
    print()

    print("B. How much learning rate is left in the second phase (warm-up 300 + cosine over 6,000 steps, the same in every schedule)")
    print("   fraction of the peak learning rate at step: " + "  ".join("%d: %.2f" % (s, lr_frac(s)) for s in (3000, 3100, 3300, 3600, 4000, 5000, 5900)))
    print("   mean fraction over the first phase %.2f, over the second %.2f   (so the second phase is trained with %.0f%% of the first phase's average step size)" % (
        np.mean([lr_frac(s) for s in range(1, 3001)]), np.mean([lr_frac(s) for s in range(3001, 6001)]), 100 * np.mean([lr_frac(s) for s in range(3001, 6001)]) / np.mean([lr_frac(s) for s in range(1, 3001)])))
    print("   (hysteresis, either way, is therefore 'not undone with the decaying second half of one schedule'; a second phase at the first phase's learning rate was not run)\n")

    print("C. The Sender's and the Receiver's probe bits at the switch (step 3000) and at the end, V = 16: is the state after a first phase U the 'class readable, colour erased' state of E8's cb?")
    print("   %-10s %-30s %-30s" % ("schedule", "Sender class / colour bits", "Receiver class / colour bits"))
    for sched, rs in (("SS", None), ("UU", None), ("US", None), ("SU", None), ("US", "rsend")):
        rec = cell(16, sched, rs)
        for st in (3000, 6000):
            ds = [step_of(r, st) for r in rec]
            s = [np.mean([d["sender"][f] for d in ds]) for f in ("shape", "colour")]
            q = [np.mean([d["receiver"][f] for d in ds]) for f in ("shape", "colour")]
            print("   %-10s step %-5d %5.2f / %5.2f                  %5.2f / %5.2f" % (sched + (("_" + rs) if rs else ""), st, s[0], s[1], q[0], q[1]))
    print("   (E8 for comparison, at the start of the game: cb = class 2.58 / colour 0.13; ckb = 2.58 / 3.00; none = 0.17 / 2.60)\n")

    print("D. What the first phase costs in the FINAL world: the information of the learned code (rho_obj) and the game's accuracy, V = 16 and V = 8")
    for V in (16, 8):
        print("  -- V = %d" % V)
        for a, b, nm in (("US", "SS", "final S: US - SS"), ("UU", "SU", "final U: UU - SU")):
            print(line("rho_obj(%s) - rho_obj(%s)   (%s)" % (a, b, nm), rho(V, a) - rho(V, b)))
            print(line("game accuracy(%s) - accuracy(%s)" % (a, b), vec(V, a, None, acc) - vec(V, b, None, acc), None))
        for sch in ("SS", "UU", "US", "SU"):
            print("      %s: phi_c %.3f   rho_obj %.3f   game accuracy %.4f   Sender class bits %.2f" % (sch, vec(V, sch, None, pc).mean(), rho(V, sch).mean(), vec(V, sch, None, acc).mean(), vec(V, sch, None, L.bits).mean()))
    print()

    print("E. Where the persistence lives (V = 16, phi_c at the end; the registered contrasts are against US)")
    for rs, nm in ((None, "US (no reset)"), ("rsend", "US_rsend (Sender backbone + head re-initialised)"), ("rhead", "US_rhead (Sender head only)"), ("rheads", "US_rheads (send head, embedding, receive head)"), ("rrecv", "US_rrecv (Receiver backbone + receive head + embedding)")):
        v = vec(16, "US", rs, pc)
        print("   %-62s phi_c %.3f   per seed %s   Sender class bits at the end %.2f" % (nm, v.mean(), fmt(v, 2), vec(16, "US", rs, L.bits).mean()))
    print(line("phi_c(US_rsend) - phi_c(SS)   (does the Sender reset return the word to the never-trained-on-U level?)", vec(16, "US", "rsend", pc) - vec(16, "SS", None, pc)))
    print(line("phi_c(US_rhead) - phi_c(US)    (the Sender's head alone)", vec(16, "US", "rhead", pc) - vec(16, "US", None, pc)))
    print(line("phi_c(US_rsend) - phi_c(US_rhead)   (backbone + head against head alone: what the backbone adds)", vec(16, "US", "rsend", pc) - vec(16, "US", "rhead", pc)))
    print()

    print("F. Trajectories of phi_c after the switch (means over five seeds; the learning-rate fraction beneath the steps)")
    steps = (3000, 3100, 3300, 3600, 4000, 5000, 6000)
    print("   %-20s " % "step" + " ".join("%6d" % s for s in steps))
    print("   %-20s " % "lr fraction" + " ".join("%6.2f" % lr_frac(s) for s in steps))
    for V in (16, 8):
        for sched, rs in G.CELLS[V]:
            rec = cell(V, sched, rs)
            row = [np.mean([G.phi_at(r, s) for r in rec]) for s in steps]
            print("   V%-2d %-16s " % (V, sched + (("_" + rs) if rs else "")) + " ".join("%6.3f" % x for x in row))
    print("   recovery of SU (first evaluation after the switch with phi_c >= 0.5; None = not within the run): V = 16 %s, V = 8 %s" % (VERDICT["EC6"]["recovery_step_SU"].get("V16 SU"), VERDICT["EC6"]["recovery_step_SU"].get("V8 SU")))
    print("   phi_c(SU) per seed at 4000 / 5000 / 6000 (V = 16): %s | %s | %s" % (fmt([G.phi_at(r, 4000) for r in cell(16, "SU")]), fmt([G.phi_at(r, 5000) for r in cell(16, "SU")]), fmt([G.phi_at(r, 6000) for r in cell(16, "SU")])))
    print("\nWhat these tables do not show: that a commitment is irreversible, that it is the same mechanism as the one in the CIFAR runs, or anything outside this synthetic world (a small CNN, five factors, 3,000 + 3,000 steps).")


if __name__ == "__main__":
    main()
