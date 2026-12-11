"""Post hoc reading of block E8 (exploratory: nothing here was registered or tested except where a line says 'EA1', 'EA3' or 'EA6'; every number is computed from runs_synth/syn8_*/{eval.json, codes.npy}, none is typed in).

    python posthoc_e8_cells.py > runs_core/posthoc_e8_cells.txt          (no GPU, no network)

Why.  The registration of E8 warned that supervised pretraining on the class ERASES the colour's readability (cb = 'class readable AND colour unreadable'), so the registered contrast of EA1 (cb against none) cannot
say by itself whether the class's readability or the colour's lost readability moves the word; the cell ckb (both readable) is the control.  This script reports, per cell: (A) what the two backbones can read when the
game starts, (B) the word's shares and the paired contrasts against the random initialisation and against ckb, (C) whether the two agents' readabilities add up, (D) the information of the learned code against
the optimum, (E) what is left of the class readability of the Sender's backbone at the end of the game.  Contrasts are per-seed differences of the same seeds (paired); intervals are 95% t intervals over the five seeds.
"""
import numpy as np

import synth8_gate as G
import synthx_lib as L

ROOT = G.HERE
SEEDS = G.SEEDS


def runs(w, V, i):
    return G.cell(ROOT, w, V, i)


def phi_c(w, V, i):
    return np.array([L.phi(r, "shape") for r in runs(w, V, i)])


def phi_k(w, V, i):
    return np.array([L.phi(r, "colour") for r in runs(w, V, i)])


def rho(w, V, i):
    return np.array(G.rho_obj_cell(ROOT, G.theory(ROOT), w, V, i))


def start_bits(r, agent, f):
    """probe bits of the agent's backbone when the game starts (after the pretraining if it has one, else the random initialisation: dynamics step 0)."""
    pre = ((r.get("pretrain") or {}).get("agents") or {}).get(agent)
    if pre is not None:
        return pre["after"][f]
    return r["dynamics"][0][agent][f]


def line(label, d, thr=None):
    m, lo, hi = L.ci(d)
    t = "" if thr is None else "   [registered rule: needs >= %+.2f]" % thr
    return "  %-46s %+.3f [%+.3f, %+.3f]   per seed %s%s" % (label, m, lo, hi, " ".join("%+.2f" % x for x in d), t)


def main():
    print("POST HOC READING OF BLOCK E8 (exploratory unless marked; computed from the stored runs; seeds 40-44, paired; intervals 95%% t over five seeds)\n")
    print("A. What the backbones can read when the game starts (probe bits, mean over the five seeds of s6 V = 8; the class factor has at most 2.585 bit, the colour 3.0)")
    print("   %-6s %-22s %-22s" % ("init", "Sender: class / colour", "Receiver: class / colour"))
    for i in ("none", "cb", "cs", "cr", "kb", "ckb"):
        rs = runs("s6", 8, i)
        s = [np.mean([start_bits(r, a, f) for r in rs]) for a in ("sender", "receiver") for f in ("shape", "colour")]
        print("   %-6s %5.2f / %5.2f          %5.2f / %5.2f" % (i, s[0], s[1], s[2], s[3]))
    print("   (cb: the pretraining on the class takes the colour's readability from about 2.6 to about 0.1 bit: 'class readable' and 'colour unreadable' come together; ckb keeps both readable)")

    print("\nB. The class factor's share of the word, phi_c, and the colour's, phi_colour: cell means and paired contrasts")
    for (w, V, inits) in (("s6", 8, ("none", "cb", "cs", "cr", "kb", "ckb")), ("s6", 16, ("none", "cb", "cs", "cr", "kb", "ckb")), ("s6", 64, ("none", "cb", "ckb"))):
        print("  %s, V = %d:  " % (w, V) + "  ".join("%s %.2f/%.2f" % (i, phi_c(w, V, i).mean(), phi_k(w, V, i).mean()) for i in inits) + "   (phi_c/phi_colour)")
    for V in (8, 16, 64):
        print("  -- s6, V = %d: the effect of the class's readability with the colour still readable (ckb), and of erasing the colour as well (cb against ckb)" % V)
        print(line("phi_c(ckb) - phi_c(none)", phi_c("s6", V, "ckb") - phi_c("s6", V, "none")))
        print(line("phi_c(cb) - phi_c(ckb)", phi_c("s6", V, "cb") - phi_c("s6", V, "ckb")))
        print(line("phi_c(cb) - phi_c(none)" + ("   (EA1)" if V == 8 else ""), phi_c("s6", V, "cb") - phi_c("s6", V, "none"), 0.30 if V == 8 else None))
    for V in (8, 16):
        print("  -- s6, V = %d: one agent only, and the control" % V)
        print(line("phi_c(cs) - phi_c(none)   (Sender reads the class)", phi_c("s6", V, "cs") - phi_c("s6", V, "none")))
        print(line("phi_c(cr) - phi_c(none)   (Receiver reads the class)", phi_c("s6", V, "cr") - phi_c("s6", V, "none")))
        print(line("phi_c(cr) - phi_c(cs)" + ("   (EA6)" if V == 8 else ""), phi_c("s6", V, "cr") - phi_c("s6", V, "cs"), 0.10 if V == 8 else None))
        print(line("phi_c(kb) - phi_c(none)   (colour readable: EA3 pools V = 8, 16)", phi_c("s6", V, "kb") - phi_c("s6", V, "none")))

    print("  -- the strict world st (the class is strictly the better factor; EA3's specificity was registered for s6 only)")
    for V in (6, 16):
        print(line("st, V = %d: phi_c(cb) - phi_c(none)" % V, phi_c("st", V, "cb") - phi_c("st", V, "none")))
        print(line("st, V = %d: phi_c(kb) - phi_c(none)   (the control)" % V, phi_c("st", V, "kb") - phi_c("st", V, "none")))

    print("\nC. Do the two agents' readabilities add up?  superadditivity = [phi_c(cb) - phi_c(none)] - [phi_c(cs) - phi_c(none)] - [phi_c(cr) - phi_c(none)]  (0 = additive; > 0 = each agent's readability only helps when the other has it too)")
    for V in (8, 16):
        d = phi_c("s6", V, "cb") - phi_c("s6", V, "cs") - phi_c("s6", V, "cr") + phi_c("s6", V, "none")
        print(line("s6, V = %d" % V, d))

    print("\nD. The information of the learned code about the shared factors, as a share of the best code of the same size (rho_obj); contrasts against the random initialisation")
    for (w, V, inits) in (("s6", 8, ("cb", "cs", "cr", "kb", "ckb")), ("s6", 16, ("cb", "cs", "cr", "kb", "ckb")), ("s6", 64, ("cb", "ckb")), ("st", 6, ("cb", "kb")), ("st", 16, ("cb", "kb"))):
        base = rho(w, V, "none")
        print("  %s, V = %d:  none %.3f   " % (w, V, base.mean()) + "  ".join("%s %.3f (%+.3f)" % (i, rho(w, V, i).mean(), (rho(w, V, i) - base).mean()) for i in inits))
    print(line("EA2   rho_obj(ckb) - rho_obj(none), s6 V = 16", rho("s6", 16, "ckb") - rho("s6", 16, "none"), 0.15))
    print(line("EA5b  rho_obj(cb) - rho_obj(none), st V = 6", rho("st", 6, "cb") - rho("st", 6, "none"), 0.15))
    print(line("(not registered) rho_obj(cb) - rho_obj(none), st V = 16", rho("st", 16, "cb") - rho("st", 16, "none")))
    print(line("(not registered) rho_obj(ckb) - rho_obj(none), s6 V = 8", rho("s6", 8, "ckb") - rho("s6", 8, "none")))

    print("\nE. What is left of the Sender's class readability at the end of the game (probe bits; start of the game -> end)")
    for (w, V, inits) in (("s6", 8, ("none", "cb", "cs", "cr", "kb", "ckb")), ("s6", 16, ("none", "cb", "cs", "cr", "kb", "ckb")), ("st", 6, ("none", "cb", "kb"))):
        row = []
        for i in inits:
            rs = runs(w, V, i)
            row.append("%s %.2f -> %.2f" % (i, np.mean([start_bits(r, "sender", "shape") for r in rs]), np.mean([L.bits(r) for r in rs])))
        print("  %s, V = %d:  " % (w, V) + "   ".join(row))
    print("\nWhat these tables do not show: a mechanism of the word's choice, or anything outside this synthetic world (a small CNN, five factors, 6,000 steps).")


if __name__ == "__main__":
    main()
