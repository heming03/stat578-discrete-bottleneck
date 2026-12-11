"""POST HOC AUDIT (2026-11-27) of what the bounds of blocks E10 and E10b do and do not say about the LEARNED codes:  python posthoc_e10_decomposition.py > runs_core/posthoc_e10_decomposition.txt

For every deterministic code M over the clean states, with c the class (6 values) and o the other copied factors (S_c joint values; uniform and independent of c), the chain rule is an identity:

    I(M; c) = J - log2 S_c + H(o | M, c),      J = I(M; c, o)   (the code's own information about the copied factors; for noiseless copies this is its I(M; b_copied))

so  share = I(M; c) / log2 6  =  own_lb + amb,  with  own_lb = (J - log2 S_c) / log2 6  (a lower bound that EVERY code with this J satisfies, vacuous when negative) and
amb = H(o | M, c) / log2 6 >= 0 (how ambiguous the competitors are given the symbol and the class).  The floor of the optimal codes used earlier replaces J by its largest value H*(V) (a most balanced
partition of the copied states); a learned code with J < H*(V) is only bound by its own own_lb, which is lower.  This script reports, per run and per cell: J, H*(V), own_lb, share, amb, the optimal floor
and g(V).  It checks the identity on every run.  No verdict of any block depends on it.
"""
import glob
import math
import os

import numpy as np

import synth_data as S
from posthoc_e10_optima import COPIED, SC, balanced_code, factor_index, joint_index
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))
L6 = math.log2(S.SIZES["shape"])


def entropy_of(labels):
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def pair(a, b, nb):
    return a.astype(np.int64) * nb + b


def mi(a, b, nb):
    return entropy_of(a) + entropy_of(b) - entropy_of(pair(a, b, nb))


def main():
    F = factor_index()
    c = F["shape"].astype(np.int64)
    print("POST HOC AUDIT of the E10/E10b bounds on the learned codes (identity share = own_lb + amb, checked on every run; own_lb uses the run's own J = I(M; class, other copied factors))\n")
    print("  %-5s %-12s n   share    J    H*(V)  H* - J  own_lb(mean, max)  amb    opt floor  g(V)   share - own_lb(min over runs)  runs with share < opt floor" % ("block", "cell"))
    worst = 0.0
    for block, pat in (("E10", "syn10_*"), ("E10b", "syn10b_*")):
        cells = {}
        for p in sorted(glob.glob(os.path.join(HERE, "runs_synth", pat, "codes.npy"))):
            _, w, V, arm, _s = os.path.basename(os.path.dirname(p)).split("_")
            V = int(V[1:])
            M = np.load(p).astype(np.int64)
            others = tuple(f for f in COPIED[w] if f != "shape")
            o = joint_index(F, others).astype(np.int64)
            No = int(np.prod([S.SIZES[f] for f in others]))
            assert No == SC[w], (w, No)
            copied = pair(c, o, No)
            share = mi(M, c, S.SIZES["shape"]) / L6
            J = mi(M, copied, S.SIZES["shape"] * No)
            H_o_given_Mc = entropy_of(pair(pair(M, c, S.SIZES["shape"]), o, No)) - entropy_of(pair(M, c, S.SIZES["shape"]))
            own_lb = (J - math.log2(No)) / L6
            amb = H_o_given_Mc / L6
            worst = max(worst, abs(share - own_lb - amb))
            hstar = entropy_of(balanced_code(F, w, V))
            cells.setdefault((w, V, arm), []).append(dict(share=share, J=J, own_lb=own_lb, amb=amb, hstar=hstar, floor=max(0.0, (hstar - math.log2(No)) / L6), g=ceiling_share(V, No)))
        for (w, V, arm), v in sorted(cells.items()):
            m = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
            print("  %-5s %-12s %d  %.3f  %6.3f  %6.3f  %6.3f  %+.3f (max %+.3f)  %.3f   %.3f      %.3f  %.3f                         %d of %d" % (
                block, "%s_V%d_%s" % (w, V, arm), len(v), m["share"], m["J"], m["hstar"], m["hstar"] - m["J"], m["own_lb"], max(x["own_lb"] for x in v), m["amb"], m["floor"], m["g"],
                min(x["share"] - x["own_lb"] for x in v), sum(x["share"] < x["floor"] - 1e-9 for x in v), len(v)))
    print("\n  identity share = own_lb + amb: largest absolute error over all runs %.2e" % worst)


if __name__ == "__main__":
    main()
