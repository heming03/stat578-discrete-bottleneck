"""Block E11, POST HOC description (written after the gate was read; nothing here is part of the registration).

    python posthoc_e11.py > runs_core/posthoc_e11.txt          # also writes runs_core/posthoc_e11.json

A. every cell: message entropy, symbols used, the word's information about each factor, the Sender's class bits, game accuracy.
B. phi_c(cb) - phi_c(none), paired by seed, at every colour noise (only eps 0.3 was registered, E11-6), with a 95% t interval.
C. in the runs whose word carries more about the class than about the colour: the word's class information against the number of symbols used, beside the most that any deterministic code with that many
   symbols can carry about six equiprobable classes.
D. the margins of the two rules that depend on a threshold by little (E11-5 and the eps50 of the cb arm).
"""
import json
import math
import os

import numpy as np

import synthx_lib as L
from synth11_gate import ARMS, EPS, SEEDS, name

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = ("shape", "colour", "pos", "scale", "bg")
T4 = 2.7764451051977987          # 97.5% point of Student's t with 4 degrees of freedom


def ceiling_bits(k, classes=6):
    """the largest I(M; class) of a deterministic code with k symbols, six equiprobable classes: classes merged into k groups as evenly as possible"""
    if k >= classes:
        return math.log2(classes)
    sizes = [classes // k + (1 if i < classes % k else 0) for i in range(k)]
    return -sum(n / classes * math.log2(n / classes) for n in sizes)


def ci(d):
    d = np.asarray(d, float)
    half = T4 * d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main():
    R = {(e, a): [L.rec(HERE, name(e, a, s)) for s in SEEDS] for a in ARMS for e in EPS}
    out = {"cells": {}, "paired_cb_minus_none": {}, "by_used": {}, "class_runs": []}
    print("BLOCK E11, POST HOC (after the gate; nothing here is registered)\n")
    print("A. cell means over the five seeds (bits): H(M), symbols used, I(M; factor), Sender class bits, game accuracy")
    print("  cell          H(M)  used |  class colour   pos  scale    bg |  Sender class bits  game")
    for a in ARMS:
        for e in EPS:
            rs = R[(e, a)]
            c = {"H": float(np.mean([r["word"]["H"] for r in rs])), "used": float(np.mean([r["word"]["used"] for r in rs])),
                 "mi": {f: float(np.mean([r["word"]["mi"][f] for r in rs])) for f in FACTORS},
                 "sender_class_bits": float(np.mean([L.bits(r) for r in rs])), "game": float(np.mean([r["game"]["acc"] for r in rs]))}
            out["cells"]["e%.2f_%s" % (e, a)] = c
            print("  %-4s e%.2f   %5.2f %5.1f | %6.2f %6.2f %5.2f %6.2f %5.2f |  %6.2f           %.4f" % (
                a, e, c["H"], c["used"], c["mi"]["shape"], c["mi"]["colour"], c["mi"]["pos"], c["mi"]["scale"], c["mi"]["bg"], c["sender_class_bits"], c["game"]))
    print("\nB. phi_c(cb) - phi_c(none), paired by seed, 95% t interval (registered at eps 0.3 only)")
    for e in EPS:
        m, lo, hi = ci([L.phi(x, "shape") - L.phi(y, "shape") for x, y in zip(R[(e, "cb")], R[(e, "none")])])
        du = float(np.mean([x["word"]["used"] - y["word"]["used"] for x, y in zip(R[(e, "cb")], R[(e, "none")])]))
        out["paired_cb_minus_none"]["%.2f" % e] = {"mean": m, "ci95": [lo, hi], "used_diff": du}
        print("  eps %.2f   %+.3f [%+.3f, %+.3f]   symbols used, cb - none: %+.1f" % (e, m, lo, hi, du))
    print("\nC. runs whose word carries more about the class than about the colour: class information by symbols used")
    rows = []
    for (e, a), rs in R.items():
        for s, r in zip(SEEDS, rs):
            if r["word"]["mi"]["shape"] > r["word"]["mi"]["colour"]:
                rows.append((a, e, s, int(r["word"]["used"]), float(r["word"]["mi"]["shape"]), float(r["word"]["mi"]["colour"]),
                             float(sum(r["word"]["mi"][f] for f in FACTORS if f not in ("shape", "colour")))))
    out["class_runs"] = [dict(zip(("arm", "eps", "seed", "used", "I_class", "I_colour", "I_other"), x)) for x in rows]
    used = np.array([x[3] for x in rows], float)
    icls = np.array([x[4] for x in rows], float)
    print("  runs: %d (none %d, cb %d); I(M; colour) at most %.3f bit in %d of them, median %.3f" % (
        len(rows), sum(x[0] == "none" for x in rows), sum(x[0] == "cb" for x in rows),
        0.05, int(sum(x[5] <= 0.05 for x in rows)), float(np.median([x[5] for x in rows]))))
    for k in sorted(set(int(u) for u in used)):
        v = icls[used == k]
        out["by_used"][str(k)] = {"runs": int(len(v)), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "ceiling": ceiling_bits(k)}
        print("  used %d: %2d runs, I(M; class) mean %.2f (min %.2f, max %.2f); ceiling of a %d-symbol deterministic code %.2f" % (
            k, len(v), v.mean(), v.min(), v.max(), k, ceiling_bits(k)))
    pure = [x for x in rows if x[5] <= 0.05]
    print("  restricted to the %d class-only words (I(M; colour) <= 0.05 bit):" % len(pure))
    out["by_used_class_only"] = {}
    for k in sorted(set(x[3] for x in pure)):
        v = np.array([x[4] for x in pure if x[3] == k])
        out["by_used_class_only"][str(k)] = {"runs": int(len(v)), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "ceiling": ceiling_bits(k)}
        print("    used %d: %2d runs, I(M; class) mean %.2f (min %.2f, max %.2f); ceiling %.2f" % (k, len(v), v.mean(), v.min(), v.max(), ceiling_bits(k)))
    r_p = float(np.corrcoef(used, icls)[0, 1])
    def midrank(z):
        z = np.asarray(z, float)
        order = np.argsort(z, kind="stable")
        out_ = np.empty(len(z))
        i = 0
        while i < len(z):
            j = i
            while j + 1 < len(z) and z[order[j + 1]] == z[order[i]]:
                j += 1
            out_[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return out_

    r_s = float(np.corrcoef(midrank(used), midrank(icls))[0, 1])
    uq, iq = np.array([x[3] for x in pure], float), np.array([x[4] for x in pure], float)
    r_pp, r_ps = float(np.corrcoef(uq, iq)[0, 1]), float(np.corrcoef(midrank(uq), midrank(iq))[0, 1])
    out["correlation_used_Iclass"] = {"pearson": r_p, "spearman": r_s, "runs": len(rows), "class_only_pearson": r_pp, "class_only_spearman": r_ps, "class_only_runs": len(pure)}
    print("  correlation of symbols used with I(M; class): all %d runs Pearson %.2f, Spearman %.2f; class-only words Pearson %.2f, Spearman %.2f (observational: both are outcomes of the same training)" % (
        len(rows), r_p, r_s, r_pp, r_ps))
    means = [float(np.mean([L.phi(r, "shape") for r in R[(e, "none")]])) for e in EPS]
    drops = [x - y for x, y in zip(means, means[1:])]
    cb0 = float(np.mean([L.phi(r, "shape") for r in R[(0.0, "cb")]]))
    out["margins"] = {"E11-5_largest_drop": max(drops), "E11-5_threshold": 0.1, "none_fall_0.30_to_0.60": means[EPS.index(0.3)] - means[EPS.index(0.6)], "cb_phi_eps0": cb0}
    print("\nD. margins: E11-5 largest adjacent fall %.4f (threshold 0.1); the random-start mean phi_c falls by %.3f in two steps from eps 0.3 to 0.6, which the rule (adjacent steps only) does not test" % (
        max(drops), out["margins"]["none_fall_0.30_to_0.60"]))
    print("   cb mean phi_c at eps 0: %.4f (threshold 0.5 of eps50): the cb word is half-way there with no colour noise at all; a value of 0.5 would only have moved eps50(cb) to 0" % cb0)
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_e11.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
