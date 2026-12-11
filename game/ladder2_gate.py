"""Block L2 of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block L2"), applied mechanically.

    python ladder2_gate.py [--root DIR] > runs_core/ladder2_report.txt          # also writes runs_core/ladder2_verdict.json

The complete 2 x 2 x 2 factorial of the ladder's structural factors at temperature 0.1 (Sender linear probe, %):  A weight sharing (0 shared encoder, 1 separate encoders), B head (0 MLP,
1 linear), C loss (0 symmetric NT-Xent, 1 the game's one-sided loss).  Eight cells, three seeds each.  Per seed s the 2^3 effects are computed with the usual +-1 contrasts
(effect X = mean of the cells at X = +1 minus the mean at X = -1; interactions are the contrasts of the products of the signs) and the Shapley attribution of the total gap
y(0,0,0) - y(1,1,1) over the three factors (the average over the six orders of the marginal change of each factor).  Intervals are 95% t intervals over the three seeds (the seeds pair
cells by index only, so they are a seed-to-seed spread, not a paired design).
  HL2a  the main effect of unsharing is negative: mean effect A < -1.0 point and its interval excludes 0.
  HL2b  unsharing carries at least half of the total gap: mean Shapley share of A >= 0.5 (undefined if the total gap is below 1 point).
  HL2c  the ladder is nearly additive: all four interaction effects (AB, AC, BC, ABC) have mean absolute value <= 1.0 point.
If a cell has fewer than three seeds every rule is INCOMPLETE.
"""
import argparse
import itertools
import json
import math
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = {(0, 0, 0): "simclr_T0.1", (1, 0, 0): "simclr_T0.1_sep", (1, 1, 0): "simclr_T0.1_seplin", (1, 1, 1): "simclr_T0.1_gamelike",
         (0, 1, 0): "simclr_T0.1_shlin", (0, 0, 1): "simclr_T0.1_shone", (0, 1, 1): "simclr_T0.1_shlinone", (1, 0, 1): "simclr_T0.1_sepone"}
LABEL = {(0, 0, 0): "S/M/Sym (SimCLR, T=0.1)", (1, 0, 0): "U/M/Sym", (1, 1, 0): "U/L/Sym", (1, 1, 1): "U/L/One (= continuous game)", (0, 1, 0): "S/L/Sym", (0, 0, 1): "S/M/One", (0, 1, 1): "S/L/One", (1, 0, 1): "U/M/One"}
SEEDS = (0, 1, 2)
T975 = {2: 4.303}
TOL_A, TOL_INT = 1.0, 1.0
NAMES = ["A", "B", "C", "AB", "AC", "BC", "ABC"]


def probe(root, prefix, s):
    r = jload(os.path.join(root, "runs", "%s_s%d" % (prefix, s), "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def effects(y):
    """y: dict (a, b, c) -> value.  Returns the seven factorial effects."""
    out = {}
    for name in NAMES:
        tot = 0.0
        for (a, b, c), v in y.items():
            sg = {"A": 2 * a - 1, "B": 2 * b - 1, "C": 2 * c - 1}
            s = 1
            for ch in name:
                s *= sg[ch]
            tot += s * v
        out[name] = tot / 4.0
    return out


def shapley(y):
    """Average over the six orders of the change in y when the factors A, B, C are switched from 0 to 1 one after another; returns the share of each factor of y(0,0,0) - y(1,1,1) in points."""
    contrib = {"A": 0.0, "B": 0.0, "C": 0.0}
    for order in itertools.permutations("ABC"):
        state = {"A": 0, "B": 0, "C": 0}
        prev = y[(0, 0, 0)]
        for f in order:
            state[f] = 1
            cur = y[(state["A"], state["B"], state["C"])]
            contrib[f] += (prev - cur) / 6.0          # a cost: how much the probe falls when f is switched
            prev = cur
    return contrib


def interval(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    h = T975[n - 1] * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def decide(root):
    vals = {cell: [probe(root, pre, s) for s in SEEDS] for cell, pre in CELLS.items()}
    missing = [LABEL[c] for c, v in vals.items() if any(x is None for x in v)]
    v = {"cells": {LABEL[c]: x for c, x in vals.items()}}
    if missing:
        v.update({k: {"status": "INCOMPLETE", "why": "cells without all three seeds: %s" % ", ".join(missing)} for k in ("HL2a", "HL2b", "HL2c")})
        v["may_claim"], v["never_claim"] = [], []
        return v
    per_seed = [effects({c: vals[c][i] for c in CELLS}) for i in range(len(SEEDS))]
    sh = [shapley({c: vals[c][i] for c in CELLS}) for i in range(len(SEEDS))]
    eff = {n: interval([e[n] for e in per_seed]) for n in NAMES}
    total = [vals[(0, 0, 0)][i] - vals[(1, 1, 1)][i] for i in range(len(SEEDS))]
    v["effects"] = {n: {"mean": e[0], "lo": e[1], "hi": e[2], "per_seed": [p[n] for p in per_seed]} for n, e in eff.items()}
    v["shapley_points"] = {f: interval([s[f] for s in sh]) for f in "ABC"}
    v["total_gap"] = float(np.mean(total))
    a = eff["A"]
    v["HL2a"] = {"status": "SUPPORTED" if a[0] < -TOL_A and a[2] < 0 else "REFUTED", "effect_A": a[0], "interval": [a[1], a[2]]}
    if float(np.mean(total)) < 1.0:
        v["HL2b"] = {"status": "UNDEFINED", "why": "the total gap is below 1 point"}
    else:
        share = float(np.mean([s["A"] / t for s, t in zip(sh, total)]))
        v["HL2b"] = {"status": "SUPPORTED" if share >= 0.5 else "REFUTED", "shapley_share_of_unsharing": share}
    ints = {n: abs(eff[n][0]) for n in ("AB", "AC", "BC", "ABC")}
    v["HL2c"] = {"status": "SUPPORTED" if max(ints.values()) <= TOL_INT else "REFUTED", "abs_interactions": ints}
    claims = []
    if v["HL2a"]["status"] == "SUPPORTED":
        claims.append("averaged over the head and the loss, giving up weight sharing costs %.1f points" % -a[0])
    if v["HL2c"]["status"] == "REFUTED":
        claims.append("the three structural factors interact: the path decomposition of block L depends on the order")
    v["may_claim"] = claims
    v["never_claim"] = ["a causal ranking beyond CIFAR-10, one backbone, 100 epochs, temperature 0.1", "that the Shapley shares are costs of separate mechanisms (they average over orders and interactions)"]
    return v


def report(v):
    L = ["BLOCK L2 OF THE PRE-REGISTRATION (the complete 2x2x2 factorial of the ladder), applied mechanically", ""]
    for lab, vals in v["cells"].items():
        L.append("  %-30s %s" % (lab, "  ".join("%s" % ("%.2f" % x if x is not None else "-") for x in vals)))
    if "effects" in v:
        L.append("")
        for n in NAMES:
            e = v["effects"][n]
            L.append("  effect %-3s %+.2f  [%+.2f, %+.2f]  per seed %s" % (n, e["mean"], e["lo"], e["hi"], " ".join("%+.2f" % q for q in e["per_seed"])))
        L.append("  total gap S/M/Sym - U/L/One: %.2f points; Shapley (points of the gap): %s" % (v["total_gap"], "  ".join("%s %.2f [%.2f, %.2f]" % ((f,) + tuple(v["shapley_points"][f])) for f in "ABC")))
    for k, t in (("HL2a", "main effect of unsharing negative"), ("HL2b", "unsharing carries at least half of the gap (Shapley)"), ("HL2c", "interactions within +-1.0 point")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "ladder2_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("HL2a", "HL2b", "HL2c")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
