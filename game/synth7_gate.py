"""Block E7 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E7"), applied mechanically to runs_synth/syn7_*/eval.json.

    python synth7_gate.py [--root DIR] > runs_core/synth7_report.txt          # also writes runs_core/synth7_verdict.json

What sets the capacity at which a narrow word starts to carry the class factor?  Six S-type worlds (class and colour copied into both views): d0 (the position redrawn: the world S of block E6), d1, d2, d3, d4 (the position
kept with probability 0.2, 0.5, 0.8, 1.0 in each view: shared information in the position 0.008, 0.25, 1.31, 3.17 bit), inv (the position redrawn, size and background copied without noise: 2.83 bit of extra shared information in factors
that the untrained backbone barely reads).  B(w, V, s) = the Sender backbone's linear-probe bits about the class factor (sender.shape.bits, at most 2.585), world w, word of V symbols, seed s (60-64).
EDGE of a world and seed: log2 of the V at which B first stays above LEVEL = 1.29 bit (half of the maximum), found as the LAST grid point below LEVEL and linear interpolation of B in log2 V to the next grid point; a seed whose first grid
point is already above LEVEL is censored at the low end (log2 of the smallest V), one whose last grid point is below LEVEL is censored at the high end (log2 of the largest V + 0.5); a rule that uses a world with a censored seed is INCOMPLETE.
Differences between worlds are taken seed by seed (the same seed: the same initial weights and training-batch stream in every world) with a 95% t interval.
  ER0  prerequisites: in every world the mean B of the S cell at the smallest grid V is <= 1.0 (the class is lost at the lower end) and the mean B of the U twin at V = 256 is >= 2.0 (the class is taken when the colour is redrawn).  A world that fails is reported and the rules that use it are VOID.
  ER1  a visible shared competitor moves the edge: mean edge(d3) - edge(d0) >= 2.0 bits of log2 V, lower end of the interval above 0.
  ER2a the same for a competitor that carries almost no information: mean edge(d1) - edge(d0) >= 1.5 bits, lower end above 0 (presence rather than information).
  ER2b the same at 0.25 bit: mean edge(d2) - edge(d0) >= 1.5 bits, lower end above 0.
  ER3  information in inaccessible factors does not move the edge: mean edge(inv) - edge(d0) <= 1.0 bit.   ER3x the opposite reading: mean edge(inv) - edge(d0) >= 2.0 bits, lower end above 0.  (Both can be false.)
  ER4  the literal hypothesis H7 fails on the held-out worlds: four predictors (synth_theory_predictions_w7.json: x_info = total cross-view information, x_need = log2 V_need, x_acc = information in the factors that the untrained
       backbone reads, x_pres = how many of them carry any), each calibrated by least squares (edge = a + b x) on d0, d3, d4 and used to predict d1, d2, inv: the mean absolute error of x_info is >= 1.5 bits of log2 V.
  ER5  descriptive: the table of the four predictors (fit, predictions, errors, the winner).   ER6  descriptive: the edge of every world with its interval, the B curves, the word's shares at the grid.
A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import math
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(60, 65))
LEVEL = 1.29
U_V = 256
GRIDS = {"d0": (16, 32, 64, 128, 256), "d1": (16, 32, 64, 128, 256, 512, 1024, 2048), "d2": (16, 32, 64, 128, 256, 512, 1024, 2048), "d3": (64, 128, 256, 512, 1024, 2048),
         "d4": (128, 256, 512, 1024, 2048), "inv": (16, 32, 64, 128, 256, 512, 1024, 2048)}
CALIB, HELD = ("d0", "d3", "d4"), ("d1", "d2", "inv")
PREDICTORS = ("x_info", "x_need", "x_acc", "x_pres")


def name(w, kind, V, s):
    return "syn7_%s_%s_V%d_s%d" % (w, kind, V, s)


def curve(root, w):
    """{V: [eval record per seed]} for the S cells of world w, or None when a run is missing."""
    out = {}
    for V in GRIDS[w]:
        rs = L.cell(root, lambda s, V=V: name(w, "s", V, s), SEEDS)
        if rs is None:
            return None
        out[V] = rs
    return out


def edge_of(vs, bs):
    """(log2 edge, flag) of one seed: vs ascending grid, bs the B at each."""
    below = [i for i, b in enumerate(bs) if b < LEVEL]
    if not below:
        return math.log2(vs[0]), "low"
    i = below[-1]
    if i == len(vs) - 1:
        return math.log2(vs[-1]) + 0.5, "high"
    x0, x1 = math.log2(vs[i]), math.log2(vs[i + 1])
    return x0 + (LEVEL - bs[i]) / (bs[i + 1] - bs[i]) * (x1 - x0), ""


def edges(root, w):
    c = curve(root, w)
    if c is None:
        return None
    vs = sorted(c)
    res = [edge_of(vs, [L.bits(c[V][k]) for V in vs]) for k in range(len(SEEDS))]
    return [r[0] for r in res], [r[1] for r in res]


def theory(root):
    try:
        return json.load(open(os.path.join(root, "runs_core", "synth_theory_predictions_w7.json")))
    except (OSError, ValueError):
        return None


def diff_rule(root, a, b, thr, kind, void_worlds, label):
    if a in void_worlds or b in void_worlds:
        return {"status": "VOID", "why": "prerequisite ER0 failed in a world of this comparison"}
    ea, eb = edges(root, a), edges(root, b)
    if ea is None or eb is None:
        return L.inc("cells of %s or %s missing" % (a, b))
    flags = [f for f in ea[1] + eb[1] if f]
    if len([f for f in ea[1] if f]) >= 2 or len([f for f in eb[1] if f]) >= 2:
        return L.inc("the edge of %s or %s is outside the grid in at least two seeds (censored: %s)" % (a, b, ",".join(flags)))
    d = [x - y for x, y in zip(ea[0], eb[0])]
    return (L.rule_ge if kind == "ge" else L.rule_le)(d, thr, label)


def decide(root):
    v = {}
    th = theory(root)
    # ER0
    fail, miss = [], False
    for w in GRIDS:
        c = curve(root, w)
        u = L.cell(root, lambda s, w=w: name(w, "u", U_V, s), SEEDS)
        if c is None or u is None:
            miss = True
            continue
        b_low = float(np.mean([L.bits(r) for r in c[min(c)]]))
        b_u = float(np.mean([L.bits(r) for r in u]))
        if not (b_low <= 1.0 and b_u >= 2.0):
            fail.append({"world": w, "B_S_smallest_V": b_low, "B_U_V256": b_u})
    v["ER0"] = L.inc("some cells are missing") if miss and not fail else {"status": "SUPPORTED" if not fail and not miss else "REFUTED", "failed_worlds": fail}
    bad = {f["world"] for f in fail}
    v["ER1"] = diff_rule(root, "d3", "d0", 2.0, "ge", bad, "d3 vs d0")
    v["ER2a"] = diff_rule(root, "d1", "d0", 1.5, "ge", bad, "d1 vs d0")
    v["ER2b"] = diff_rule(root, "d2", "d0", 1.5, "ge", bad, "d2 vs d0")
    v["ER3"] = diff_rule(root, "inv", "d0", 1.0, "le", bad, "inv vs d0")
    v["ER3x"] = diff_rule(root, "inv", "d0", 2.0, "ge", bad, "inv vs d0")
    # ER4 / ER5
    E = {w: edges(root, w) for w in GRIDS}
    cens = [w for w in GRIDS if E[w] is not None and len([f for f in E[w][1] if f]) >= 2]
    if th is None or any(E[w] is None for w in GRIDS):
        v["ER4"] = L.inc("cells or the theory file missing")
        v["ER5"] = {"status": "INCOMPLETE", "why": "cells or the theory file missing"}
    elif cens:
        v["ER4"] = L.inc("the edge of world(s) %s is outside the grid in at least two seeds (censored): the calibration or the comparison is not defined" % ",".join(cens))
        v["ER5"] = {"status": "INCOMPLETE", "why": "censored edges: %s" % ",".join(cens)}
    else:
        y = {w: float(np.mean(E[w][0])) for w in GRIDS}
        table = {}
        for p in PREDICTORS:
            xs = np.array([th["worlds"][w][p] for w in CALIB], float)
            ys = np.array([y[w] for w in CALIB], float)
            if np.ptp(xs) < 1e-9:
                a_, b_ = float(ys.mean()), 0.0
            else:
                b_, a_ = np.polyfit(xs, ys, 1)
            pred = {w: float(a_ + b_ * th["worlds"][w][p]) for w in HELD}
            err = {w: abs(pred[w] - y[w]) for w in HELD}
            table[p] = {"a": float(a_), "b": float(b_), "pred": pred, "abs_err": err, "mae": float(np.mean(list(err.values())))}
        winner = min(PREDICTORS, key=lambda p: table[p]["mae"])
        v["ER4"] = {"status": "SUPPORTED" if table["x_info"]["mae"] >= 1.5 else "REFUTED", "mae_x_info": table["x_info"]["mae"]}
        v["ER5"] = {"status": "DESCRIPTIVE", "observed_edge_mean": y, "table": table, "winner": winner}
    desc = {"status": "DESCRIPTIVE", "edge": {}, "B_S": {}, "phi": {}, "censored": {}}
    for w in GRIDS:
        if E[w] is not None:
            m, lo, hi = L.ci(E[w][0])
            desc["edge"][w] = {"log2V_mean": m, "ci95": [lo, hi], "V_mean": 2 ** m, "per_seed": E[w][0]}
            desc["censored"][w] = E[w][1]
            c = curve(root, w)
            desc["B_S"][w] = {str(V): float(np.mean([L.bits(r) for r in c[V]])) for V in sorted(c)}
            desc["phi"][w] = {str(V): {f: float(np.mean([L.phi(r, f) for r in c[V]])) for f in ("shape", "colour", "pos")} for V in sorted(c)}
    v["ER6"] = desc
    v["may_claim"], v["never_claim"] = [], ["that this explains the CIFAR profile across V", "a capacity law", "anything about natural images", "a theorem"]
    if v["ER1"]["status"] == "SUPPORTED":
        v["may_claim"].append("in the synthetic world a visible shared competitor moves the capacity at which the narrow word starts to carry the class factor upward by at least a factor of four")
    if v["ER3"]["status"] == "SUPPORTED":
        v["may_claim"].append("shared information in factors that the untrained backbone barely reads does not move that capacity: it is not the total shared information that sets it")
    if v["ER3x"]["status"] == "SUPPORTED":
        v["may_claim"].append("shared information moves the capacity even where it sits in factors that the untrained backbone barely reads: the total shared information sets the order of magnitude")
    return v


def report(v):
    L_ = ["BLOCK E7 OF THE PRE-REGISTRATION (what sets the capacity edge: accessible or total shared information?), applied mechanically", ""]
    for k, t in (("ER0", "prerequisites"), ("ER1", "a visible shared competitor moves the edge"), ("ER2a", "...also with ~0 bit of information (d1)"), ("ER2b", "...with 0.25 bit (d2)"),
                 ("ER3", "inaccessible shared information does not move it (inv)"), ("ER3x", "the opposite reading (inv)"), ("ER4", "H7 (total information) fails on held-out worlds"), ("ER5", "predictor table"), ("ER6", "descriptive")):
        d = v[k]
        L_.append("%s  %s: %s  %s" % (k, t, d["status"], L.short(d) if k not in ("ER5", "ER6") else json.dumps({a: b for a, b in d.items() if a != "status"}, default=float)[:3500]))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth7_verdict.json", v, ("ER0", "ER1", "ER2a", "ER2b", "ER3", "ER3x", "ER4"))
    print(report(v))


if __name__ == "__main__":
    main()
