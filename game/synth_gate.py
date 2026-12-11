"""Block E1 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Hypotheses and rules"), applied mechanically to runs_synth/*/eval.json.

    python synth_gate.py [--root DIR] > runs_core/synth_report.txt          # also writes runs_core/synth_verdict.json

Notation.  phi_j = the share of factor j's entropy identified by the test-time symbol (eval.json word.mi_frac: excess plug-in mutual information over log2 K_j); b_j = the Sender backbone's
linear-probe bits about factor j; floor_j = the same for the untrained backbone of the same seed (dynamics[0]); factors: shape (the class), colour, pos, scale, bg.  Conditions: CS = colour
shared (eps_colour = 0), CU = colour unshared (eps_colour = 1), the other four factors noisy (eps = 0.3) in both.  Cells are means over seeds 0-4 (seeds 0-2 for ResNet-18); seed 100 (pilot) is
never read.  Theory: runs_core/synth_theory_predictions.json (computed before any confirmatory run).
  SE1  CS, V = 8: mean phi_colour >= 0.60, mean phi_shape <= 0.15, and colour has the largest phi in at least 4 of 5 seeds.   (theory: colour 1.0, shape 0)
  SE2  CU, V = 8: mean phi_colour <= 0.10 and the sum of the other four mean phi >= 0.50.   (theory: colour 0)
  SE3  CS: the number of non-colour factors with mean phi >= 0.25 is 0 at V = 8 and >= 1 at V = 256, and Spearman(V, sum of the non-colour mean phi) over V in {8, 16, 32, 64, 128, 256} >= 0.8.
  SE3b (theory-specific, reported, not part of any claim) the number of non-colour factors with mean phi >= 0.25 at V = 256 is >= 2 (theory: position .84 and shape .44).
  SE4  mean phi_shape(CU, V = 64) - mean phi_shape(CS, V = 64) >= 0.30.   (theory: 1.00 - 0.15)
  SE5  interaction on the backbone's class information at V = 64: D = [b_shape(CU) - b_shape(CS)] at V = 64 minus the same difference for the continuous channel, paired by seed index:
       mean D >= 0.15 bit and D > 0 in at least 4 of 5 seeds.
  SE6  dose-response at V = 8 (eps_colour in {0, 0.2, 0.5, 0.8, 1}): the mean phi_colour never rises by more than 0.10 when eps_colour increases, phi_colour(0) - phi_colour(1) >= 0.50,
       phi_colour(0.2) >= 0.40 and phi_colour(0.5) <= 0.30.   (theory: a step: the code switches from colour to position between 0.2 and 0.5; a rank correlation would be capped at -0.87 by the two plateaus)
  SE7  duration: for CS at V = 8, |mean phi_colour (18,000 steps) - mean phi_colour (6,000 steps)| <= 0.15.
  SE8  (suggested by the pilot, tested on new seeds) erasure by a narrow channel relative to the untrained floor: CS, V = 8: mean (b_colour - floor_colour) >= 1.0 bit and mean (b_bg - floor_bg) <= -1.0 bit in at
       least 4 of 5 seeds; CS, continuous: mean (b_bg - floor_bg) >= -0.3 bit.
  SE9  ResNet-18 backbone (seeds 0-2), CS V = 8: mean phi_colour >= 0.50 and mean phi_shape <= 0.20.
  SE10 agreement with the theory: Spearman between the theory's phi and the experiment's mean phi over the 70 cells (CS and CU, V in {4, 8, 16, 32, 64, 128, 256}, five factors) >= 0.60.
A rule whose cells are incomplete is INCOMPLETE; nothing is claimed from it.
"""
import argparse
import json
import math
import os

import numpy as np

import synth_data as S
from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = list(S.FACTORS)
VS = (4, 8, 16, 32, 64, 128, 256)
SEEDS5, SEEDS3 = range(5), range(3)
DOSES = ("0.2", "0.5", "0.8")
T975 = {2: 4.303, 4: 2.776}


def rec(root, name):
    return jload(os.path.join(root, "runs_synth", name, "eval.json"))


def cell(root, prefix, seeds=SEEDS5):
    return [rec(root, "%s_s%d" % (prefix, s)) for s in seeds]


def full(c):
    return all(x is not None for x in c)


def phi_mean(c, f):
    return float(np.mean([x["word"]["mi_frac"][f] for x in c]))


def ci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = T975.get(n - 1, 2.0) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def decide(root):
    theory = jload(os.path.join(root, "runs_core", "synth_theory_predictions.json"))
    cs = {v: cell(root, "syn_cs_V%d" % v) for v in VS}
    cu = {v: cell(root, "syn_cu_V%d" % v) for v in VS}
    cs_c, cu_c = cell(root, "syn_cs_cont"), cell(root, "syn_cu_cont")
    dose = {d: cell(root, "syn_d%s_V8" % d) for d in DOSES}
    long_cs = cell(root, "syn_cs_V8_long")
    rn = cell(root, "rn_cs_V8", SEEDS3)
    v = {"cells": {}}
    out = {}

    # SE1
    if full(cs[8]):
        ph = {f: phi_mean(cs[8], f) for f in FACTORS}
        win = sum(max(FACTORS, key=lambda f: x["word"]["mi_frac"][f]) == "colour" for x in cs[8])
        ok = ph["colour"] >= 0.60 and ph["shape"] <= 0.15 and win >= 4
        out["SE1"] = {"status": "SUPPORTED" if ok else "REFUTED", "phi": ph, "colour_largest_in_seeds": win}
    else:
        out["SE1"] = inc("CS V=8 incomplete")
    # SE2
    if full(cu[8]):
        ph = {f: phi_mean(cu[8], f) for f in FACTORS}
        other = sum(ph[f] for f in FACTORS if f != "colour")
        ok = ph["colour"] <= 0.10 and other >= 0.50
        out["SE2"] = {"status": "SUPPORTED" if ok else "REFUTED", "phi": ph, "sum_other": other}
    else:
        out["SE2"] = inc("CU V=8 incomplete")
    # SE3
    if all(full(cs[x]) for x in (8, 16, 32, 64, 128, 256)):
        non = {x: {f: phi_mean(cs[x], f) for f in FACTORS if f != "colour"} for x in (8, 16, 32, 64, 128, 256)}
        n8 = sum(p >= 0.25 for p in non[8].values())
        n256 = sum(p >= 0.25 for p in non[256].values())
        sums = [sum(non[x].values()) for x in (8, 16, 32, 64, 128, 256)]
        rho = spearman([8, 16, 32, 64, 128, 256], sums)
        out["SE3"] = {"status": "SUPPORTED" if (n8 == 0 and n256 >= 1 and rho >= 0.8) else "REFUTED", "n_noncolour_at_V8": n8, "n_noncolour_at_V256": n256, "sums": sums, "spearman": rho,
                      "SE3b_two_or_more_at_V256": bool(n256 >= 2)}
    else:
        out["SE3"] = inc("CS cells V = 8..256 incomplete")
    # SE4
    if full(cs[64]) and full(cu[64]):
        d = phi_mean(cu[64], "shape") - phi_mean(cs[64], "shape")
        out["SE4"] = {"status": "SUPPORTED" if d >= 0.30 else "REFUTED", "difference": d, "phi_shape_CU": phi_mean(cu[64], "shape"), "phi_shape_CS": phi_mean(cs[64], "shape")}
    else:
        out["SE4"] = inc("V=64 cells incomplete")
    # SE5
    if all(full(c) for c in (cs[64], cu[64], cs_c, cu_c)):
        dd = [(cu[64][i]["sender"]["shape"]["bits"] - cs[64][i]["sender"]["shape"]["bits"]) - (cu_c[i]["sender"]["shape"]["bits"] - cs_c[i]["sender"]["shape"]["bits"]) for i in SEEDS5]
        m = float(np.mean(dd))
        out["SE5"] = {"status": "SUPPORTED" if (m >= 0.15 and sum(x > 0 for x in dd) >= 4) else "REFUTED", "D": dd, "mean": m, "interval": ci(dd)[1:]}
    else:
        out["SE5"] = inc("V=64 or continuous cells incomplete")
    # SE6
    if all(full(c) for c in (cs[8], cu[8], *dose.values())):
        eps = [0.0, 0.2, 0.5, 0.8, 1.0]
        ph = [phi_mean(cs[8], "colour")] + [phi_mean(dose[d], "colour") for d in DOSES] + [phi_mean(cu[8], "colour")]
        rise = max(ph[i + 1] - ph[i] for i in range(len(ph) - 1))
        ok = rise <= 0.10 and ph[0] - ph[-1] >= 0.50 and ph[1] >= 0.40 and ph[2] <= 0.30
        out["SE6"] = {"status": "SUPPORTED" if ok else "REFUTED", "eps": eps, "phi_colour": ph, "largest_rise": rise}
    else:
        out["SE6"] = inc("dose cells incomplete")
    # SE7
    if full(cs[8]) and full(long_cs):
        d = abs(phi_mean(long_cs, "colour") - phi_mean(cs[8], "colour"))
        out["SE7"] = {"status": "SUPPORTED" if d <= 0.15 else "REFUTED", "difference": d, "phi_colour_6000": phi_mean(cs[8], "colour"), "phi_colour_18000": phi_mean(long_cs, "colour")}
    else:
        out["SE7"] = inc("duration cells incomplete")
    # SE8
    if full(cs[8]) and full(cs_c):
        gain = [x["sender"]["colour"]["bits"] - x["dynamics"][0]["sender"]["colour"] for x in cs[8]]
        bgd = [x["sender"]["bg"]["bits"] - x["dynamics"][0]["sender"]["bg"] for x in cs[8]]
        bgc = float(np.mean([x["sender"]["bg"]["bits"] - x["dynamics"][0]["sender"]["bg"] for x in cs_c]))
        ok = float(np.mean(gain)) >= 1.0 and float(np.mean(bgd)) <= -1.0 and sum(b <= -1.0 for b in bgd) >= 4 and bgc >= -0.3
        out["SE8"] = {"status": "SUPPORTED" if ok else "REFUTED", "colour_gain_V8": float(np.mean(gain)), "bg_change_V8": float(np.mean(bgd)), "bg_change_V8_per_seed": bgd, "bg_change_continuous": bgc}
    else:
        out["SE8"] = inc("CS V=8 or continuous incomplete")
    # SE9
    if full(rn):
        ph = {f: phi_mean(rn, f) for f in FACTORS}
        out["SE9"] = {"status": "SUPPORTED" if (ph["colour"] >= 0.50 and ph["shape"] <= 0.20) else "REFUTED", "phi": ph}
    else:
        out["SE9"] = inc("ResNet-18 cells incomplete")
    # SE10
    if theory and all(full(cs[x]) and full(cu[x]) for x in VS):
        a, b = [], []
        for cond, cells in (("colour_shared", cs), ("colour_unshared", cu)):
            for x in VS:
                for f in FACTORS:
                    a.append(theory["conditions"][cond]["per_V"][str(x)]["phi"][f])
                    b.append(phi_mean(cells[x], f))
        rho = spearman(a, b)
        out["SE10"] = {"status": "SUPPORTED" if rho >= 0.60 else "REFUTED", "spearman": rho, "n_cells": len(a)}
    else:
        out["SE10"] = inc("theory file or cells incomplete")
    # SE10b (supplementary, not a registered rule): the same agreement statistic against the corrected theory v2 (synth_theory_predictions_v2.json, computed after the confirmatory runs had started but before any of their
    # results was examined: the search of v1 was found to stop below the best separable code at V >= 16; see MECHANISM_EXPERIMENTS.md)
    th2 = jload(os.path.join(root, "runs_core", "synth_theory_predictions_v2.json"))
    if th2 and all(full(cs[x]) and full(cu[x]) for x in VS):
        a2, b2 = [], []
        for cond, cells in (("colour_shared", cs), ("colour_unshared", cu)):
            for x in VS:
                for f in FACTORS:
                    a2.append(th2["conditions"][cond]["per_V"][str(x)]["phi"][f])
                    b2.append(phi_mean(cells[x], f))
        out["SE10b"] = {"status": "SUPPLEMENTARY", "spearman_v2": spearman(a2, b2), "n_cells": len(a2)}
    v.update(out)
    v["may_claim"], v["never_claim"] = [], ["that the optimal code of the theory is what a trained network finds (the theory is a numerical optimum of a stated objective)", "anything about natural images from this world alone", "a new principle: the pattern is the augmentation-invariance and information-bottleneck picture in a controlled setting"]
    if out["SE1"]["status"] == "SUPPORTED" and out["SE2"]["status"] == "SUPPORTED":
        v["may_claim"].append("in a world with known factors the one-word channel selects the cleanly shared factor and not the unshared one")
    if out["SE3"]["status"] == "SUPPORTED":
        v["may_claim"].append("raising the capacity admits further factors, as the finite-alphabet theory orders them")
    if out["SE8"]["status"] == "SUPPORTED":
        v["may_claim"].append("a narrow channel erases from its backbone what it does not use, a wide one does not")
    return v


def report(v):
    L = ["BLOCK E1 OF THE PRE-REGISTRATION (synthetic factorised world), applied mechanically", ""]
    titles = {"SE1": "CS V=8: the word selects the clean shared colour", "SE2": "CU V=8: the unshared colour is not selected", "SE3": "CS: capacity admits further factors",
              "SE4": "the class factor enters at V=64 when the colour is unshared", "SE5": "interaction on the backbone's class bits at V=64", "SE6": "dose-response of the colour share (V=8)",
              "SE7": "selection stable under 3x training", "SE8": "erasure relative to the floor (narrow vs continuous)", "SE9": "ResNet-18 replication", "SE10": "agreement with the finite-alphabet theory (v1, as registered)", "SE10b": "agreement with the corrected theory v2 (supplementary)"}
    for k in ("SE1", "SE2", "SE3", "SE4", "SE5", "SE6", "SE7", "SE8", "SE9", "SE10", "SE10b"):
        if k not in v:
            continue
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, titles[k], d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:420]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "synth_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("SE1", "SE2", "SE3", "SE4", "SE5", "SE6", "SE7", "SE8", "SE9", "SE10")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
