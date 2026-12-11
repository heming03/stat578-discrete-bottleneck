"""Block E3 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E3"), applied mechanically to runs_synth/*/eval.json and runs_synth/accessibility_e2.json.

    python synth3_gate.py [--root DIR] > runs_core/synth3_report.txt          # also writes runs_core/synth3_verdict.json

Block E1 found the class factor (shape) last to enter the word, with cross-view information of only 0.61 bit (each view redraws it with probability 0.3), and the word's earliest content (step 300) mostly the
background; at V = 4 with the colour shared the background was held in all five seeds for 6,000 steps although the colour carries 4.6 times more cross-view information in a four-symbol code.  Two questions,
registered before any E3 run (and before any E2 result was read):
 (A) Is the class factor taken when it is perfectly shared?  World W3: shape eps 0 (2.585 bit of cross-view information), colour eps 1 (unshared), position, size, background eps 0.3; V = 4, 8, 16, 64; the
     background at its original contrast (c = 1) and at c = 0.05 (block E2's manipulation); seeds 0-4; runs syn3_w3_V<V>_c100_s<seed>, syn3_w3_V<V>_c05_s<seed>.  Theory (information only, no parameter fitted):
     runs_core/synth_theory_predictions_w3.json: phi_shape 0.74 (V = 4), 1.00 (V >= 8).  phi_j = the share of factor j's entropy identified by the symbol (word.mi_frac).
  EC1  V = 8, c = 1: mean phi_shape >= 0.50 (the perfectly shared class factor is taken by an eight-symbol word).
  EC2  V = 8, c = 1: mean phi_shape <= 0.30 (it is not taken).   EC1 and EC2 exclude each other; if neither holds the result is intermediate.   (Block E1, class factor eps 0.3: 0.004)
  EC3  void unless EC2 holds; then phi_shape(V = 8, c = 0.05) - phi_shape(V = 8, c = 1) >= 0.30 (an invisible background lets the class factor in).
  EC4  V = 64, c = 1: mean phi_shape >= 0.50 (a wide word takes it).
  EC7  over the 40 W3 runs, for every factor whose phi varies by at least 0.2 over the runs (at least three must), the Spearman correlation between phi_j and the Sender backbone's change of probe bits
       relative to the untrained backbone of the same run is >= 0.50.   NOT TESTABLE if fewer than three factors vary.   (E1, exploratory: +0.60 to +0.76; E2 tests it in world W2)
  EC8  over the 20 cells V in {4, 8} x c in {1, 0.05} x seeds 0-4 the factor with the largest phi equals the winner of the product predictor [cross-view information x initial variance share of the seed and
       contrast] more often than it equals the winner of each single-factor predictor (information only: the shape; visibility only: the factor with the largest initial variance share).
 (B) Is the early commitment of a narrow word permanent?  Colour shared (block E1's world), V = 4, 18,000 and 54,000 steps, seeds 0-4; runs syn3_cs_V4_t18k_s<seed>, syn3_cs_V4_t54k_s<seed>; the 6,000-step
     runs are block E1's (syn_cs_V4_s<seed>: background 1.00 in every seed).
  EC5  (lock-in) at 54,000 steps: mean phi_bg >= 0.80 and the background has the largest phi in at least 4 of 5 seeds.
  EC6  (migration) at 54,000 steps: mean phi_colour >= 0.30.   EC5 and EC6 exclude each other (a four-symbol word carries 2 bit); if neither holds the result is intermediate.
  EC9  (descriptive, no prediction) the mean phi per factor in every cell; the Spearman correlation between the theory's phi and the mean phi over the (V, factor) cells at c = 1 and at c = 0.05; the mean
       game accuracy of every cell against the Bayes accuracy of the best code; for the long runs the mean phi of the background and the colour at 300, 1,000, 2,500, 6,000, 12,000, 18,000, 36,000 and 54,000 steps.
A rule with a missing cell is INCOMPLETE.
"""
import argparse
import json
import os

import numpy as np

import synth_data as S
from exchange_analysis import jload, spearman
from synth2_gate import inc, phi, predictors, rec, shares, top

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = list(S.FACTORS)
SEEDS = range(5)
VS = (4, 8, 16, 64)
CONTRASTS = (1.0, 0.05)


def w3_name(V, c, s):
    return "syn3_w3_V%d_%s_s%d" % (V, "c100" if c == 1.0 else "c05", s)


def dur_name(tag, s):
    return "syn3_cs_V4_%s_s%d" % (tag, s)


def decide(root):
    w3 = {(V, c): [rec(root, w3_name(V, c, s)) for s in SEEDS] for V in VS for c in CONTRASTS}
    t6 = [rec(root, "syn_cs_V4_s%d" % s) for s in SEEDS]
    t18 = [rec(root, dur_name("t18k", s)) for s in SEEDS]
    t54 = [rec(root, dur_name("t54k", s)) for s in SEEDS]
    sh = shares(root)
    v = {}

    def full(cell):
        return all(r is not None for r in cell)

    def mean_phi(cell, f):
        return float(np.mean([phi(r, f) for r in cell]))

    # EC1 / EC2
    if full(w3[(8, 1.0)]):
        m = mean_phi(w3[(8, 1.0)], "shape")
        v["EC1"] = {"status": "SUPPORTED" if m >= 0.50 else "REFUTED", "mean_phi_shape": m, "per_seed": [phi(r, "shape") for r in w3[(8, 1.0)]]}
        v["EC2"] = {"status": "SUPPORTED" if m <= 0.30 else "REFUTED", "mean_phi_shape": m, "mean_phi": {f: mean_phi(w3[(8, 1.0)], f) for f in FACTORS}}
    else:
        v["EC1"] = inc("W3, V=8, c=1 incomplete")
        v["EC2"] = inc("W3, V=8, c=1 incomplete")
    # EC3
    if v["EC2"]["status"] == "INCOMPLETE":
        v["EC3"] = inc("EC2 cell incomplete")
    elif v["EC2"]["status"] != "SUPPORTED":
        v["EC3"] = {"status": "VOID", "why": "EC2 does not hold"}
    elif full(w3[(8, 0.05)]):
        d = mean_phi(w3[(8, 0.05)], "shape") - mean_phi(w3[(8, 1.0)], "shape")
        v["EC3"] = {"status": "SUPPORTED" if d >= 0.30 else "REFUTED", "difference": d, "mean_phi_shape_c005": mean_phi(w3[(8, 0.05)], "shape")}
    else:
        v["EC3"] = inc("W3, V=8, c=0.05 incomplete")
    # EC4
    if full(w3[(64, 1.0)]):
        m = mean_phi(w3[(64, 1.0)], "shape")
        v["EC4"] = {"status": "SUPPORTED" if m >= 0.50 else "REFUTED", "mean_phi_shape": m, "mean_phi": {f: mean_phi(w3[(64, 1.0)], f) for f in FACTORS}}
    else:
        v["EC4"] = inc("W3, V=64, c=1 incomplete")
    # EC5 / EC6
    if full(t54):
        wins = sum(top(r) == "bg" for r in t54)
        mb, mc = mean_phi(t54, "bg"), mean_phi(t54, "colour")
        v["EC5"] = {"status": "SUPPORTED" if (mb >= 0.80 and wins >= 4) else "REFUTED", "mean_phi_bg": mb, "bg_largest_in_seeds": wins}
        v["EC6"] = {"status": "SUPPORTED" if mc >= 0.30 else "REFUTED", "mean_phi_colour": mc, "mean_phi": {f: mean_phi(t54, f) for f in FACTORS}}
    else:
        v["EC5"] = inc("54,000-step runs incomplete")
        v["EC6"] = inc("54,000-step runs incomplete")
    # EC7
    allw3 = [r for cell in w3.values() for r in cell]
    if all(r is not None for r in allw3):
        rhos, varying = {}, []
        for f in FACTORS:
            x = [phi(r, f) for r in allw3]
            y = [r["sender"][f]["bits"] - r["dynamics"][0]["sender"][f] for r in allw3]
            rhos[f] = spearman(x, y)
            if max(x) - min(x) >= 0.2:
                varying.append(f)
        if len(varying) < 3:
            v["EC7"] = {"status": "NOT TESTABLE", "varying_factors": varying, "spearman_by_factor": rhos}
        else:
            ok = all(rhos[f] >= 0.50 for f in varying)
            v["EC7"] = {"status": "SUPPORTED" if ok else "REFUTED", "varying_factors": varying, "spearman_by_factor": rhos, "n_runs": len(allw3)}
    else:
        v["EC7"] = inc("W3 runs incomplete")
    # EC8
    cells8 = [(V, c) for V in (4, 8) for c in CONTRASTS]
    if sh and all(full(w3[k]) for k in cells8) and all((round(c, 4), s) in sh for c in CONTRASTS for s in SEEDS):
        cvi = S.cross_view_information(S.CONDITIONS["w3_class_shared"])
        agree, n, table = {"information": 0, "salience": 0, "product": 0}, 0, {}
        for (V, c) in cells8:
            for s, r in zip(SEEDS, w3[(V, c)]):
                pr = predictors(cvi, sh[(round(c, 4), s)])
                n += 1
                for k in agree:
                    agree[k] += pr[k] == top(r)
                table.setdefault("V%d c=%s" % (V, c), []).append((top(r), pr["product"]))
        v["EC8"] = {"status": "SUPPORTED" if (agree["product"] > agree["information"] and agree["product"] > agree["salience"]) else "REFUTED", "agreement_of_%d_cells" % n: agree,
                    "observed_and_product_prediction_by_cell": table}
    else:
        v["EC8"] = inc("W3 cells or accessibility file incomplete")
    # EC9, descriptive
    d = {"status": "DESCRIPTIVE"}
    d["mean_phi"] = {"V%d c=%s" % (V, c): {f: mean_phi(w3[(V, c)], f) for f in FACTORS} for (V, c) in w3 if full(w3[(V, c)])}
    th = jload(os.path.join(root, "runs_core", "synth_theory_predictions_w3.json"))
    if th:
        for c in CONTRASTS:
            if all(full(w3[(V, c)]) for V in VS):
                a = [th["conditions"]["w3_class_shared"]["per_V"][str(V)]["phi"][f] for V in VS for f in FACTORS]
                b = [mean_phi(w3[(V, c)], f) for V in VS for f in FACTORS]
                d["spearman_with_theory_c=%s" % c] = spearman(a, b)
        d["bayes_game_accuracy_of_the_best_code"] = {str(V): th["conditions"]["w3_class_shared"]["per_V"][str(V)]["bayes_game_acc"] for V in VS}
    d["mean_game_accuracy"] = {"V%d c=%s" % (V, c): float(np.mean([r["game"]["acc"] for r in w3[(V, c)]])) for (V, c) in w3 if full(w3[(V, c)])}
    steps = (300, 1000, 2500, 6000, 12000, 18000, 36000, 54000)
    traj = {}
    for tag, cell in (("t18k", t18), ("t54k", t54)):
        if full(cell):
            traj[tag] = {}
            for st in steps:
                qs = [{q["step"]: q for q in r["dynamics"]}.get(st) for r in cell]
                if all(q is not None and "word" in q for q in qs):
                    traj[tag][str(st)] = {f: float(np.mean([q["word"]["mi_frac"][f] for q in qs])) for f in ("bg", "colour")}
    if full(t6):
        traj["t6k"] = {"6000": {f: mean_phi(t6, f) for f in ("bg", "colour")}}
    d["long_runs_word_by_step"] = traj
    v["EC9"] = d
    v["may_claim"], v["never_claim"] = [], ["that the optimal code of the theory is what a trained network finds", "anything about natural images from these worlds alone", "a new principle"]
    if v["EC2"]["status"] == "SUPPORTED":
        v["may_claim"].append("a class factor that the two views share perfectly, and that carries the most cross-view information of all factors, is not taken by an eight-symbol word")
    if v["EC1"]["status"] == "SUPPORTED":
        v["may_claim"].append("the class factor is taken by an eight-symbol word when the views share it perfectly: its late entry in block E1 came from its noise (0.61 bit of cross-view information)")
    if v["EC4"]["status"] == "SUPPORTED" and v["EC2"]["status"] == "SUPPORTED":
        v["may_claim"].append("the class factor enters only with a wide word: the narrow word does not take it, the 64-symbol word does")
    if v["EC3"]["status"] == "SUPPORTED":
        v["may_claim"].append("making the background invisible lets the perfectly shared class factor into the narrow word")
    if v["EC5"]["status"] == "SUPPORTED":
        v["may_claim"].append("the narrow word's early commitment to the background survives nine times longer training (V = 4)")
    if v["EC6"]["status"] == "SUPPORTED":
        v["may_claim"].append("with long training the informative colour displaces the background at V = 4: the early commitment is slow to reverse, not permanent")
    if v["EC7"]["status"] == "SUPPORTED":
        v["may_claim"].append("in a third world too, the backbone keeps what the word uses and erases what it does not")
    return v


def report(v):
    L = ["BLOCK E3 OF THE PRE-REGISTRATION (a perfectly shared class factor; duration of the early commitment), applied mechanically", ""]
    titles = {"EC1": "V=8, c=1: the perfectly shared class factor is taken", "EC2": "V=8, c=1: the perfectly shared class factor is not taken", "EC3": "an invisible background lets the class factor in",
              "EC4": "V=64, c=1: a wide word takes the class factor", "EC5": "V=4, 54,000 steps: the background is held (lock-in)", "EC6": "V=4, 54,000 steps: the colour displaces the background (migration)",
              "EC7": "W3: the backbone keeps what the word uses (per-factor Spearman)", "EC8": "product predictor against information-only and visibility-only", "EC9": "descriptive"}
    for k in ("EC1", "EC2", "EC3", "EC4", "EC5", "EC6", "EC7", "EC8", "EC9"):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, titles[k], d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:700]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "synth3_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("EC1", "EC4", "EC5", "EC7")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
