"""Block E5 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E5"), applied mechanically to runs_synth/syn5_*/eval.json and runs_synth/accessibility_e5.json.

    python synth5_gate.py [--root DIR] > runs_core/synth5_report.txt          # also writes runs_core/synth5_verdict.json

Block E3: a class factor that the two views share perfectly (2.585 bit) was not taken by an eight-symbol word when position (0.82 bit) and background (0.43 bit) competed (phi_shape 0.004), and it is the least
visible factor (0.01% of the pixel variance).  E5 asks whether it is taken when every competitor is invisible or uninformative.  World W5: shape eps 0, colour and position eps 1 (no cross-view information), size
and background eps 0.3 (0.32 and 0.43 bit); V = 4 and 8; the background at contrast c in {1, 0.1, 0.05, 0.03, 0.02, 0.01}; seeds 10-14 (new); 60 runs syn5_V<V>_c<contrast percent>_s<seed>; theory
(information only): runs_core/synth_theory_predictions_w5.json, phi_shape 0.74 at V = 4 and 1.00 at V = 8.
  EQ1  V = 8, c = 1: mean phi_shape <= 0.30 (the class factor is not taken while the background is visible).   (E3, W3: 0.004)
  EQ2  V = 8, c = 0.01: mean phi_shape >= 0.50 (it is taken when every competitor is invisible or uninformative).
  EQ3  for V = 4 and V = 8 the mean phi_shape never falls by more than 0.10 from one contrast to the next lower one along c = 1, 0.1, 0.05, 0.03, 0.02, 0.01.
  EQ4  V = 4, c = 0.01: the class factor has the largest phi in at least 4 of 5 seeds.
  EQ5  over the 60 runs the NETWORK-level product predictor [cross-view information x the initial feature-variance share of the seed's untrained Sender, accessibility_e5.json] names the observed top factor in more
       runs than the PIXEL-level product predictor [cross-view information x the share of the pixel variance, synth_visibility.py; it keeps the background until c = 0.011] and than information-only (the class
       factor), each strictly.
  EQ6  (descriptive) the cell means; the contrast at which the mean phi_shape first reaches 0.50 (interpolation in log c; None if never) for V = 4 and 8; the game accuracy against the Bayes accuracy of the best
       known code; the share of runs whose top factor at step 300 is the top factor at step 6,000.
A rule with a missing cell is INCOMPLETE.
"""
import argparse
import json
import math
import os

import numpy as np

import synth_data as S
import synth_visibility as V
from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = list(S.FACTORS)
CONTRASTS = (1.0, 0.1, 0.05, 0.03, 0.02, 0.01)
VS = (4, 8)
SEEDS = range(10, 15)


def run_name(V_, c, s):
    return "syn5_V%d_c%02d_s%d" % (V_, round(100 * c), s)


def rec(root, name):
    return jload(os.path.join(root, "runs_synth", name, "eval.json"))


def top(r, step=None):
    if step is None:
        ph = r["word"]["mi_frac"]
    else:
        q = {d["step"]: d for d in r["dynamics"] if "word" in d}.get(step)
        if q is None:
            return None
        ph = q["word"]["mi_frac"]
    return max(FACTORS, key=lambda f: ph[f])


def net_shares(root):
    rows = jload(os.path.join(root, "runs_synth", "accessibility_e5.json"))
    if not rows:
        return {}
    return {(round(float(r["contrast"]), 4), int(r["seed"])): r["sender"]["share"] for r in rows}


def first_crossing(means, level=0.5):
    """contrast (interpolated in log c) at which a series over CONTRASTS (descending) first reaches `level`; None if it never does."""
    for i, x in enumerate(means):
        if x >= level:
            if i == 0:
                return CONTRASTS[0]
            lo, hi = means[i - 1], means[i]
            t = (level - lo) / (hi - lo)
            return math.exp(math.log(CONTRASTS[i - 1]) + t * (math.log(CONTRASTS[i]) - math.log(CONTRASTS[i - 1])))
    return None


def decide(root):
    runs = {(V_, c): [rec(root, run_name(V_, c, s)) for s in SEEDS] for V_ in VS for c in CONTRASTS}
    sh = net_shares(root)
    info = S.cross_view_information(S.CONDITIONS["w5_class_only"])
    v = {}

    def full(cells):
        return all(all(r is not None for r in runs[k]) for k in cells)

    def mean_phi(k, f="shape"):
        return float(np.mean([r["word"]["mi_frac"][f] for r in runs[k]]))

    if full([(8, 1.0)]):
        m = mean_phi((8, 1.0))
        v["EQ1"] = {"status": "SUPPORTED" if m <= 0.30 else "REFUTED", "mean_phi_shape": m, "mean_phi": {f: mean_phi((8, 1.0), f) for f in FACTORS}}
    else:
        v["EQ1"] = {"status": "INCOMPLETE", "why": "V=8, c=1 incomplete"}
    if full([(8, 0.01)]):
        m = mean_phi((8, 0.01))
        v["EQ2"] = {"status": "SUPPORTED" if m >= 0.50 else "REFUTED", "mean_phi_shape": m, "mean_phi": {f: mean_phi((8, 0.01), f) for f in FACTORS}}
    else:
        v["EQ2"] = {"status": "INCOMPLETE", "why": "V=8, c=0.01 incomplete"}
    if full(list(runs)):
        series = {V_: [mean_phi((V_, c)) for c in CONTRASTS] for V_ in VS}
        worst = max(series[V_][i] - series[V_][i + 1] for V_ in VS for i in range(len(CONTRASTS) - 1))        # positive: phi_shape fell when the contrast was lowered
        v["EQ3"] = {"status": "SUPPORTED" if worst <= 0.10 + 1e-9 else "REFUTED", "largest_fall_with_lower_contrast": float(worst), "mean_phi_shape_by_contrast": {"V%d" % V_: series[V_] for V_ in VS}}
        wins = sum(top(r) == "shape" for r in runs[(4, 0.01)])
        v["EQ4"] = {"status": "SUPPORTED" if wins >= 4 else "REFUTED", "class_factor_largest_in_seeds": wins}
    else:
        for k in ("EQ3", "EQ4"):
            v[k] = {"status": "INCOMPLETE", "why": "cells missing"}
    if sh and full(list(runs)) and all((round(c, 4), s) in sh for c in CONTRASTS for s in SEEDS):
        agree = {"network-level product": 0, "pixel-level product": 0, "information": 0}
        n = 0
        table = {}
        for (V_, c), rs in runs.items():
            pix = V.predicted_winner(info, c)[0]
            for s, r in zip(SEEDS, rs):
                share = sh[(round(c, 4), s)]
                pred = {"network-level product": max(FACTORS, key=lambda f: info[f] * share[f]), "pixel-level product": pix, "information": max(FACTORS, key=lambda f: info[f])}
                n += 1
                for k in agree:
                    agree[k] += pred[k] == top(r)
                table.setdefault("V%d c=%s" % (V_, c), []).append((top(r), pred["network-level product"]))
        ok = agree["network-level product"] > agree["pixel-level product"] and agree["network-level product"] > agree["information"]
        v["EQ5"] = {"status": "SUPPORTED" if ok else "REFUTED", "agreement_of_%d_runs" % n: agree, "observed_and_network_product_by_cell": table}
    else:
        v["EQ5"] = {"status": "INCOMPLETE", "why": "cells or accessibility_e5.json incomplete"}
    d = {"status": "DESCRIPTIVE"}
    if full(list(runs)):
        d["mean_phi"] = {"V%d c=%s" % (V_, c): {f: mean_phi((V_, c), f) for f in FACTORS} for (V_, c) in runs}
        d["contrast_at_which_phi_shape_reaches_0.5"] = {"V%d" % V_: first_crossing([mean_phi((V_, c)) for c in CONTRASTS]) for V_ in VS}
        th = jload(os.path.join(root, "runs_core", "synth_theory_predictions_w5.json"))
        if th:
            d["bayes_game_accuracy_of_the_best_code"] = {str(V_): th["conditions"]["w5_class_only"]["per_V"][str(V_)]["bayes_game_acc"] for V_ in VS}
        d["mean_game_accuracy"] = {"V%d c=%s" % (V_, c): float(np.mean([r["game"]["acc"] for r in runs[(V_, c)]])) for (V_, c) in runs}
        same = [top(r, 300) == top(r) for rs in runs.values() for r in rs]
        d["fraction_top_at_step_300_equals_final"] = float(np.mean(same))
    v["EQ6"] = d
    v["may_claim"], v["never_claim"] = [], ["that a trained network never takes the class factor when it competes with visible factors (E3)", "anything about natural images from this world alone", "a new principle"]
    if v["EQ1"]["status"] == "SUPPORTED" and v["EQ2"]["status"] == "SUPPORTED":
        v["may_claim"].append("the class factor, perfectly shared and the most informative, loses the competition for a narrow word while the background is visible and wins it when every competitor is invisible or uninformative: it is not unlearnable, it is outcompeted")
    if v["EQ5"]["status"] == "SUPPORTED":
        v["may_claim"].append("the factor that a narrow word takes is better predicted by information times the untrained network's feature-variance share than by information times the pixel-variance share or by information alone")
    return v


def report(v):
    L = ["BLOCK E5 OF THE PRE-REGISTRATION (the class factor against invisible or uninformative competitors), applied mechanically", ""]
    titles = {"EQ1": "V=8, c=1: the class factor is not taken", "EQ2": "V=8, c=0.01: the class factor is taken", "EQ3": "monotone in the contrast", "EQ4": "V=4, c=0.01: the class factor largest in >= 4 of 5 seeds",
              "EQ5": "network-level product against pixel-level product and information-only", "EQ6": "descriptive"}
    for k in ("EQ1", "EQ2", "EQ3", "EQ4", "EQ5", "EQ6"):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, titles[k], d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:800]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "synth5_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("EQ1", "EQ2", "EQ3")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
