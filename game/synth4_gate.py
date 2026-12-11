"""Block E4 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E4"), applied mechanically to runs_synth/syn4_*/eval.json.

    python synth4_gate.py [--root DIR] > runs_core/synth4_report.txt          # also writes runs_core/synth4_verdict.json

Block E2: at V = 4 with the colour shared (3.0 bit of cross-view information, the background 0.43 bit) the word takes the background in 10 of 10 seeds when the background's contrast is c >= 0.5 and the colour in
15 of 15 seeds when c <= 0.25, committed within 300 steps; the registered thresholds of its size rules were missed by 0.012-0.018 and the registered product predictor failed.  E4 measures how the switch moves when the
colour's information is lowered: V = 4, the colour redrawn with probability eps in {0, 0.2, 0.4} (cross-view information 3.0, 1.22, 0.44 bit), the background at contrast c in {0.5, 0.35, 0.25, 0.18, 0.12, 0.08,
0.05}, seeds 5-9 (new), 105 runs, runs syn4_V4_e<eps percent>_c<contrast percent>_s<seed>.  f(eps, c) = the fraction of the five seeds in which the colour has the largest share phi_j in the word.
  EX1  (replication, eps = 0) c = 0.5: the background has the largest phi in >= 4 of 5 seeds; c = 0.12: the colour has the largest phi in >= 4 of 5 seeds.
  EX2  (monotone in the contrast) for each eps, f never falls by more than 0.2 from one contrast to the next lower one along c = 0.5 ... 0.05.
  EX3  (monotone in the information) for each c, f never rises by more than 0.2 when eps rises from 0 to 0.2 to 0.4.
  EX4  (information matters at fixed visibility) at c = 0.25: f(0) - f(0.4) >= 0.6.
  EX5  (visibility matters at fixed information) at eps = 0.4: f(c = 0.05) - f(c = 0.5) >= 0.6.
  EX6  (early commitment) the factor with the largest phi at step 300 equals the factor with the largest phi at step 6,000 in >= 90% of the 105 runs.
  EX8  the data-level product predictor [cross-view information x the factor's share of the pixel variance, synth_visibility.py; defined after block E2's results] names the observed top factor in more of the
       105 runs than information only (the factor with the largest cross-view information) and than visibility only (the factor with the largest pixel-variance share), each strictly.
  EX7  (estimates, descriptive; no pass or fail) for each eps the contrast c_50 at which f crosses 0.5 (linear interpolation in log c between the two grid levels; censored at the grid ends), with a 95% bootstrap
       interval over the five seeds (2,000 resamples); the pixel-variance ratio background/colour R_50 at c_50; the least-squares slope of log R_50 on log(information ratio colour/background) over the three eps
       with its bootstrap interval (slope 1 would mean equal weights on information and visibility); registered reference values of the equal-weights product predictor: c_50 = 0.2455, 0.1565, 0.0939 for eps = 0, 0.2, 0.4 (runs_core/synth4_predictions.json).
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
EPS = (0.0, 0.2, 0.4)
CONTRASTS = (0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
SEEDS = range(5, 10)
TOL = 0.2
REFERENCE_C50 = {0.0: 0.2455, 0.2: 0.1565, 0.4: 0.0939}                 # runs_core/synth4_predictions.json (SHA-256 e7d34ed1...7517), written before any E4 run


def run_name(e, c, s):
    return "syn4_V4_e%02d_c%02d_s%d" % (round(100 * e), round(100 * c), s)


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


def c50(fracs, cs=CONTRASTS):
    """contrast at which the colour fraction crosses 0.5 (cs descending); linear interpolation in log c; censored at the grid ends (returns the end value)."""
    f = list(fracs)
    for i, x in enumerate(f):
        if x >= 0.5:
            if i == 0:
                return cs[0]
            lo, hi = f[i - 1], f[i]
            t = (0.5 - lo) / (hi - lo)
            return math.exp(math.log(cs[i - 1]) + t * (math.log(cs[i]) - math.log(cs[i - 1])))
    return cs[-1]


_RATIO = {}


def pixel_ratio(c, n_grid=33):
    """bg / colour ratio of the pixel-variance shares at contrast c, interpolated (log-log) on a grid of contrasts that is computed once (the bootstrap asks for thousands of values of c)."""
    if not _RATIO:
        grid = np.exp(np.linspace(math.log(0.04), math.log(0.6), n_grid))
        _RATIO["c"] = np.log(grid)
        _RATIO["r"] = np.log([V.pixel_variance_shares(g)["bg"] / V.pixel_variance_shares(g)["colour"] for g in grid])
    return float(math.exp(np.interp(math.log(min(max(c, 0.04), 0.6)), _RATIO["c"], _RATIO["r"])))


def info_of(e):
    d = dict(S.CONDITIONS["colour_shared"])
    d["colour"] = e
    return S.cross_view_information(d)


def estimates(colour_top, n_boot=2000, seed=0):
    """colour_top[(e, c)] = list of booleans over the five seeds (same seed order in every cell)."""
    rng = np.random.default_rng(seed)

    def stat(idx):
        c5 = {e: c50([float(np.mean([colour_top[(e, c)][i] for i in idx])) for c in CONTRASTS]) for e in EPS}
        r50 = {e: pixel_ratio(c5[e]) for e in EPS}
        iratio = {e: info_of(e)["colour"] / info_of(e)["bg"] for e in EPS}
        slope = float(np.polyfit([math.log(iratio[e]) for e in EPS], [math.log(r50[e]) for e in EPS], 1)[0])
        return c5, r50, slope

    c5, r50, slope = stat(list(range(5)))
    boots = [stat(list(rng.integers(0, 5, 5))) for _ in range(n_boot)]
    out = {"c50": {str(e): c5[e] for e in EPS}, "R50": {str(e): r50[e] for e in EPS}, "slope_logR50_on_loginfo_ratio": slope, "reference_c50_equal_weights": {str(e): v for e, v in REFERENCE_C50.items()}}
    out["c50_ci95"] = {str(e): [float(np.percentile([b[0][e] for b in boots], 2.5)), float(np.percentile([b[0][e] for b in boots], 97.5))] for e in EPS}
    out["slope_ci95"] = [float(np.percentile([b[2] for b in boots], 2.5)), float(np.percentile([b[2] for b in boots], 97.5))]
    return out


def decide(root):
    runs = {(e, c): [rec(root, run_name(e, c, s)) for s in SEEDS] for e in EPS for c in CONTRASTS}
    v = {}

    def full(cells):
        return all(all(r is not None for r in runs[k]) for k in cells)

    allcells = list(runs)
    colour_top = {k: [r is not None and top(r) == "colour" for r in rs] for k, rs in runs.items()}
    f = {k: (float(np.mean(x)) if full([k]) else None) for k, x in colour_top.items()}
    # EX1
    if full([(0.0, 0.5), (0.0, 0.12)]):
        bg = sum(top(r) == "bg" for r in runs[(0.0, 0.5)])
        col = sum(top(r) == "colour" for r in runs[(0.0, 0.12)])
        v["EX1"] = {"status": "SUPPORTED" if (bg >= 4 and col >= 4) else "REFUTED", "background_top_at_c050": bg, "colour_top_at_c012": col}
    else:
        v["EX1"] = {"status": "INCOMPLETE", "why": "eps=0 cells missing"}
    # EX2, EX3
    if full(allcells):
        worst2 = max(f[(e, CONTRASTS[i])] - f[(e, CONTRASTS[i + 1])] for e in EPS for i in range(len(CONTRASTS) - 1))
        v["EX2"] = {"status": "SUPPORTED" if worst2 <= TOL + 1e-9 else "REFUTED", "largest_fall_of_f_with_lower_contrast": worst2, "f": {"eps%g" % e: [f[(e, c)] for c in CONTRASTS] for e in EPS}}
        worst3 = max(f[(EPS[j + 1], c)] - f[(EPS[j], c)] for c in CONTRASTS for j in range(len(EPS) - 1))
        v["EX3"] = {"status": "SUPPORTED" if worst3 <= TOL + 1e-9 else "REFUTED", "largest_rise_of_f_with_larger_eps": worst3}
        d4 = f[(0.0, 0.25)] - f[(0.4, 0.25)]
        v["EX4"] = {"status": "SUPPORTED" if d4 >= 0.6 else "REFUTED", "f_eps0": f[(0.0, 0.25)], "f_eps04": f[(0.4, 0.25)], "difference": d4}
        d5 = f[(0.4, 0.05)] - f[(0.4, 0.5)]
        v["EX5"] = {"status": "SUPPORTED" if d5 >= 0.6 else "REFUTED", "f_c005": f[(0.4, 0.05)], "f_c050": f[(0.4, 0.5)], "difference": d5}
        same = [top(r, 300) == top(r) for rs in runs.values() for r in rs]
        v["EX6"] = {"status": "SUPPORTED" if np.mean(same) >= 0.90 else "REFUTED", "fraction_same": float(np.mean(same)), "n_runs": len(same)}
        agree = {"information": 0, "visibility": 0, "data-level product": 0}
        n = 0
        for (e, c), rs in runs.items():
            info = info_of(e)
            sh = V.pixel_variance_shares(c)
            pred = {"information": max(FACTORS, key=lambda g: info[g]), "visibility": max(FACTORS, key=lambda g: sh[g]), "data-level product": V.predicted_winner(info, c)[0]}
            for r in rs:
                n += 1
                for k in agree:
                    agree[k] += pred[k] == top(r)
        v["EX8"] = {"status": "SUPPORTED" if (agree["data-level product"] > agree["information"] and agree["data-level product"] > agree["visibility"]) else "REFUTED", "agreement_of_%d_runs" % n: agree}
        d7 = dict(estimates(colour_top), status="ESTIMATES")
        v["EX7"] = d7
        by_cell = {}
        for (e, c), rs in runs.items():
            by_cell["eps%g c%g" % (e, c)] = {"colour_top": int(sum(colour_top[(e, c)])), "bg_top": int(sum(top(r) == "bg" for r in rs)), "mean_phi_colour": float(np.mean([r["word"]["mi_frac"]["colour"] for r in rs])),
                                            "mean_phi_bg": float(np.mean([r["word"]["mi_frac"]["bg"] for r in rs])), "mean_game_acc": float(np.mean([r["game"]["acc"] for r in rs]))}
        v["cells"] = by_cell
    else:
        for k in ("EX2", "EX3", "EX4", "EX5", "EX6", "EX7", "EX8"):
            v[k] = {"status": "INCOMPLETE", "why": "cells missing"}
    v["may_claim"], v["never_claim"] = [], ["that the information and the visibility of a factor are the only determinants", "anything about natural images from this world alone", "a new principle (feature suppression, simplicity bias and the order of learning in linear self-supervised models are known)"]
    if v["EX4"]["status"] == "SUPPORTED" and v["EX5"]["status"] == "SUPPORTED":
        v["may_claim"].append("at V = 4 the factor that the word takes depends on both the information of the competing factors and their visibility: at fixed visibility less information moves the word away from the colour, at fixed information less visibility moves it away from the background")
    if v["EX1"]["status"] == "SUPPORTED":
        v["may_claim"].append("the switch from the background to the colour at lower background contrast replicates on new seeds")
    if v["EX6"]["status"] == "SUPPORTED":
        v["may_claim"].append("the word's factor is committed within the first 300 steps in at least 90% of the runs")
    if v["EX8"]["status"] == "SUPPORTED":
        v["may_claim"].append("the equal-weights product of information and pixel-variance share names the factor better than either alone at V = 4")
    return v


def report(v):
    L = ["BLOCK E4 OF THE PRE-REGISTRATION (the exchange rate between the colour's information and the background's visibility), applied mechanically", ""]
    titles = {"EX1": "replication of the switch at eps=0", "EX2": "monotone in the contrast", "EX3": "monotone in the information", "EX4": "information matters at fixed visibility (c=0.25)",
              "EX5": "visibility matters at fixed information (eps=0.4)", "EX6": "early commitment (step 300 = step 6,000)", "EX7": "estimates of c_50 and of the exchange-rate slope", "EX8": "data-level product against information-only and visibility-only"}
    for k in ("EX1", "EX2", "EX3", "EX4", "EX5", "EX6", "EX8", "EX7"):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, titles[k], d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:800]))
    if "cells" in v:
        L += ["", "cells (colour-top / background-top of 5 seeds, mean phi_colour, mean game accuracy):"]
        for k, d in v["cells"].items():
            L.append("  %-16s colour %d  bg %d  phi_colour %.2f  acc %.3f" % (k, d["colour_top"], d["bg_top"], d["mean_phi_colour"], d["mean_game_acc"]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "synth4_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("EX1", "EX2", "EX6")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
