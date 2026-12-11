"""Block E2 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E2"), applied mechanically to runs_synth/*/eval.json and runs_synth/accessibility_e2.json.

    python synth2_gate.py [--root DIR] > runs_core/synth2_report.txt          # also writes runs_core/synth2_verdict.json

Block E1 found that the trained narrow word does not take the cleanly shared factor (colour shared, V = 4: the background in all five seeds although the colour carries 3.0 bit against 0.43 bit of cross-view
information) and that the backbone keeps what the word uses and erases what it does not.  The untrained Sender already reads the background perfectly and about 85% of the variance of its features varies with the
background (calibration on pilot seeds 100-104, never read by a rule).  Registered account (suggested by E1, tested here on new runs): the word takes the factor with the largest product (cross-view information) x
(share of the initial feature variance that varies with the factor), not the factor with the largest information.  (a) is the intervention: the background drawn at contrast c of its original contrast
(synth_data.set_bg_contrast; the background's latent information, its cross-view information and the other factors unchanged); c = 1 is block E1 (runs syn_cs_V4_s*, syn_cs_V8_s*); the new runs are
syn2_cs_V<V>_c<percent>_s<seed>, c in {0.5, 0.25, 0.1, 0.05}, V = 4, 8, seeds 0-4.  phi_j = the share of factor j's entropy identified by the symbol (word.mi_frac).
  ES1  V = 4, c = 0.05: mean phi_colour >= 0.50 and the colour has the largest phi in at least 4 of 5 seeds.    (c = 1, E1: colour 0.00, background 1.00 in every seed)
  ES2  dose-response, V = 4 and V = 8: the mean phi_colour never falls by more than 0.10 from one contrast to the next lower one along c = 1, 0.5, 0.25, 0.1, 0.05, and
       V = 4: phi_colour(0.05) - phi_colour(1) >= 0.50;  V = 8: phi_colour(0.05) >= 0.80.    (E1, c = 1, V = 8: 0.52)
  ES3  manipulation check (not a hypothesis; synth_accessibility.py on the seeds of the runs, untrained Sender, V = 4 runs): the background has the largest share of the feature variance in every seed at c = 1;
       the mean background share falls strictly along c = 1, 0.5, 0.25, 0.1, 0.05; at c = 0.05 the background share is below the colour's in every seed.   If ES3 fails, no claim about salience is made.
  ES4  V = 8, c = 0.05: mean game accuracy >= 0.045.    (E1, c = 1: 0.040 over all five seeds, 0.044 over the four seeds whose word took the colour, 0.020 in the seed that took the background; Bayes accuracy of the best code 0.062)
  ES6  over the 50 cells (V in {4, 8}) x (c in {1, 0.5, 0.25, 0.1, 0.05}) x (seeds 0-4) the factor with the largest phi equals the winner of the product predictor [(cross-view information) x (initial variance share of
       the seed and contrast)] more often than it equals the winner of each single-factor predictor (information only: the colour; salience only: the factor with the largest initial variance share).
 (b) a second world W2 (the four other factors redrawn with probability 0.5; colour shared or unshared; V = 4, 8, 16, 64; seeds 0-2; runs syn2_w2cs_V<V>_s<seed>, syn2_w2cu_V<V>_s<seed>), 24 runs:
  ES5  the backbone keeps what the word uses: for every factor the Spearman correlation, over the 24 runs, between phi_j and the Sender backbone's change of probe bits relative to the untrained backbone of the same
       run (dynamics at step 0) is >= 0.50, for at least 4 of the 5 factors.    (E1, exploratory, 70 runs: +0.60 to +0.76 for each factor)
  ES7  (descriptive, no prediction) the largest phi per cell at V = 4 and 8; whether the class factor (shape) ever enters the word in W2 (largest phi_shape over the 24 runs); the Spearman correlation between the
       theory's phi (runs_core/synth_theory_predictions_w2.json) and the mean phi over the (condition, V, factor) cells; the agreement of the three predictors in W2 at V = 4 and 8 (12 cells).
A rule with a missing cell is INCOMPLETE.
"""
import argparse
import json
import os

import numpy as np

import synth_data as S
from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = list(S.FACTORS)
SEEDS5, SEEDS3 = range(5), range(3)
CONTRASTS = (1.0, 0.5, 0.25, 0.1, 0.05)                    # from the original contrast down; 1.0 = block E1


def run_name(V, c, s):
    return "syn_cs_V%d_s%d" % (V, s) if c == 1.0 else "syn2_cs_V%d_c%02d_s%d" % (V, round(100 * c), s)


def rec(root, name):
    return jload(os.path.join(root, "runs_synth", name, "eval.json"))


def phi(r, f):
    return r["word"]["mi_frac"][f]


def top(r):
    return max(FACTORS, key=lambda f: phi(r, f))


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def shares(root):
    """{(contrast, seed): {factor: initial variance share of the Sender features}} from runs_synth/accessibility_e2.json."""
    rows = jload(os.path.join(root, "runs_synth", "accessibility_e2.json"))
    if not rows:
        return {}
    return {(round(float(r["contrast"]), 4), int(r["seed"])): r["sender"]["share"] for r in rows}


def predictors(cvi, share):
    return {"information": max(FACTORS, key=lambda f: cvi[f]), "salience": max(FACTORS, key=lambda f: share[f]), "product": max(FACTORS, key=lambda f: cvi[f] * share[f])}


def decide(root):
    cells = {(V, c): [rec(root, run_name(V, c, s)) for s in SEEDS5] for V in (4, 8) for c in CONTRASTS}
    w2 = [(cond, V, s, rec(root, "syn2_%s_V%d_s%d" % (cond, V, s))) for cond in ("w2cs", "w2cu") for V in (4, 8, 16, 64) for s in SEEDS3]
    sh = shares(root)
    v = {}

    def full(V, c):
        return all(r is not None for r in cells[(V, c)])

    def mean_phi(V, c, f="colour"):
        return float(np.mean([phi(r, f) for r in cells[(V, c)]]))

    # ES1
    if full(4, 0.05):
        wins = sum(top(r) == "colour" for r in cells[(4, 0.05)])
        v["ES1"] = {"status": "SUPPORTED" if (mean_phi(4, 0.05) >= 0.50 and wins >= 4) else "REFUTED", "mean_phi_colour": mean_phi(4, 0.05), "colour_largest_in_seeds": wins,
                    "mean_phi": {f: mean_phi(4, 0.05, f) for f in FACTORS}}
    else:
        v["ES1"] = inc("V=4, c=0.05 incomplete")
    # ES2
    if all(full(V, c) for V in (4, 8) for c in CONTRASTS):
        det, ok = {}, True
        for V in (4, 8):
            seq = [mean_phi(V, c) for c in CONTRASTS]
            drops = [seq[i] - seq[i + 1] for i in range(len(seq) - 1)]                  # positive: phi_colour fell when the contrast was lowered
            mono = max(drops) <= 0.10
            end = (seq[-1] - seq[0] >= 0.50) if V == 4 else (seq[-1] >= 0.80)
            det["V%d" % V] = {"mean_phi_colour_by_contrast": dict(zip([str(c) for c in CONTRASTS], seq)), "largest_fall": max(drops), "monotone": bool(mono), "endpoint": bool(end)}
            ok &= bool(mono) and bool(end)
        v["ES2"] = dict({"status": "SUPPORTED" if ok else "REFUTED"}, **det)
    else:
        v["ES2"] = inc("dose-response cells incomplete")
    # ES3
    need = [(c, s) for c in CONTRASTS for s in SEEDS5]
    if sh and all((round(c, 4), s) in sh for c, s in need):
        a = all(max(FACTORS, key=lambda f: sh[(1.0, s)][f]) == "bg" for s in SEEDS5)
        means = [float(np.mean([sh[(round(c, 4), s)]["bg"] for s in SEEDS5])) for c in CONTRASTS]
        b = all(means[i] > means[i + 1] for i in range(len(means) - 1))
        c05 = all(sh[(0.05, s)]["bg"] < sh[(0.05, s)]["colour"] for s in SEEDS5)
        v["ES3"] = {"status": "SUPPORTED" if (a and b and c05) else "REFUTED", "bg_largest_at_c1": bool(a), "mean_bg_share_by_contrast": dict(zip([str(c) for c in CONTRASTS], means)),
                    "strictly_falling": bool(b), "bg_below_colour_at_c005": bool(c05),
                    "mean_colour_share_by_contrast": dict(zip([str(c) for c in CONTRASTS], [float(np.mean([sh[(round(c, 4), s)]["colour"] for s in SEEDS5])) for c in CONTRASTS]))}
    else:
        v["ES3"] = inc("accessibility_e2.json missing or incomplete")
    # ES4
    if full(8, 0.05):
        acc = float(np.mean([r["game"]["acc"] for r in cells[(8, 0.05)]]))
        v["ES4"] = {"status": "SUPPORTED" if acc >= 0.045 else "REFUTED", "mean_game_accuracy": acc, "per_seed": [r["game"]["acc"] for r in cells[(8, 0.05)]]}
    else:
        v["ES4"] = inc("V=8, c=0.05 incomplete")
    # ES6
    if sh and all_cells_ready(cells, sh):
        cvi = S.cross_view_information(S.CONDITIONS["colour_shared"])
        agree = {"information": 0, "salience": 0, "product": 0}
        n, table = 0, {}
        for (V, c), rs in cells.items():
            for s, r in zip(SEEDS5, rs):
                pr = predictors(cvi, sh[(round(c, 4), s)])
                obs = top(r)
                n += 1
                for k in agree:
                    agree[k] += pr[k] == obs
                table.setdefault("V%d c=%s" % (V, c), []).append((obs, pr["product"]))
        ok = agree["product"] > agree["information"] and agree["product"] > agree["salience"]
        v["ES6"] = {"status": "SUPPORTED" if ok else "REFUTED", "agreement_of_%d_cells" % n: agree, "observed_and_product_prediction_by_cell": table}
    else:
        v["ES6"] = inc("cells or accessibility file incomplete")
    # ES5 and ES7
    if all(r is not None for _, _, _, r in w2):
        rhos, ok = {}, 0
        for f in FACTORS:
            x = [phi(r, f) for _, _, _, r in w2]
            y = [r["sender"][f]["bits"] - r["dynamics"][0]["sender"][f] for _, _, _, r in w2]
            rhos[f] = spearman(x, y)
            ok += bool(rhos[f] >= 0.50)                         # NaN (a constant column) counts as not reaching 0.50
        v["ES5"] = {"status": "SUPPORTED" if ok >= 4 else "REFUTED", "spearman_by_factor": rhos, "n_runs": len(w2)}
        tops = {}
        for cond, V, s, r in w2:
            if V in (4, 8):
                tops.setdefault("%s V=%d" % (cond, V), []).append(top(r))
        d = {"status": "DESCRIPTIVE", "max_phi_shape": float(max(phi(r, "shape") for _, _, _, r in w2)), "largest_phi_by_seed": tops}
        th = jload(os.path.join(root, "runs_core", "synth_theory_predictions_w2.json"))
        if th:
            a, b = [], []
            for cond, tc in (("w2cs", "w2_colour_shared"), ("w2cu", "w2_colour_unshared")):
                for V in (4, 8, 16, 64):
                    for f in FACTORS:
                        a.append(th["conditions"][tc]["per_V"][str(V)]["phi"][f])
                        b.append(float(np.mean([phi(r, f) for c, VV, _, r in w2 if c == cond and VV == V])))
            d["spearman_with_theory_w2"], d["n_theory_cells"] = spearman(a, b), len(a)
        if sh and all((1.0, s) in sh for s in SEEDS3):
            agree, n = {"information": 0, "salience": 0, "product": 0}, 0
            for cond, V, s, r in w2:
                if V in (4, 8):
                    cvi2 = S.cross_view_information(S.CONDITIONS["w2_colour_shared" if cond == "w2cs" else "w2_colour_unshared"])
                    pr = predictors(cvi2, sh[(1.0, s)])
                    n += 1
                    for k in agree:
                        agree[k] += pr[k] == top(r)
            d["agreement_of_%d_w2_cells" % n] = agree
        v["ES7"] = d
    else:
        v["ES5"] = inc("W2 runs incomplete")
        v["ES7"] = {"status": "DESCRIPTIVE", "why": "W2 runs incomplete"}
    v["may_claim"], v["never_claim"] = [], ["that salience at initialisation is the only cause (one intervention in two small worlds)", "that a network never finds the optimal code",
                                           "anything about natural images from these worlds alone"]
    manip = v["ES3"]["status"] == "SUPPORTED"
    if manip and v["ES1"]["status"] == "SUPPORTED" and v["ES2"]["status"] == "SUPPORTED":
        v["may_claim"].append("which factor a narrow word takes depends on how visible the factor is in the initial representation, not on its information alone: with the background's information unchanged, making it less visible moves the word to the more informative colour")
    if manip and v["ES1"]["status"] == "REFUTED" and v["ES2"]["status"] == "REFUTED":
        v["may_claim"].append("the selection of the background in E1 is not explained by its salience in the initial representation (one manipulation, one world)")
    if not manip and v["ES3"]["status"] != "INCOMPLETE":
        v["may_claim"].append("nothing about salience: the manipulation did not move the initial variance shares as registered")
    if v["ES6"]["status"] == "SUPPORTED":
        v["may_claim"].append("a product of cross-view information and initial salience predicts the word's factor better than either alone (descriptive, 50 cells)")
    if v["ES5"]["status"] == "SUPPORTED":
        v["may_claim"].append("in a second world too, the backbone keeps what the word uses and erases what it does not, run by run")
    return v


def all_cells_ready(cells, sh):
    return all(r is not None for rs in cells.values() for r in rs) and all((round(c, 4), s) in sh for c in CONTRASTS for s in SEEDS5)


def report(v):
    L = ["BLOCK E2 OF THE PRE-REGISTRATION (background-contrast dose-response and a second world), applied mechanically", ""]
    titles = {"ES1": "V=4, c=0.05: the word turns to the colour", "ES2": "dose-response of phi_colour along the contrast", "ES3": "manipulation check: the background's initial variance share",
              "ES4": "V=8, c=0.05: game accuracy", "ES5": "W2: the backbone keeps what the word uses (per-factor Spearman)", "ES6": "product predictor against information-only and salience-only",
              "ES7": "descriptive (W2)"}
    for k in ("ES1", "ES2", "ES3", "ES4", "ES5", "ES6", "ES7"):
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
    out = os.path.join(core, "synth2_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("ES1", "ES2", "ES3", "ES5")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
