"""Block H of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block H"), applied mechanically.

    python simclr_gate.py [--root DIR] > runs_core/simclr_report.txt       # also writes runs_core/simclr_verdict.json

SimCLR itself with a discrete bottleneck: the 128-d projection cut to 7 bits (sign, backward of tanh(z/2): the 'sigmoid' estimator of the game's
bit messages), temperature 0.5, 100 epochs, same backbone, optimiser and readouts as the game; full augmentation and crop-and-flip only; seeds 0-2.
Continuous SimCLR (T = 0.5) is the reference.  The question of the instructor: does the finding belong to the referential game, or to a discrete
bottleneck in contrastive learning in general?  Per cell (seed means): the Sender (= encoder) linear probe (%), and for the 7-bit codes
H(code), I(code; class), eta = I / H on the 10,000 clean test images (simclr_code_analysis.py).
  HS1  the interaction carries over: I_S = [probe(7 bits, full) - probe(7 bits, crop)] - [probe(continuous, full) - probe(continuous, crop)]
       is positive in at least 2 of the 3 seeds and its mean is positive: supported; positive in exactly one seed: unresolved; otherwise refuted.
  HS2  the exchange rate: eta of the 7-bit code under full augmentation lies in [0.12, 0.25], and under crop-only it is at most 0.67 times that:
       supported if both hold, partial if one, refuted if neither.
  HS3  tracking across objectives: Spearman(I_class, probe) >= 0.85 over the eight game cells seen so far (cell means) plus the two SimCLR code cells.
  HS4  (descriptive) the drop of continuous SimCLR under crop-only, set against the game's continuous channel (17.4 points).
"""
import argparse
import json
import os

import numpy as np

import exchange_analysis as X
from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
ETA_BAND, ETA_DROP, HS3_RHO = (0.12, 0.25), 0.67, 0.85


def names(prefix, seeds):
    return ["%s_s%d" % (prefix, s) for s in seeds]


def probe(root, name):
    r = jload(os.path.join(root, "runs", name, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def code(root, name):
    return jload(os.path.join(root, "runs_core", name, "simclr_code.json"))


def decide(root):
    seeds = (0, 1, 2)
    P = {k: [probe(root, n) for n in names(pre, seeds)] for k, pre in (("cont_full", "simclr_T0.5"), ("cont_crop", "simclr_T0.5_crop"),
                                                                       ("b7_full", "simclrb7sig"), ("b7_crop", "simclrb7sig_crop"))}
    v = {"probes": P}
    have = all(all(x is not None for x in P[k]) for k in P)
    if not have:
        v["HS1"] = {"status": "INCOMPLETE", "why": "a probe is missing: %s" % ", ".join(k for k in P if any(x is None for x in P[k]))}
    else:
        inter = [(P["b7_full"][i] - P["b7_crop"][i]) - (P["cont_full"][i] - P["cont_crop"][i]) for i in range(3)]
        npos = sum(x > 0 for x in inter)
        v["HS1"] = {"status": "SUPPORTED" if npos >= 2 and np.mean(inter) > 0 else ("UNRESOLVED" if npos == 1 else "REFUTED"), "interaction": inter, "mean": float(np.mean(inter)),
                    "drop_b7": [P["b7_full"][i] - P["b7_crop"][i] for i in range(3)], "drop_cont": [P["cont_full"][i] - P["cont_crop"][i] for i in range(3)]}
        v["HS4"] = {"drop_continuous_simclr": float(np.mean(v["HS1"]["drop_cont"])), "game_continuous_drop": 17.4}
    codes = {k: [code(root, n) for n in names(pre, seeds)] for k, pre in (("b7_full", "simclrb7sig"), ("b7_crop", "simclrb7sig_crop"))}
    if any(c is None for k in codes for c in codes[k]):
        v["HS2"] = {"status": "INCOMPLETE", "why": "simclr_code.json missing for some 7-bit run"}
        v["HS3"] = {"status": "INCOMPLETE", "why": "needs the SimCLR code cells"}
    else:
        cell = {k: {"eta": float(np.mean([c["eta"] for c in codes[k]])), "H": float(np.mean([c["H_word"] for c in codes[k]])),
                    "I": float(np.mean([c["I_class"] for c in codes[k]])), "probe": float(np.mean(P[k])), "eta_runs": [c["eta"] for c in codes[k]]} for k in codes}
        in_band = ETA_BAND[0] <= cell["b7_full"]["eta"] <= ETA_BAND[1]
        dropped = cell["b7_crop"]["eta"] <= ETA_DROP * cell["b7_full"]["eta"]
        v["HS2"] = {"status": "SUPPORTED" if in_band and dropped else ("PARTIAL" if in_band or dropped else "REFUTED"), "eta_full": cell["b7_full"]["eta"], "eta_crop": cell["b7_crop"]["eta"],
                    "ratio": cell["b7_crop"]["eta"] / cell["b7_full"]["eta"], "full_in_band": bool(in_band), "crop_at_most_two_thirds": bool(dropped), "cells": cell}
        d = X.Data(root)
        game = [X.cell_summary(d.cell(n)) for _, n in X.SEEN]
        if any(g is None for g in game):
            v["HS3"] = {"status": "INCOMPLETE", "why": "the game cells are missing"}
        else:
            I = [g["I"] for g in game] + [cell["b7_full"]["I"], cell["b7_crop"]["I"]]
            Pr = [g["probe"] for g in game] + [cell["b7_full"]["probe"], cell["b7_crop"]["probe"]]
            rho = spearman(I, Pr)
            v["HS3"] = {"status": "SUPPORTED" if rho >= HS3_RHO else "REFUTED", "spearman_I_class": rho, "n_cells": len(I)}
    claims = []
    if v["HS1"]["status"] == "SUPPORTED":
        claims.append("SimCLR with a 7-bit bottleneck loses more than continuous SimCLR when colour augmentation is removed: the interaction is not specific to the referential game")
    if v["HS2"]["status"] in ("SUPPORTED", "PARTIAL"):
        claims.append("the class information per used bit of a SimCLR code behaves as in the game (%s)" % v["HS2"]["status"].lower())
    if v["HS3"]["status"] == "SUPPORTED":
        claims.append("the Sender probe follows the code's class information across the game and SimCLR (association)")
    v["may_claim"] = claims
    v["never_claim"] = ["a new principle", "an exact mutual information (plug-in estimates)", "that SimCLR with 7 bits is a better method (it is a measuring instrument, not a competitor)"]
    return v


def report(v):
    L = ["BLOCK H OF THE PRE-REGISTRATION (SimCLR with a 7-bit bottleneck), applied mechanically", ""]
    h = v["HS1"]
    if "interaction" in h:
        L.append("HS1  interaction carries over to SimCLR: %s   I_S per seed %s, mean %+.2f  (drop of the 7-bit SimCLR %s, of continuous SimCLR %s)" % (
            h["status"], " ".join("%+.1f" % x for x in h["interaction"]), h["mean"], " ".join("%.1f" % x for x in h["drop_b7"]), " ".join("%.1f" % x for x in h["drop_cont"])))
    else:
        L.append("HS1  %s  (%s)" % (h["status"], h.get("why", "")))
    h = v["HS2"]
    if "eta_full" in h:
        L.append("HS2  exchange rate of the 7-bit SimCLR code: %s   eta full %.3f (band %.2f-%.2f: %s), crop %.3f (ratio %.2f, <= %.2f: %s)" % (
            h["status"], h["eta_full"], ETA_BAND[0], ETA_BAND[1], h["full_in_band"], h["eta_crop"], h["ratio"], ETA_DROP, h["crop_at_most_two_thirds"]))
        for k, c in h["cells"].items():
            L.append("      %-8s probe %.1f  H %.2f  I(code; class) %.3f  eta %.3f  runs %s" % (k, c["probe"], c["H"], c["I"], c["eta"], " ".join("%.3f" % x for x in c["eta_runs"])))
    else:
        L.append("HS2  %s  (%s)" % (h["status"], h.get("why", "")))
    h = v["HS3"]
    L.append("HS3  tracking across objectives: %s%s" % (h["status"], ("   Spearman(I_class, probe) %.2f over %d cells (needs >= %.2f)" % (h["spearman_I_class"], h["n_cells"], HS3_RHO)) if "spearman_I_class" in h else "  (%s)" % h.get("why", "")))
    if "HS4" in v:
        L.append("HS4  (descriptive) drop of continuous SimCLR under crop-only %.1f points; the game's continuous channel %.1f" % (v["HS4"]["drop_continuous_simclr"], v["HS4"]["game_continuous_drop"]))
    L.append("")
    L.append("Probes (%, Sender linear): " + "  ".join("%s %s" % (k, " ".join("-" if x is None else "%.1f" % x for x in xs)) for k, xs in v["probes"].items()))
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block H beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "simclr_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
