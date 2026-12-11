"""Block E12 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E12"), applied mechanically to runs_synth/syn12_*/{eval.json,codes.npy}.

    python synth12_gate.py [--root DIR] > runs_core/synth12_report.txt          # also writes runs_core/synth12_verdict.json

Does raising the utilisation of the codebook change what the word says about the class, and what the Sender's backbone makes readable, whatever raises it?  Cells: d4c (colour, position and class copied;
V = 128: the standard recipe leaves the class out), d4x (the same with the class redrawn in each view: it carries nothing across views, the negative control of side effects) and e60 (class copied, colour
redrawn with probability 0.6; V = 8: the objective prefers the class and the standard recipe uses about five symbols).  Arms: B (the recipe, usage-balance weight 0.01) and
  primary: R (the revival of block E10) and I (prototype initialisation), which passed the verification on established codes (validate_interventions.py, validate_interventions2.py);
  secondary: P3 (usage-balance weight 0.3).  P3 FAILED the utilisation part of that screen (3 of 5 d4 codes, none at V = 8), and the screen's rule would keep it out; it is included anyway, as a stated
  override of that rule, because the screen measures whether dead symbols of an established code come back (a preventive weight applied from the first step is not meant to do that, and its direct push on a
  dead symbol's own weights vanishes with the symbol's probability), its filling from the start was verified before (E10-6, block CB), and it destroyed no established code in either verification.  Its rules
  are reported as secondary.
Seeds 110-114.  Perplexity, symbols used, I(M; class) and phi_c = I(M; class) / log2 6 are exact (the symbol of each of the 5,184 clean states).  B = the Sender's linear-probe class bits.
  manipulation (arm, cell): mean perplexity(arm) >= mean perplexity(B) + 0.35 (V - mean perplexity(B)).  A cell in which an arm fails it voids the rules of that arm that use the cell.
  E12-0x (x in R, P3, I): the arm passes the manipulation in d4c, d4x and e60.
  E12-1x  d4c: paired B(x) - B(base) >= +0.5 bit, lower end of the 95% t interval above 0.
  E12-2x  d4c: mean over the five runs of |phi_c - g72(k)| <= 0.08, k the symbols the run uses (g72: the count of blocks E10/E10b with 72 competitor states); also for P1.
  E12-3x  d4x: mean paired B(x) - B(base) <= +0.15 bit (a side effect of the intervention that does not go through the shared class would show here).
  E12-4x  e60: paired I(M; class)(x) - I(M; class)(base) >= +0.25 bit, lower end above 0.
  E12-5   (secondary) e60: paired I(M; class)(R) - I(M; class)(P3) >= +0.15 bit, lower end above 0.  Eight symbols used equally often cannot carry more than 2.19 of the 2.585 bit of a uniform six-valued
          class (the minimum of the concave H(class | M) over the couplings with these margins is at a vertex, integer in 1/24, and enumerating the integer couplings gives 0.396 bit), while eight symbols with
          unequal frequencies can carry all of it; the balance weight pushes the frequencies towards uniform, the revival does not push them.
  E12-D   descriptive: every cell: symbols used, perplexity, message entropy, I(M; class), phi_c, colour share, B, I(M; b) of the learned code, game accuracy; and over all runs of d4c the Spearman
          correlation of B with the symbols used, with the perplexity and with I(M; class).
A rule with a missing run is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import numpy as np

import synthx_lib as L
from synth13_gate import exact_share
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(110, 115))
CELLS = {"d4c": 128, "d4x": 128, "e60": 8}
FILL_ARMS = ("R", "I", "P3")
SECONDARY = ("P3",)                      # reported as secondary (see the docstring)
DOSE_ARMS = ()                            # no dose arm
S_D4 = 72
FILL_FRAC, B_UP, G_BAND, SIDE, MI_UP, MECH = 0.35, 0.5, 0.08, 0.15, 0.25, 0.15


def arms_of(cell):
    return ("B",) + FILL_ARMS + (DOSE_ARMS if cell == "d4c" else ())


def name(cell, arm, s):
    return "syn12_%s_%s_s%d" % (cell, arm, s)


def entropy_of_codes(codes):
    _, c = np.unique(codes, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def run_stats(root, cell, arm, s):
    r = L.rec(root, name(cell, arm, s))
    p = os.path.join(root, "runs_synth", name(cell, arm, s), "codes.npy")
    if r is None or not os.path.exists(p):
        return None
    c = np.load(p).astype(np.int64)
    k = int(np.unique(c).size)
    H = entropy_of_codes(c)
    share = exact_share(c, "shape")
    return {"k": k, "H": H, "perplexity": float(2 ** H), "phi_c": share, "I_class": share * np.log2(6), "colour": exact_share(c, "colour"), "g": ceiling_share(k, S_D4),
            "B": L.bits(r), "I_b": L.learned_info(root, name(cell, arm, s), r["eps"], CELLS[cell]), "game": r.get("game", {}).get("acc")}


def spearman(x, y):
    def rank(z):
        z = np.asarray(z, float)
        order = np.argsort(z, kind="stable")
        out = np.empty(len(z))
        i = 0
        while i < len(z):
            j = i
            while j + 1 < len(z) and z[order[j + 1]] == z[order[i]]:
                j += 1
            out[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return out

    a, b = rank(x), rank(y)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def decide(root):
    C = {}
    for cell in CELLS:
        for arm in arms_of(cell):
            rows = [run_stats(root, cell, arm, s) for s in SEEDS]
            C[(cell, arm)] = None if any(x is None for x in rows) else rows
    v = {}
    manip = {}
    for cell, V in CELLS.items():
        for arm in arms_of(cell):
            if arm == "B" or C[(cell, arm)] is None or C[(cell, "B")] is None:
                continue
            pb = float(np.mean([x["perplexity"] for x in C[(cell, "B")]]))
            pa = float(np.mean([x["perplexity"] for x in C[(cell, arm)]]))
            manip[(cell, arm)] = {"perplexity_base": pb, "perplexity_arm": pa, "needed": pb + FILL_FRAC * (V - pb), "pass": bool(pa >= pb + FILL_FRAC * (V - pb))}
    for arm in FILL_ARMS:
        cells = [(c, arm) for c in CELLS]
        if any(C[c] is None or C[(c[0], "B")] is None for c in cells):
            v["E12-0" + arm] = L.inc("a run is missing")
        else:
            v["E12-0" + arm] = {"status": "SUPPORTED" if all(manip[c]["pass"] for c in cells) else "REFUTED", "cells": {c[0]: manip[c] for c in cells}}

    def need(cell, arm, fn):
        if C[(cell, arm)] is None or C[(cell, "B")] is None:
            return L.inc("a run of the rule is missing")
        if not manip[(cell, arm)]["pass"]:
            return {"status": "VOID", "why": "the arm failed the manipulation in cell %s" % cell}
        return fn(C[(cell, arm)], C[(cell, "B")])

    for arm in FILL_ARMS:
        v["E12-1" + arm] = need("d4c", arm, lambda a, b: L.rule_ge([x["B"] - y["B"] for x, y in zip(a, b)], B_UP, "d4c %s - B" % arm))

    def near_g(a, b):
        d = [abs(x["phi_c"] - x["g"]) for x in a]
        return {"status": "SUPPORTED" if np.mean(d) <= G_BAND else "REFUTED", "mean_abs_gap": float(np.mean(d)), "per_seed": [float(x) for x in d]}

    for arm in FILL_ARMS + DOSE_ARMS:
        v["E12-2" + arm] = need("d4c", arm, near_g)

    def side(a, b):
        d = [x["B"] - y["B"] for x, y in zip(a, b)]
        m, lo, hi = L.ci(d)
        return {"status": "SUPPORTED" if m <= SIDE else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": SIDE, "per_seed": [float(x) for x in d]}

    for arm in FILL_ARMS:
        v["E12-3" + arm] = need("d4x", arm, side)
    for arm in FILL_ARMS:
        v["E12-4" + arm] = need("e60", arm, lambda a, b: L.rule_ge([x["I_class"] - y["I_class"] for x, y in zip(a, b)], MI_UP, "e60 %s - B" % arm))
    if any(C[c] is None for c in (("e60", "R"), ("e60", "P3"))):
        v["E12-5"] = L.inc("a run of the rule is missing")
    elif not (manip.get(("e60", "R"), {}).get("pass") and manip.get(("e60", "P3"), {}).get("pass")):
        v["E12-5"] = {"status": "VOID", "why": "R or P3 failed the manipulation in e60"}
    else:
        v["E12-5"] = L.rule_ge([x["I_class"] - y["I_class"] for x, y in zip(C[("e60", "R")], C[("e60", "P3")])], MECH, "e60 R - P3")
    desc = {"status": "DESCRIPTIVE", "cells": {}, "manipulation": {"%s_%s" % k: m for k, m in manip.items()}}
    for (cell, arm), rows in C.items():
        if rows is None:
            continue
        d = {k: (None if any(x[k] is None for x in rows) else float(np.mean([x[k] for x in rows]))) for k in rows[0]}
        d["seeds"] = {k: [x[k] for x in rows] for k in ("k", "perplexity", "phi_c", "B")}
        desc["cells"]["%s_%s" % (cell, arm)] = d
    d4 = [x for arm in arms_of("d4c") if C[("d4c", arm)] is not None for x in C[("d4c", arm)]]
    if d4:
        desc["spearman_d4c_B"] = {key: spearman([x[key] for x in d4], [x["B"] for x in d4]) for key in ("k", "perplexity", "I_class")}
    v["E12-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), ["that the number of used symbols is the cause (every intervention changes more than the utilisation)", "that equal utilisation means equal semantics",
                                                   "anything beyond this synthetic world, these V and this recipe", "anything about CIFAR-10 or natural images"]
    return v


def rules():
    return ["E12-0" + a for a in FILL_ARMS] + ["E12-1" + a for a in FILL_ARMS] + ["E12-2" + a for a in FILL_ARMS + DOSE_ARMS] + ["E12-3" + a for a in FILL_ARMS] + ["E12-4" + a for a in FILL_ARMS] + ["E12-5"]


def claims(v):
    st = {k: v[k]["status"] for k in rules()}
    out = []
    tag = lambda arm: "%s (secondary)" % arm if arm in SECONDARY else arm
    if st["E12-5"] == "SUPPORTED":
        out.append("(secondary) at V = 8 the revival carries at least 0.15 bit more of the class than the strong balance weight: filling the codebook is not one quantity")
    elif st["E12-5"] == "REFUTED":
        out.append("(secondary) at V = 8 the revival does not carry 0.15 bit more of the class than the strong balance weight")
    for arm in FILL_ARMS:
        if st["E12-1" + arm] == "SUPPORTED" and st["E12-3" + arm] == "SUPPORTED":
            out.append("filling the codebook with %s raises the backbone's class bits where the class is shared and not (beyond 0.15 bit) where it is not" % tag(arm))
        elif st["E12-1" + arm] == "SUPPORTED" and st["E12-3" + arm] == "REFUTED":
            out.append("%s raises the backbone's class bits where the class is shared, but also where it is not: its gain cannot be attributed to the word using the shared class" % tag(arm))
        if st["E12-4" + arm] == "SUPPORTED":
            out.append("where the objective prefers the class at V = 8, filling the codebook with %s raises the word's class information" % tag(arm))
        elif st["E12-4" + arm] == "REFUTED":
            out.append("at V = 8, filling the codebook with %s does not raise the word's class information by 0.25 bit" % tag(arm))
    near = [a for a in FILL_ARMS + DOSE_ARMS if st["E12-2" + a] == "SUPPORTED"]
    far = [a for a in FILL_ARMS + DOSE_ARMS if st["E12-2" + a] == "REFUTED"]
    if near:
        out.append("the filled word's class share is within 0.08 of g for: " + ", ".join(near))
    if far:
        out.append("the filled word's class share misses g by more than 0.08 for: " + ", ".join(far))
    return out


def report(v):
    out = ["BLOCK E12 OF THE PRE-REGISTRATION (does the way the codebook is filled change what the word and the backbone say about the class?), applied mechanically", ""]
    for k in rules():
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out.append("")
    out.append("manipulation (mean perplexity: base -> arm, needed):")
    for k, m in v["E12-D"]["manipulation"].items():
        out.append("  %-8s %6.1f -> %6.1f (needed %6.1f) %s" % (k, m["perplexity_base"], m["perplexity_arm"], m["needed"], "pass" if m["pass"] else "FAIL"))
    out.append("E12-D  every cell (means over the five seeds)")
    for key, c in v["E12-D"]["cells"].items():
        out.append("  %-8s used %6.1f perplexity %6.1f H %.2f  I_class %.2f phi_c %.3f (g %.3f) colour %.3f  class bits %.2f  I_b %s  game %s" % (
            key, c["k"], c["perplexity"], c["H"], c["I_class"], c["phi_c"], c["g"], c["colour"], c["B"], "-" if c["I_b"] is None else "%.2f" % c["I_b"], "-" if c["game"] is None else "%.4f" % c["game"]))
    if "spearman_d4c_B" in v["E12-D"]:
        out.append("  d4c runs, Spearman correlation of the class bits with: " + ", ".join("%s %s" % (a, "-" if b is None else "%.2f" % b) for a, b in v["E12-D"]["spearman_d4c_B"].items()))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth12_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()
