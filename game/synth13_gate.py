"""Block E13 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E13"), applied mechanically to runs_synth/syn13_*/{eval.json,codes.npy}.

    python synth13_gate.py [--root DIR] > runs_core/synth13_report.txt          # also writes runs_core/synth13_verdict.json

A held-out test of the count g of blocks E10/E10b on a configuration of factors that no block has run: the class, the colour and the SIZE copied into both views, the position redrawn, the background with noise
0.3 (world w7_inv_s with --eps bg=0.3).  g_S(k) = the largest class share that a code of k symbols can give the class while keeping S joint competitor states exactly (synth10b_predictions.ceiling_share).
Two readings of 'the competitors': every copied non-class factor (colour x size, S = 24; the assumption of g) or only the readable one (colour, S = 8; size is barely readable by an untrained backbone).
With V = 48 and 96 the two predictions differ by at least 0.25.  Arms: B (the recipe) and R (the revival of block E10, which fills the codebook); seeds 120-124.
  E13-0 manipulation: every R run uses at least 0.9 V symbols on the 5,184 clean states.  A failure voids E13-1 to E13-3.
  E13-1 g with all copied competitors, V = 48: mean over the R runs of |phi_c - g24(k)| <= 0.10 (k = symbols used; phi_c = exact class share).
  E13-2 the same at V = 96.
  E13-3 the class gets more than that account allows: at V = 48 and at V = 96 the mean over the R runs of phi_c - g24(k) >= +0.10.
  E13-D descriptive: per cell k, phi_c, g24(k), g8(k), the exact colour, size and background shares, the Sender's class bits, game accuracy.
A rule with a missing run is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import numpy as np
import torch

import synth_data as S
import synthx_lib as L
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(120, 125))
VS = (48, 96)
ARMS = ("B", "R")
S_ALL, S_COL = 24, 8
FILL, BAND, MORE = 0.9, 0.10, 0.10
RULES = ("E13-0", "E13-1", "E13-2", "E13-3")


F = S.state_to_factors(torch.arange(S.N_STATES)).numpy()          # the 5,184 clean states, columns in the order of S.FACTORS


def entropy_bits(labels):
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def exact_share(codes, factor):
    """I(M; factor) / log2(size of the factor) over the clean latent states (the formula of synth10b_gate.exact_share, here for every factor)"""
    f = F[:, S.FACTORS.index(factor)]
    _, m = np.unique(codes, return_inverse=True)
    size = S.SIZES[factor]
    return (entropy_bits(m) + entropy_bits(f) - entropy_bits(m * size + f)) / np.log2(size)


def name(V, arm, s):
    return "syn13_cs_V%d_%s_s%d" % (V, arm, s)


def run_stats(root, V, arm, s):
    r = L.rec(root, name(V, arm, s))
    p = os.path.join(root, "runs_synth", name(V, arm, s), "codes.npy")
    if r is None or not os.path.exists(p):
        return None
    c = np.load(p).astype(np.int64)
    k = int(np.unique(c).size)
    return {"k": k, "phi_c": exact_share(c, "shape"), "colour": exact_share(c, "colour"), "scale": exact_share(c, "scale"), "bg": exact_share(c, "bg"),
            "g_all": ceiling_share(k, S_ALL), "g_colour": ceiling_share(k, S_COL), "B": L.bits(r), "game": r.get("game", {}).get("acc")}


def decide(root):
    C = {}
    for V in VS:
        for arm in ARMS:
            rows = [run_stats(root, V, arm, s) for s in SEEDS]
            C[(V, arm)] = None if any(x is None for x in rows) else rows
    v = {}
    need_r = [(V, "R") for V in VS]
    failed = [V for V, _ in need_r if C[(V, "R")] is not None and not all(x["k"] >= FILL * V for x in C[(V, "R")])]
    if any(C[c] is None for c in need_r):
        v["E13-0"] = L.inc("an R run is missing")
    else:
        v["E13-0"] = {"status": "SUPPORTED" if not failed else "REFUTED", "failed_V": failed, "k_min": {str(V): min(x["k"] for x in C[(V, "R")]) for V in VS}}

    def guard(Vs, fn):
        if any(C[(V, "R")] is None for V in Vs):
            return L.inc("an R run of the rule is missing")
        if any(V in failed for V in Vs):
            return {"status": "VOID", "why": "the manipulation check failed at a V of this rule"}
        return fn()

    def within(V):
        d = [abs(x["phi_c"] - x["g_all"]) for x in C[(V, "R")]]
        return {"status": "SUPPORTED" if np.mean(d) <= BAND else "REFUTED", "mean_abs_gap": float(np.mean(d)), "per_seed": [float(x) for x in d]}

    v["E13-1"] = guard([48], lambda: within(48))
    v["E13-2"] = guard([96], lambda: within(96))

    def more():
        means = {str(V): float(np.mean([x["phi_c"] - x["g_all"] for x in C[(V, "R")]])) for V in VS}
        return {"status": "SUPPORTED" if all(m >= MORE for m in means.values()) else "REFUTED", "mean_excess": means}

    v["E13-3"] = guard(list(VS), more)
    desc = {"status": "DESCRIPTIVE", "cells": {}}
    for (V, arm), rows in C.items():
        if rows is None:
            continue
        cell = {k: (None if any(x[k] is None for x in rows) else float(np.mean([x[k] for x in rows]))) for k in rows[0]}
        cell["phi_c_seeds"] = [x["phi_c"] for x in rows]
        cell["k_seeds"] = [x["k"] for x in rows]
        desc["cells"]["V%d_%s" % (V, arm)] = cell
    v["E13-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), ["that g explains why training chooses a code", "that readability decides which copied factors are kept (not manipulated here)",
                                                   "anything beyond this synthetic world and recipe", "anything about CIFAR-10 or natural images"]
    return v


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["E13-1"] == "SUPPORTED" and st["E13-2"] == "SUPPORTED":
        out.append("on a held-out configuration the filled word's class share is within 0.1 of g computed with every copied factor as a competitor, at both sizes")
    elif "REFUTED" in (st["E13-1"], st["E13-2"]):
        out.append("on a held-out configuration g with every copied factor as a competitor misses by more than 0.1 on average at a size of the rule")
    if st["E13-3"] == "SUPPORTED":
        out.append("the filled word gives the class at least 0.1 more than a code keeping every copied factor could, at both sizes: g does not bound it, and not every copied factor is kept")
    return out


def report(v):
    out = ["BLOCK E13 OF THE PRE-REGISTRATION (g on a held-out configuration: colour and size copied), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out.append("")
    out.append("E13-D  every cell (means over the five seeds)")
    for key, c in v["E13-D"]["cells"].items():
        out.append("  %-6s k %.1f %s  phi_c %.3f [%s]  g24 %.3f  g8 %.3f  colour %.3f  size %.3f  bg %.3f  class bits %.2f  game %s" % (
            key, c["k"], c["k_seeds"], c["phi_c"], " ".join("%.3f" % x for x in c["phi_c_seeds"]), c["g_all"], c["g_colour"], c["colour"], c["scale"], c["bg"], c["B"],
            "-" if c["game"] is None else "%.4f" % c["game"]))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth13_verdict.json", v, RULES)
    print(report(v))


if __name__ == "__main__":
    main()
