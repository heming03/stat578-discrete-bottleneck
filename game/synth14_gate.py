"""Block E14 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E14"), applied mechanically to runs_synth/syn14_*/{eval.json,codes.npy}.

    python synth14_gate.py [--root DIR] > runs_core/synth14_report.txt          # also writes runs_core/synth14_verdict.json

A confirmation, on new seeds, of a contrast seen post hoc in block E12: two ways of filling the codebook (the revival R and the usage-balance weight 0.3, P3) reach a similar utilisation, yet the Sender's
backbone reads far more of the class under R while the two words differ much less in what they say about it; and a test of the named alternative that this is only a matter of speed (P3 was still rising at
the end), by doubling the training.  World d4c of block E12 (class, colour and position copied; V = 128); arms B, R, P3; seeds 130-134; trainings of 6,000 steps (as in E12) and of 12,000 steps (the revival
until step 9,000, the same fraction of training).  B = the Sender's linear-probe class bits (eval.json); I = I(M; class) = phi_c log2 6, exact over the 5,184 clean states; utilisation = perplexity there.
  E14-0a  at 6,000 steps R and P3 both pass E12's manipulation: mean perplexity(arm) >= mean perplexity(base) + 0.35 (128 - mean perplexity(base)).  A failure voids E14-1 and E14-2.
  E14-0b  the same at 12,000 steps.  A failure voids E14-3 and E14-4.
  E14-1   replication, 6,000 steps: paired B(R) - B(P3) >= +1.0 bit, lower end of the 95% t interval above 0.
  E14-2   6,000 steps: the backbone's gap exceeds the word's: paired [B(R) - B(P3)] - [I(R) - I(P3)] >= +0.75 bit, lower end above 0.
  E14-3   12,000 steps: paired B(R) - B(P3) >= +0.75 bit, lower end above 0 (doubled training does not close the gap).
  E14-4   12,000 steps: mean over the five P3 runs of B - I <= +0.35 bit (with doubled training the balance arm's backbone still reads little more of the class than its word says).
  E14-D   descriptive: every cell: symbols used, perplexity, I(M; class), colour share, I(M; colour x position), B, B - I, I(M; b) of the learned code, game accuracy; the paired R - P3 differences of B
          and I at both lengths and their change from 6,000 to 12,000 steps; the means of the Sender's class bits and of the word's I(M; class) at every recorded step.
A rule with a missing run is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import math
import os

import numpy as np

import synthx_lib as L
from synth12_gate import entropy_of_codes
from synth13_gate import F, exact_share
import synth_data as S

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(130, 135))
V = 128
ARMS = ("B", "R", "P3")
LENGTHS = (6000, 12000)
FILL_FRAC, GAP6, EXCESS6, GAP12, TRACK = 0.35, 1.0, 0.75, 0.75, 0.35
RULES = ["E14-0a", "E14-0b", "E14-1", "E14-2", "E14-3", "E14-4"]


def name(T, arm, s):
    return "syn14_d4c_T%d_%s_s%d" % (T // 1000, arm, s)


def comp_information(codes):
    """I(M; colour x position) in bits over the clean states"""
    comp = F[:, S.FACTORS.index("colour")] * S.SIZES["pos"] + F[:, S.FACTORS.index("pos")]
    _, m = np.unique(codes, return_inverse=True)
    pair = m * (S.SIZES["colour"] * S.SIZES["pos"]) + comp
    return entropy_of_codes(m) + entropy_of_codes(comp) - entropy_of_codes(pair)


def run_stats(root, T, arm, s):
    r = L.rec(root, name(T, arm, s))
    p = os.path.join(root, "runs_synth", name(T, arm, s), "codes.npy")
    if r is None or not os.path.exists(p):
        return None
    c = np.load(p).astype(np.int64)
    H = entropy_of_codes(c)
    word = exact_share(c, "shape") * math.log2(6)
    B = L.bits(r)
    probe = lambda x: float(x["bits"] if isinstance(x, dict) else x)          # the trainer's dynamics records store the probe bits as numbers
    traj = [[int(d["step"]), probe(d["sender"]["shape"]), float(d["word"]["mi_frac"]["shape"] * math.log2(6))] for d in r.get("dynamics", []) if not d.get("after_reset")]
    return {"k": int(np.unique(c).size), "perplexity": float(2 ** H), "I_class": float(word), "colour": float(exact_share(c, "colour")), "I_comp": float(comp_information(c)), "B": float(B),
            "B_minus_I": float(B - word), "I_b": L.learned_info(root, name(T, arm, s), r["eps"], V), "game": r.get("game", {}).get("acc"), "traj": traj}


def decide(root):
    C = {}
    for T in LENGTHS:
        for arm in ARMS:
            rows = [run_stats(root, T, arm, s) for s in SEEDS]
            C[(T, arm)] = None if any(x is None for x in rows) else rows
    v, manip = {}, {}
    for T, rule in zip(LENGTHS, ("E14-0a", "E14-0b")):
        if any(C[(T, a)] is None for a in ARMS):
            v[rule] = L.inc("a run is missing")
            continue
        pb = float(np.mean([x["perplexity"] for x in C[(T, "B")]]))
        need = pb + FILL_FRAC * (V - pb)
        cells = {}
        for arm in ("R", "P3"):
            pa = float(np.mean([x["perplexity"] for x in C[(T, arm)]]))
            cells[arm] = {"perplexity_base": pb, "perplexity_arm": pa, "needed": need, "pass": bool(pa >= need)}
        manip[T] = all(c["pass"] for c in cells.values())
        v[rule] = {"status": "SUPPORTED" if manip[T] else "REFUTED", "cells": cells}

    def need_cells(T, arms, fn):
        if any(C[(T, a)] is None for a in arms) or T not in manip:
            return L.inc("a run of the rule is missing")
        if not manip[T]:
            return {"status": "VOID", "why": "the manipulation failed at %d steps" % T}
        return fn(*[C[(T, a)] for a in arms])

    v["E14-1"] = need_cells(6000, ("R", "P3"), lambda a, b: L.rule_ge([x["B"] - y["B"] for x, y in zip(a, b)], GAP6, "6,000-step R - P3"))
    v["E14-2"] = need_cells(6000, ("R", "P3"), lambda a, b: L.rule_ge([x["B_minus_I"] - y["B_minus_I"] for x, y in zip(a, b)], EXCESS6, "6,000-step excess"))
    v["E14-3"] = need_cells(12000, ("R", "P3"), lambda a, b: L.rule_ge([x["B"] - y["B"] for x, y in zip(a, b)], GAP12, "12,000-step R - P3"))

    def tracks(b):
        d = [x["B_minus_I"] for x in b]
        m, lo, hi = L.ci(d)
        return {"status": "SUPPORTED" if m <= TRACK else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": TRACK, "per_seed": [float(x) for x in d]}

    v["E14-4"] = need_cells(12000, ("P3",), tracks)
    desc = {"status": "DESCRIPTIVE", "cells": {}, "contrasts": {}}
    for (T, arm), rows in C.items():
        if rows is None:
            continue
        keys = [k for k in rows[0] if k != "traj"]
        d = {k: (None if any(x[k] is None for x in rows) else float(np.mean([x[k] for x in rows]))) for k in keys}
        d["seeds"] = {k: [x[k] for x in rows] for k in ("k", "perplexity", "I_class", "B")}
        if all(x["traj"] and [t[0] for t in x["traj"]] == [t[0] for t in rows[0]["traj"]] for x in rows):
            d["traj"] = [[rows[0]["traj"][i][0], float(np.mean([x["traj"][i][1] for x in rows])), float(np.mean([x["traj"][i][2] for x in rows]))] for i in range(len(rows[0]["traj"]))]
        desc["cells"]["T%d_%s" % (T // 1000, arm)] = d
    gaps = {}
    for T in LENGTHS:
        if C[(T, "R")] is None or C[(T, "P3")] is None:
            continue
        for key in ("B", "I_class", "perplexity"):
            diff = [x[key] - y[key] for x, y in zip(C[(T, "R")], C[(T, "P3")])]
            m, lo, hi = L.ci(diff)
            desc["contrasts"]["R_minus_P3_%s_T%d" % (key, T // 1000)] = {"mean": m, "ci95": [lo, hi], "per_seed": [float(x) for x in diff]}
            if key == "B":
                gaps[T] = diff
    if len(gaps) == 2:
        change = [a - b for a, b in zip(gaps[12000], gaps[6000])]          # same seed numbers; the runs share their first steps' data stream but not their learning-rate schedule
        m, lo, hi = L.ci(change)
        desc["contrasts"]["B_gap_change_12_minus_6"] = {"mean": m, "ci95": [lo, hi], "per_seed": [float(x) for x in change]}
    v["E14-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), ["that the cutting of clusters is what makes the revival differ (R and P3 differ in more than that: P3 changes the objective for the whole run, R rewrites rows of the Sender's head)",
                                                   "that equal utilisation means equal semantics", "anything beyond this synthetic world, V and recipe", "anything about CIFAR-10 or natural images"]
    return v


def rules():
    return list(RULES)


def claims(v):
    st = {k: v[k]["status"] for k in rules()}
    out = []
    if st["E14-1"] == "SUPPORTED" and st["E14-2"] == "SUPPORTED":
        out.append("on new seeds, under two fillings with similar utilisation the Sender's backbone reads at least 1.0 bit more of the class under the revival, a gap at least 0.75 bit larger than the gap in the words")
    elif st["E14-1"] == "SUPPORTED":
        out.append("the backbone gap replicates, but it is not shown to be 0.75 bit larger than the gap in the words")
    elif st["E14-1"] == "REFUTED":
        out.append("the post hoc backbone gap of block E12 did not replicate and is withdrawn")
    if st["E14-3"] == "SUPPORTED":
        out.append("doubling the training does not close the gap (it stays at least 0.75 bit)")
    elif st["E14-3"] == "REFUTED":
        out.append("with doubled training the gap is below 0.75 bit or not separated from zero: the 6,000-step gap is at least partly a matter of speed, and the report says so wherever it appears")
    if st["E14-4"] == "SUPPORTED":
        out.append("with doubled training the balance arm's backbone still reads at most 0.35 bit more of the class than its word says")
    elif st["E14-4"] == "REFUTED":
        out.append("with doubled training the balance arm's backbone reads clearly more of the class than its word says (mean excess above 0.35 bit)")
    return out


def report(v):
    out = ["BLOCK E14 OF THE PRE-REGISTRATION (two ways of filling the codebook: the backbone against the word, at 6,000 and 12,000 steps), applied mechanically", ""]
    for k in rules():
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out.append("")
    out.append("E14-D  every cell (means over the five seeds)")
    for key, c in v["E14-D"]["cells"].items():
        out.append("  %-7s used %6.1f perplexity %6.1f  I_class %.3f  I_comp %.3f  colour %.3f  class bits %.3f  excess %+.3f  I_b %s  game %s" % (
            key, c["k"], c["perplexity"], c["I_class"], c["I_comp"], c["colour"], c["B"], c["B_minus_I"], "-" if c["I_b"] is None else "%.2f" % c["I_b"], "-" if c["game"] is None else "%.4f" % c["game"]))
        if "traj" in c:
            out.append("          steps      " + " ".join("%6d" % t[0] for t in c["traj"]))
            out.append("          class bits " + " ".join("%6.2f" % t[1] for t in c["traj"]))
            out.append("          I_class    " + " ".join("%6.2f" % t[2] for t in c["traj"]))
    for key, x in v["E14-D"]["contrasts"].items():
        out.append("  %-28s %+.3f [%+.3f, %+.3f]" % (key, x["mean"], x["ci95"][0], x["ci95"][1]))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth14_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()
