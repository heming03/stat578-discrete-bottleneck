"""Block E10b of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E10b"), applied mechanically to runs_synth/syn10b_*/{eval.json, args, codes.npy}.

    python synth10b_gate.py [--root DIR] > runs_core/synth10b_report.txt          # also writes runs_core/synth10b_verdict.json

Is the class's share of the word the ceiling g of a code that keeps the competitor factors exactly (synth10b_predictions.py)?  Worlds and arms as in block E10 (trainer train_synth_r.py; arms B, R, P with the arguments of
synth10_gate.ARMS and FIXED), seeds 95-99, new vocabulary sizes.  Cells: arm R at d4 V = 72, 96, 160, 192 and d0 V = 8, 12, 24; arms B and P at d4 V = 96, 192 and d0 V = 8.  Primary measure: the exact class share
I(M; class) / log2 6 of the word on the 5,184 clean latent states, computed from codes.npy (the whole population of states, so no sampling correction; mi_frac of eval.json is reported beside it).  k: the number of
distinct symbols in codes.npy.  g(V) and g(k): synth10b_predictions.ceiling_share with the competitor states of the world (8 in d0, 72 in d4).
  E10b-0   manipulation check, per cell of R and P: mean k/V >= 0.90; a rule that needs a failing cell is VOID (E10b-5 and E10b-9 do not need it).
  E10b-1   R, d4 V = 72 (the competitor's state count): mean share <= 0.06.
  E10b-2/3/4   R, d4 V = 96 / 160 / 192: |mean share - g(V)| <= 0.06.
  E10b-5   B, d4 V = 96 and 192: in both cells mean share <= 0.06 and mean k < 72.
  E10b-6   P, d4 V = 96 and 192: in both cells |mean share - g(V)| <= 0.06.
  E10b-7/8 R, d0 V = 12 / 24: |mean share - g(V)| <= 0.06.
  E10b-9   over all d4 runs of the block (all arms), the mean of |share - g(k)| is <= 0.03.
  E10b-10  d0 V = 8: the paired difference of the Sender backbone's class bits, R - B, is >= 0.3 on average with the lower end of its 95% interval above 0 (the rise that failed the control E10-5, again).
  E10b-11  d0 V = 8: the same for P - B (is the rise specific to the revival?).
  E10b-D   descriptive: every cell (share, mi_frac, g(V), g(k), k, the colour and position shares: the premise of g, the class bits, rho_obj, revived).
A rule with a missing run is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one; a run whose stored arguments differ from the registered arm stops the gate.
"""
import argparse
import json
import math
import os

import numpy as np
import torch

import synth_data as S
import synth10_gate as G10
import synth10b_predictions as P10
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(95, 100))
COND = G10.COND
ARM_CELLS = {"R": (("d4", 72), ("d4", 96), ("d4", 160), ("d4", 192), ("d0", 8), ("d0", 12), ("d0", 24)),
             "B": (("d4", 96), ("d4", 192), ("d0", 8)),
             "P": (("d4", 96), ("d4", 192), ("d0", 8))}
SC = {"d0": 8, "d4": 72}
BAND = 0.06
LOW = 0.06
KV_MIN = 0.90
PERRUN_MAX = 0.03
REPR_MIN = 0.3
RULES = ("E10b-0", "E10b-1", "E10b-2", "E10b-3", "E10b-4", "E10b-5", "E10b-6", "E10b-7", "E10b-8", "E10b-9", "E10b-10", "E10b-11")
F = S.state_to_factors(torch.arange(S.N_STATES)).numpy()
COL = {f: S.FACTORS.index(f) for f in ("shape", "colour", "pos")}


def name(w, V, arm, s):
    return "syn10b_%s_V%d_%s_s%d" % (w, V, arm, s)


def entropy_bits(c):
    p = np.bincount(c) / c.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def exact_share(codes, factor):
    """I(M; factor) / log2(size of the factor) over the clean latent states (each state once: the exact value of the population, no estimator)"""
    f = F[:, COL[factor]]
    _, m = np.unique(codes, return_inverse=True)
    size = S.SIZES[factor]
    return (entropy_bits(m) + entropy_bits(f) - entropy_bits(m * size + f)) / math.log2(size)


def theory(root):
    try:
        th = json.load(open(os.path.join(root, "runs_core", "synth_theory_predictions_w10b.json")))
    except (OSError, ValueError):
        return None
    for w, d in th["worlds"].items():
        assert d["competitor_states"] == SC[w], "competitor states changed"
        for V, row in d["per_V"].items():
            assert abs(row["g"] - P10.ceiling_share(int(V), SC[w])) < 1e-12, "the frozen prediction of %s V=%s differs from the formula" % (w, V)
    return th


def cell(root, th, w, V, arm):
    """[per-seed measures] of a cell, or None when a run (its eval.json or codes.npy) is missing or there is no theory file."""
    if th is None:
        return None
    out = []
    for s in SEEDS:
        nm = name(w, V, arm, s)
        r = L.rec(root, nm)
        if r is None:
            return None
        G10.check_args(r, w, V, arm, s, nm)
        p = os.path.join(root, "runs_synth", nm, "codes.npy")
        if not os.path.exists(p):
            return None
        codes = np.load(p).astype(np.int64)
        assert codes.shape == (S.N_STATES,), (nm, codes.shape)
        k = int(np.unique(codes).size)
        share = exact_share(codes, "shape")
        I = L.learned_info(root, nm, r["eps"], V)
        rv = r.get("revival") or {}
        out.append({"share": share, "mi_frac": r["word"]["mi_frac"]["shape"], "k": k, "kV": k / V, "g_k": P10.ceiling_share(k, SC[w]), "colour": exact_share(codes, "colour"),
                    "pos": exact_share(codes, "pos"), "B": L.bits(r), "rho": I / th["worlds"][w]["per_V"][str(V)]["I_opt"], "revived_total": rv.get("revived_total", 0)})
    return out


def mean(c, key):
    return float(np.mean([x[key] for x in c]))


def band_rule(c, target):
    x = [r["share"] for r in c]
    m, lo, hi = L.ci(x)
    return {"status": "SUPPORTED" if abs(m - target) <= BAND else "REFUTED", "mean": m, "ci95": [lo, hi], "prediction": target, "error": m - target, "per_seed": x}


def decide(root):
    th = theory(root)
    C = {(w, V, arm): cell(root, th, w, V, arm) for arm, cells in ARM_CELLS.items() for w, V in cells}
    g = {(w, V): P10.ceiling_share(V, SC[w]) for arm, cells in ARM_CELLS.items() for w, V in cells}
    v = {}
    man = {}
    for arm in ("R", "P"):
        for w, V in ARM_CELLS[arm]:
            c = C[(w, V, arm)]
            man["%s_V%d_%s" % (w, V, arm)] = None if c is None else {"pass": bool(mean(c, "kV") >= KV_MIN), "kV": mean(c, "kV")}
    if any(x is None for x in man.values()):
        v["E10b-0"] = L.inc("a run of a cell of R or P is missing")
    else:
        v["E10b-0"] = {"status": "SUPPORTED" if all(x["pass"] for x in man.values()) else "REFUTED"}
    v["E10b-0"]["cells"] = man

    def gated(cells, fn):
        """cells: [(w, V, arm)] needed by the rule; VOID when one of them fails the manipulation check"""
        if any(C[c] is None for c in cells):
            return L.inc("a run of a cell of the rule is missing")
        failed = ["%s_V%d_%s" % c for c in cells if c[2] in ("R", "P") and not man["%s_V%d_%s" % c]["pass"]]
        if failed:
            return {"status": "VOID", "why": "the manipulation check failed in %s" % ", ".join(failed)}
        return fn()

    def low_rule():
        c = C[("d4", 72, "R")]
        x = [r["share"] for r in c]
        m, lo, hi = L.ci(x)
        return {"status": "SUPPORTED" if m <= LOW else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": LOW, "per_seed": x}

    v["E10b-1"] = gated([("d4", 72, "R")], low_rule)
    for rule, V in (("E10b-2", 96), ("E10b-3", 160), ("E10b-4", 192)):
        v[rule] = gated([("d4", V, "R")], lambda V=V: band_rule(C[("d4", V, "R")], g[("d4", V)]))
    if C[("d4", 96, "B")] is None or C[("d4", 192, "B")] is None:
        v["E10b-5"] = L.inc("a run of the B cells of d4 is missing")
    else:
        cells = {str(V): {"share": mean(C[("d4", V, "B")], "share"), "k": mean(C[("d4", V, "B")], "k")} for V in (96, 192)}
        v["E10b-5"] = {"status": "SUPPORTED" if all(x["share"] <= LOW and x["k"] < SC["d4"] for x in cells.values()) else "REFUTED", "cells": cells}

    def p_rule():
        parts = {str(V): band_rule(C[("d4", V, "P")], g[("d4", V)]) for V in (96, 192)}
        return {"status": "SUPPORTED" if all(x["status"] == "SUPPORTED" for x in parts.values()) else "REFUTED",
                "cells": {V: {a: x[a] for a in ("mean", "prediction", "error")} for V, x in parts.items()}}

    v["E10b-6"] = gated([("d4", 96, "P"), ("d4", 192, "P")], p_rule)
    for rule, V in (("E10b-7", 12), ("E10b-8", 24)):
        v[rule] = gated([("d0", V, "R")], lambda V=V: band_rule(C[("d0", V, "R")], g[("d0", V)]))
    d4 = [(arm, w, V) for arm, cells in ARM_CELLS.items() for w, V in cells if w == "d4"]
    if any(C[(w, V, arm)] is None for arm, w, V in d4):
        v["E10b-9"] = L.inc("a d4 run is missing")
    else:
        err = [abs(r["share"] - r["g_k"]) for arm, w, V in d4 for r in C[(w, V, arm)]]
        v["E10b-9"] = {"status": "SUPPORTED" if float(np.mean(err)) <= PERRUN_MAX else "REFUTED", "mean_abs_error": float(np.mean(err)), "max_abs_error": float(np.max(err)), "runs": len(err),
                       "threshold": PERRUN_MAX}
    for rule, arm in (("E10b-10", "R"), ("E10b-11", "P")):
        v[rule] = gated([("d0", 8, arm), ("d0", 8, "B")], lambda arm=arm: L.rule_ge([x["B"] - y["B"] for x, y in zip(C[("d0", 8, arm)], C[("d0", 8, "B")])], REPR_MIN, "the class bits at d0 V=8"))
    desc = {"status": "DESCRIPTIVE", "cells": {}}
    for arm, cells in ARM_CELLS.items():
        for w, V in cells:
            c = C[(w, V, arm)]
            if c is None:
                continue
            desc["cells"]["%s_V%d_%s" % (w, V, arm)] = {"share": mean(c, "share"), "share_seeds": [x["share"] for x in c], "mi_frac": mean(c, "mi_frac"), "g_V": g[(w, V)], "g_k": mean(c, "g_k"),
                                                        "abs_err_k": float(np.mean([abs(x["share"] - x["g_k"]) for x in c])), "k": mean(c, "k"), "kV": mean(c, "kV"), "colour": mean(c, "colour"),
                                                        "pos": mean(c, "pos"), "B": mean(c, "B"), "B_seeds": [x["B"] for x in c], "rho_obj": mean(c, "rho"), "revived_total": mean(c, "revived_total"),
                                                        "smooth": P10.smooth_bound(V, SC[w])}
    v["E10b-D"] = desc
    v["may_claim"] = claims(v, desc)
    v["never_claim"] = ["that the verdict of E10-5, or the E10 attribution rule that it switched on, changes", "a capacity law beyond these two synthetic worlds, recipes and vocabulary sizes",
                        "anything about CIFAR-10 or natural images", "that g explains why the competitors come first", "that g bounds codes that do not keep the competitors (it is the ceiling of those that do)",
                        "that the revival or the stronger usage-balance weight is a good training method", "a theorem about learned codes"]
    return v


def claims(v, desc):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    new = (("E10b-1", 72), ("E10b-2", 96), ("E10b-3", 160), ("E10b-4", 192))
    if all(st[k] == "SUPPORTED" for k, _ in new):
        s = ("in the synthetic world d4, with the codebook filled by the revival, the class's share of the word is within 0.06 of g, the most that a code of that size can give the class while keeping colour and position "
             "exactly (no fitted parameter), at V = 96, 160 and 192, and it is at most 0.06 at V = 72, the number of competitor states; none of these sizes had been run")
        if st["E10b-6"] == "SUPPORTED":
            s += "; a usage-balance weight of 0.1, which fills the codebook without the revival, gives the same at V = 96 and 192"
        out.append(s)
    else:
        for k, V in new:
            if st[k] == "REFUTED":
                out.append("%s refuted: at d4 V = %d the class share is %.3f against the predicted %s" % (k, V, v[k]["mean"], "%.3f" % v[k]["prediction"] if "prediction" in v[k] else "at most %.2f" % LOW))
        held = [str(V) for k, V in new if st[k] == "SUPPORTED"]
        if held:
            out.append("the prediction held at d4 V = %s only" % ", ".join(held))
    if st["E10b-5"] == "SUPPORTED":
        out.append("with the standard recipe the used codebook stays below the 72 competitor states at V = 96 and 192, and the class stays out of the word although V is above 72")
    if st["E10b-6"] == "REFUTED":
        out.append("E10b-6 refuted: with the stronger usage-balance weight the share misses g at d4 V = %s" % ", ".join(V for V, x in v["E10b-6"]["cells"].items() if abs(x["error"]) > BAND))
    if st["E10b-9"] == "SUPPORTED":
        out.append("over all %d d4 runs of the block, g of the number of symbols that a run uses predicts its class share with a mean absolute error of %.3f" % (v["E10b-9"]["runs"], v["E10b-9"]["mean_abs_error"]))
    if st["E10b-7"] == "SUPPORTED" and st["E10b-8"] == "SUPPORTED":
        out.append("in d0 (8 colour states) the class share is within 0.06 of g at V = 12 and 24")
    elif "REFUTED" in (st["E10b-7"], st["E10b-8"]):
        parts = ["V = %d: observed - predicted = %+.3f (the colour share, the premise of g, is %.2f)" % (V, v[k]["error"], desc["cells"]["d0_V%d_R" % V]["colour"]) for k, V in (("E10b-7", 12), ("E10b-8", 24))
                 if st[k] == "REFUTED"]
        out.append("in d0 the prediction misses at " + "; ".join(parts))
    if st["E10b-10"] == "SUPPORTED":
        s = "the rise of the Sender's class bits at d0 V = 8 under the revival (the failed control of E10) appears again with new seeds"
        s += ", and the stronger usage-balance weight gives it too: it is not specific to the revival" if st["E10b-11"] == "SUPPORTED" else (
            "; the stronger usage-balance weight does not give it" if st["E10b-11"] == "REFUTED" else "")
        out.append(s)
    elif st["E10b-10"] == "REFUTED":
        out.append("the rise of the Sender's class bits at d0 V = 8 under the revival did not meet the criterion with new seeds (mean %+.2f bit)" % v["E10b-10"]["mean"])
    return out


def report(v):
    L_ = ["BLOCK E10b OF THE PRE-REGISTRATION (is the class's share of the word the ceiling g of a code that keeps the competitors exactly?), applied mechanically", ""]
    L_.append("E10b-0  manipulation check: %s  %s" % (v["E10b-0"]["status"], json.dumps(v["E10b-0"].get("cells"), default=float)))
    titles = {"E10b-1": "R d4 V72: class share <= 0.06", "E10b-2": "R d4 V96: within 0.06 of g", "E10b-3": "R d4 V160: within 0.06 of g", "E10b-4": "R d4 V192: within 0.06 of g",
              "E10b-5": "B d4 V96, V192: used codebook below 72 and no class", "E10b-6": "P d4 V96, V192: within 0.06 of g", "E10b-7": "R d0 V12: within 0.06 of g",
              "E10b-8": "R d0 V24: within 0.06 of g", "E10b-9": "all d4 runs: mean |share - g(k used)| <= 0.03", "E10b-10": "d0 V8: class bits R - B >= 0.3",
              "E10b-11": "d0 V8: class bits P - B >= 0.3"}
    for k in RULES[1:]:
        L_.append("%-7s %s: %s  %s" % (k, titles[k], v[k]["status"], L.short(v[k])))
    L_.append("")
    L_.append("E10b-D  every cell (means over the five seeds): share = exact class share of the word, mi_frac = the permutation-corrected value of eval.json, g(V), g(k) = the ceiling at the symbols used, "
              "|err| = mean |share - g(k)|, B = class probe bits of the Sender backbone")
    for key, c in v["E10b-D"]["cells"].items():
        L_.append("  %-12s share %.3f [%s]  mi_frac %.3f  g(V) %.3f  g(k) %.3f |err| %.3f  k %6.1f k/V %.2f  colour %.2f pos %.2f  B %5.2f  rho_obj %.3f  revived %.0f" % (
            key, c["share"], " ".join("%.3f" % x for x in c["share_seeds"]), c["mi_frac"], c["g_V"], c["g_k"], c["abs_err_k"], c["k"], c["kV"], c["colour"], c["pos"], c["B"], c["rho_obj"],
            c["revived_total"]))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth10b_verdict.json", v, RULES)
    print(report(v))


if __name__ == "__main__":
    main()
