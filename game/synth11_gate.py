"""Block E11 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E11"), applied mechanically to runs_synth/syn11_*/{eval.json,codes.npy}.

    python synth11_gate.py [--root DIR] > runs_core/synth11_report.txt          # also writes runs_core/synth11_verdict.json

The price of readability: at which colour noise does a trained word start to keep the class, which the objective prefers as soon as the colour is noisy at all?  World: class copied, colour redrawn with
probability eps in each view (eps = 0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9), position redrawn, size and background eps 0.3; V = 8; the recipe of block E8; arms none (random start) and cb (both backbones
pretrained to read the class, block E8's intervention); seeds 100-104.  phi_c = the word's share of the class factor (word.mi_frac.shape, as in E8).  eps50(arm) = the first grid eps at which the cell mean of
phi_c is at least 0.5 (infinity when none).
  E11-0 manipulation (cb cells): in every run both agents read the class with at most 1.0 bit before and at least 2.0 bit after the pretraining.  A failing cell voids the rules that use it.
  E11-1 the tie (replication of E8): none, eps = 0: mean phi_c <= 0.2 and mean colour share >= 0.4.
  E11-2 a strict preference of the objective is ignored: none, eps = 0.15 and eps = 0.30: mean phi_c <= 0.2 in both.
  E11-3 a late switch: none, eps = 0.45: mean phi_c < 0.5.
  E11-4 far from the tie training follows the objective: none, eps = 0.90: mean phi_c >= 0.5.
  E11-5 monotone dose (none): along the grid no cell mean of phi_c falls by more than 0.1 from one eps to the next.
  E11-6 readability moves the choice: eps = 0.30: paired phi_c(cb) - phi_c(none) >= 0.2, lower end of the 95% t interval above 0.
  E11-7 readability moves the switch: eps50(cb) < eps50(none).
  E11-D descriptive: every cell: phi_c, colour share, the exact class share on the clean states, the Sender's class bits B, rho (learned I(M; b) over the theory's best), game accuracy; eps50 of both arms and
        the theory's value of the class (bits, synth11_theory.json) at the last grid point below eps50(none): the preference that training ignored.
A rule with a missing run is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import math
import os

import numpy as np

import synthx_lib as L
from synth10b_gate import exact_share

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(100, 105))
EPS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
ARMS = ("none", "cb")
V = 8
IGNORED_MAX, FOLLOW_MIN, DROP_TOL, MOVE_MIN, COLOUR_MIN = 0.2, 0.5, 0.1, 0.2, 0.4
RULES = ("E11-0", "E11-1", "E11-2", "E11-3", "E11-4", "E11-5", "E11-6", "E11-7")


def name(eps, arm, s):
    return "syn11_e%02d_%s_s%d" % (int(round(eps * 100)), arm, s)


def cell(root, eps, arm):
    return L.cell(root, lambda s: name(eps, arm, s), SEEDS)


def theory(root):
    try:
        return json.load(open(os.path.join(root, "runs_core", "synth11_theory.json")))
    except (OSError, ValueError):
        return None


def manip_ok(rs):
    for r in rs:
        pre = (r.get("pretrain") or {}).get("agents") or {}
        for ag in ("sender", "receiver"):
            if ag not in pre or not (pre[ag]["before"]["shape"] <= 1.0 and pre[ag]["after"]["shape"] >= 2.0):
                return False
    return True


def mean_phi(rs, f="shape"):
    return float(np.mean([L.phi(r, f) for r in rs]))


def eps50(means):
    for eps in EPS:
        if means[eps] >= FOLLOW_MIN:
            return eps
    return math.inf


def decide(root):
    C = {(eps, arm): cell(root, eps, arm) for eps in EPS for arm in ARMS}
    v = {}
    cb_cells = [(eps, "cb") for eps in EPS]
    failed = {eps for eps, _ in cb_cells if C[(eps, "cb")] is not None and not manip_ok(C[(eps, "cb")])}
    if any(C[c] is None for c in cb_cells):
        v["E11-0"] = L.inc("some cb cells are missing")
    else:
        v["E11-0"] = {"status": "SUPPORTED" if not failed else "REFUTED", "failed_eps": sorted(failed)}

    def need(cells, fn):
        if any(C[c] is None for c in cells):
            return L.inc("a run of a cell of the rule is missing")
        if any(arm == "cb" and eps in failed for eps, arm in cells):
            return {"status": "VOID", "why": "the manipulation check failed in a cb cell of this rule"}
        return fn()

    def status(ok, **extra):
        return dict({"status": "SUPPORTED" if ok else "REFUTED"}, **extra)

    v["E11-1"] = need([(0.0, "none")], lambda: status(mean_phi(C[(0.0, "none")]) <= IGNORED_MAX and mean_phi(C[(0.0, "none")], "colour") >= COLOUR_MIN,
                                                       phi_c=mean_phi(C[(0.0, "none")]), phi_colour=mean_phi(C[(0.0, "none")], "colour")))
    v["E11-2"] = need([(0.15, "none"), (0.3, "none")], lambda: status(all(mean_phi(C[(e, "none")]) <= IGNORED_MAX for e in (0.15, 0.3)),
                                                                     phi_c={str(e): mean_phi(C[(e, "none")]) for e in (0.15, 0.3)}))
    v["E11-3"] = need([(0.45, "none")], lambda: status(mean_phi(C[(0.45, "none")]) < FOLLOW_MIN, phi_c=mean_phi(C[(0.45, "none")])))
    v["E11-4"] = need([(0.9, "none")], lambda: status(mean_phi(C[(0.9, "none")]) >= FOLLOW_MIN, phi_c=mean_phi(C[(0.9, "none")])))

    def monotone():
        means = [mean_phi(C[(e, "none")]) for e in EPS]
        drops = [a - b for a, b in zip(means, means[1:])]
        return status(max(drops) <= DROP_TOL, means=means, largest_drop=float(max(drops)))

    v["E11-5"] = need([(e, "none") for e in EPS], monotone)

    def move():
        d = L.paired(C[(0.3, "cb")], C[(0.3, "none")], lambda r: L.phi(r, "shape"))
        return L.rule_ge(d, MOVE_MIN, "eps 0.3 cb vs none")

    v["E11-6"] = need([(0.3, "cb"), (0.3, "none")], move)

    def switch():
        a = eps50({e: mean_phi(C[(e, "cb")]) for e in EPS})
        b = eps50({e: mean_phi(C[(e, "none")]) for e in EPS})
        return status(a < b, eps50_cb=a, eps50_none=b)

    v["E11-7"] = need([(e, arm) for e in EPS for arm in ARMS], switch)

    th = theory(root)
    desc = {"status": "DESCRIPTIVE", "cells": {}}
    for (eps, arm), rs in C.items():
        if rs is None:
            continue
        rows = []
        for s, r in zip(SEEDS, rs):
            p = os.path.join(root, "runs_synth", name(eps, arm, s), "codes.npy")
            ex = exact_share(np.load(p).astype(np.int64), "shape") if os.path.exists(p) else None
            info = L.learned_info(root, name(eps, arm, s), r["eps"], V)
            rows.append(dict(phi_c=L.phi(r, "shape"), phi_colour=L.phi(r, "colour"), exact_class=ex, B=L.bits(r), game=r.get("game", {}).get("acc"),
                             rho=None if (info is None or th is None) else info / th["per_eps"]["%.2f" % eps]["I_best"]))
        desc["cells"]["e%.2f_%s" % (eps, arm)] = {k: (None if any(x[k] is None for x in rows) else float(np.mean([x[k] for x in rows]))) for k in rows[0]}
        desc["cells"]["e%.2f_%s" % (eps, arm)]["phi_c_seeds"] = [x["phi_c"] for x in rows]
    for arm in ARMS:
        if all(C[(e, arm)] is not None for e in EPS):
            desc["eps50_%s" % arm] = eps50({e: mean_phi(C[(e, arm)]) for e in EPS})
    if "eps50_none" in desc and th is not None:
        below = [e for e in EPS if e < desc["eps50_none"]]
        if below:
            desc["ignored_value_of_class_bits"] = th["per_eps"]["%.2f" % below[-1]]["delta_bits"]
            desc["ignored_at_eps"] = below[-1]
    v["E11-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), ["a general exchange rate between readability and information", "anything beyond this synthetic world, V = 8, this recipe and 6,000 steps",
                                                   "that readability is the only thing that selects a code", "anything about CIFAR-10 or natural images"]
    return v


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    d = v["E11-D"]
    out = []
    if st["E11-2"] == "SUPPORTED":
        out.append("with a random start the word keeps the colour at colour noise 0.15 and 0.3, where the objective prefers the class (a strict preference is ignored)")
    elif st["E11-2"] == "REFUTED":
        out.append("E11-2 refuted: at colour noise 0.15 or 0.3 the word already gives the class more than 0.2 of its entropy")
    if st["E11-4"] == "SUPPORTED" and "ignored_value_of_class_bits" in d:
        out.append("training first keeps the class at colour noise %.2f; at %.2f it still keeps the colour although the class is worth %.2f bit to the objective" % (
            d["eps50_none"], d["ignored_at_eps"], d["ignored_value_of_class_bits"]))
    elif st["E11-4"] == "REFUTED":
        out.append("E11-4 refuted: even at colour noise 0.9 the word of a random start does not give the class half of its entropy")
    if st["E11-6"] == "SUPPORTED":
        out.append("making the class readable to both agents at the start moves the choice at colour noise 0.3")
    if st["E11-7"] == "SUPPORTED":
        out.append("with the class readable at the start the switch comes at a smaller colour noise (%.2f against %s)" % (v["E11-7"]["eps50_cb"], v["E11-7"]["eps50_none"]))
    return out


def report(v):
    out = ["BLOCK E11 OF THE PRE-REGISTRATION (at which colour noise does training keep the class that the objective prefers?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out.append("")
    out.append("E11-D  every cell (means over the five seeds): phi_c (seeds), colour share, exact class share, class bits B, rho (learned I over the theory's best), game accuracy")
    for key, c in sorted(v["E11-D"]["cells"].items()):
        out.append("  %-12s phi_c %.3f [%s]  colour %.3f  exact %s  B %.2f  rho %s  game %s" % (
            key, c["phi_c"], " ".join("%.2f" % x for x in c["phi_c_seeds"]), c["phi_colour"], "-" if c["exact_class"] is None else "%.3f" % c["exact_class"], c["B"],
            "-" if c["rho"] is None else "%.3f" % c["rho"], "-" if c["game"] is None else "%.4f" % c["game"]))
    out.append("  eps50: none %s, cb %s; value of the class ignored at eps %s: %s bit" % (v["E11-D"].get("eps50_none"), v["E11-D"].get("eps50_cb"), v["E11-D"].get("ignored_at_eps"),
                                                                                     v["E11-D"].get("ignored_value_of_class_bits")))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth11_verdict.json", v, RULES)
    print(report(v))


if __name__ == "__main__":
    main()
