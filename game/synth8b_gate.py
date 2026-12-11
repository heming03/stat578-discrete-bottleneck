"""Block E8b of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E8b"), applied mechanically to runs_synth/syn8_*/ and runs_synth/syn8b_*/eval.json (the cells of block E8 and of its follow-up).

    python synth8b_gate.py [--root DIR] > runs_core/synth8b_report.txt          # also writes runs_core/synth8b_verdict.json

Is it the class's readability that decides what the colour-shared world's word takes at V = 8 (where the objective is tied), or the DIFFERENCE between the class's and the colour's readability?  Block E8 pretrained the backbones
of both agents on the class (cb: class readable, colour erased), on the colour (kb), on both (ckb); pretraining on any factor erases the readability of the others that it does not need.  Block E8b adds pretraining on the position (pb),
the size (sb) and both (psb): the class is then partly readable (0.8-1.4 bit) and the colour largely erased (0.1-0.6 bit).  R(run) = the Sender backbone's probe bits about the class minus about the colour at the start of the game
(dynamics step 0), phi_c = the class's share of the word.  Cells (world s6): none, cb, kb, ckb (block E8) and pb, sb, psb (block E8b); seeds 40-44; both V = 8 and 16.
  EB0  manipulation check (E8b cells): in every run of pb, sb, psb each pretrained agent's backbone reads the colour with <= 1.0 bit and the class with <= 1.5 bit after the pretraining and the class with <= 1.0 bit before.  If it fails the rules EB1-EB3 are VOID.
  EB1  V = 8: Spearman(R, phi_c) >= 0.80 over the 35 runs of the seven cells (the word takes the more readable factor, with a switch near R = 0).
  EB2  V = 8: mean over seeds of phi_c(cb) - phi_c(ckb) >= +0.20, lower end of the 95% t interval above 0 (the class is equally readable in both cells; erasing the colour is what raises the class's share: the competitor's readability matters).
       NOTE: the seed 40 of this contrast had been seen (monitoring of block E8) when the rule was registered: 0.40 against 0.18.
  EB3  V = 16: Spearman(R, phi_c) >= 0.80 over the 35 runs.
  EB4  descriptive: per cell the mean R, phi_c, phi_colour, the Sender's class bits; Spearman over the cell means; the readability of the Receiver.
A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import os

import numpy as np

import synthx_lib as L
from exchange_analysis import spearman

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(40, 45))
E8_INITS = ("none", "cb", "kb", "ckb")
E8B_INITS = ("pb", "sb", "psb")


def name(V, i, s):
    return "syn8_s6_V%d_%s_s%d" % (V, i, s) if i in E8_INITS else "syn8b_s6_V%d_%s_s%d" % (V, i, s)


def cell(root, V, i):
    return L.cell(root, lambda s: name(V, i, s), SEEDS)


def readability(r):
    d = [x for x in r["dynamics"] if x["step"] == 0 and not x.get("after_reset")][0]
    return d["sender"]["shape"] - d["sender"]["colour"]


def manip_ok(rs):
    for r in rs:
        for ag in ((r.get("pretrain") or {}).get("agents") or {}).values():
            if not (ag["after"]["colour"] <= 1.0 and ag["after"]["shape"] <= 1.5 and ag["before"]["shape"] <= 1.0):
                return False
    return bool(rs) and all((r.get("pretrain") or {}).get("agents") for r in rs)


def spearman_cells(root, V):
    cells = {i: cell(root, V, i) for i in E8_INITS + E8B_INITS}
    if any(c is None for c in cells.values()):
        return None
    x = [readability(r) for i in cells for r in cells[i]]
    y = [L.phi(r, "shape") for i in cells for r in cells[i]]
    return float(spearman(x, y)), cells


def decide(root):
    v = {}
    miss, bad = False, []
    for V in (8, 16):
        for i in E8B_INITS:
            rs = cell(root, V, i)
            if rs is None:
                miss = True
            elif not manip_ok(rs):
                bad.append("V%d %s" % (V, i))
    v["EB0"] = L.inc("cells of block E8b missing") if miss and not bad else {"status": "SUPPORTED" if not bad and not miss else "REFUTED", "failed_cells": bad}
    void = bool(bad)
    for rule, V in (("EB1", 8), ("EB3", 16)):
        if void:
            v[rule] = {"status": "VOID", "why": "manipulation check EB0 failed"}
            continue
        sc = spearman_cells(root, V)
        v[rule] = L.inc("cells missing") if sc is None else {"status": "SUPPORTED" if sc[0] >= 0.80 else "REFUTED", "spearman": sc[0], "n_runs": 35}
    if void:
        v["EB2"] = {"status": "VOID", "why": "manipulation check EB0 failed"}
    else:
        v["EB2"] = L.rule_ge(L.paired(cell(root, 8, "cb"), cell(root, 8, "ckb"), lambda r: L.phi(r, "shape")), 0.20, "V8 cb vs ckb")
    desc = {"status": "DESCRIPTIVE", "cells": {}}
    for V in (8, 16):
        means = []
        for i in E8_INITS + E8B_INITS:
            rs = cell(root, V, i)
            if rs is None:
                continue
            Rm = float(np.mean([readability(r) for r in rs]))
            pcm = float(np.mean([L.phi(r, "shape") for r in rs]))
            desc["cells"]["V%d %s" % (V, i)] = {"R": Rm, "phi_class": pcm, "phi_colour": float(np.mean([L.phi(r, "colour") for r in rs])), "B_class": float(np.mean([L.bits(r) for r in rs]))}
            means.append((Rm, pcm))
        if len(means) >= 4:
            desc["cells"]["V%d spearman over cell means" % V] = float(spearman([m[0] for m in means], [m[1] for m in means]))
    v["EB4"] = desc
    v["may_claim"], v["never_claim"] = [], ["that readability explains the CIFAR interaction", "a causal effect of readability alone: the manipulations change several readabilities at once", "a law"]
    if v["EB1"]["status"] == "SUPPORTED":
        v["may_claim"].append("in the synthetic world, at the capacity where the objective is tied, the word takes the factor that is more readable at the start of the game, the share of the class rising with the difference in readability")
    if v["EB2"]["status"] == "SUPPORTED":
        v["may_claim"].append("making the class readable raises its share more when the competing colour is made unreadable than when it stays readable: the competitor's readability matters")
    return v


def report(v):
    L_ = ["BLOCK E8b OF THE PRE-REGISTRATION (the readability dose-response, a follow-up of block E8), applied mechanically", ""]
    for k, t in (("EB0", "manipulation check"), ("EB1", "V = 8: the word follows the readability difference"), ("EB2", "V = 8: the competitor's readability matters (cb against ckb)"), ("EB3", "V = 16: the same dose-response"), ("EB4", "descriptive")):
        d = v[k]
        L_.append("%s  %s: %s  %s" % (k, t, d["status"], L.short(d) if k != "EB4" else json.dumps(d["cells"], default=float)[:3500]))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth8b_verdict.json", v, ("EB0", "EB1", "EB2", "EB3"))
    print(report(v))


if __name__ == "__main__":
    main()
