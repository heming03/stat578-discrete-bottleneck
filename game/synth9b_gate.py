"""Block E9b of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E9b"), applied mechanically to runs_synth/syn9b_*/{eval.json, codes.npy} and, for the comparison with block E9, runs_synth/syn9_*/.

    python synth9b_gate.py [--root DIR] > runs_core/synth9b_report.txt          # also writes runs_core/synth9b_verdict.json

Is the early commitment of block E9 still there when the second phase of training has the learning-rate profile of the first?  Block E9 ran ONE warm-up + cosine schedule over its 6,000 steps, so that its second
phase was trained at 54% of the peak learning rate at the switch and at a quarter of the first phase's mean (post hoc, posthoc_e9_cells.txt).  E9b repeats the four schedules SS, UU, US, SU (U = w5_class_only, the colour
redrawn in each view; S = w6_colour_shared; the FINAL phase is the same in the pairs (SS, US) and (UU, SU)) with the schedule RESTARTED at the switch (train_synth_y.py --lr_restart 1: warm-up over 300 steps and a
cosine to zero inside each phase).  V = 16 (the class is needed in S: delta 0.82 bit) and V = 8 (tie); seeds 70-74, paired across schedules.  phi_c = word share of the class factor; rho_obj = I(M; b) of the learned code
over I_opt of the best code of the same size in the FINAL world (synth_theory_predictions_w9.json: the same worlds and capacities as block E9).
  ED0  prerequisites (V = 16, means over seeds): phi_c(SS) <= 0.35; phi_c(UU) >= 0.60; phi_c at step 3000 >= 0.60 in US and <= 0.35 in SU.  If one fails the rules ED1-ED3 are VOID.
  ED1  hysteresis survives the restart, final S (V = 16): mean of phi_c(US) - phi_c(SS) >= +0.25, lower end of the 95% t interval above 0.
  ED2  recovery under the restart, final U (V = 16): mean phi_c(SU) >= 0.50 and mean of phi_c(UU) - phi_c(SU) <= 0.30.
  ED3  the objective, final S (V = 16): mean of rho_obj(US) - rho_obj(SS) >= +0.10, lower end above 0.
  ED4  hysteresis in the tie regime (V = 8): mean of phi_c(US) - phi_c(SS) >= +0.25, lower end above 0.
  ED5a recovery is faster than in block E9 (V = 16): mean phi_c(SU) of E9b minus that of E9 (seeds 50-54, unpaired) >= +0.20, lower end of the interval above 0.
  ED5b persistence is weaker than in block E9 (V = 16): mean phi_c(US) of E9 minus that of E9b >= +0.20, lower end of the interval above 0.
       (ED5: the two groups of five seeds are different seeds; the interval is a Welch interval of the difference of means with the conservative t value of 4 degrees of freedom, 2.776.)
  ED6  descriptive: cell means (phi_c, phi_colour, the Sender's class bits, rho_obj, game accuracy), the trajectory of phi_c after the switch, the first evaluation after the switch at which phi_c(SU) >= 0.5 (per seed), the
       learning-rate fractions of the schedule that the runs recorded (lr_schedule.json).
A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import math
import os

import numpy as np

import synth9_gate as G9
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(70, 75))
SWITCH = 3000
SCHEDS = ("SS", "UU", "US", "SU")
T_WELCH = 2.776


def name(V, sched, s):
    return "syn9b_V%d_%s_s%d" % (V, sched, s)


def cell(root, V, sched):
    return L.cell(root, lambda s: name(V, sched, s), SEEDS)


def rho_obj(root, th, V, sched):
    rec = cell(root, V, sched)
    if rec is None or th is None:
        return None
    w = "s" if sched[1] == "S" else "u"
    opt = th["worlds"][w]["per_V"][str(V)]["I_opt"]
    vals = [L.learned_info(root, name(V, sched, s), r["eps"], V) for s, r in zip(SEEDS, rec)]
    return None if any(v is None for v in vals) else [v / opt for v in vals]


def pc(r):
    return L.phi(r, "shape")


def welch(a, b, thr, label, sign=1):
    """'sign * (mean(a) - mean(b)) >= thr and the lower end of the conservative Welch interval above 0' for two unpaired groups of values (None when a group is missing)."""
    if a is None or b is None:
        return L.inc("a cell of %s is missing" % label)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = sign * (a.mean() - b.mean())
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    lo, hi = d - T_WELCH * se, d + T_WELCH * se
    return {"status": "SUPPORTED" if (d >= thr and lo > 0) else "REFUTED", "mean": float(d), "ci95": [float(lo), float(hi)], "threshold": thr}


def decide(root):
    th = G9.theory(root)
    v = {}
    c = {k: cell(root, 16, k) for k in SCHEDS}
    ss, uu, us, su = c["SS"], c["UU"], c["US"], c["SU"]
    if any(x is None for x in (ss, uu, us, su)):
        v["ED0"] = L.inc("cells SS, UU, US or SU of V = 16 missing")
        ok0 = None
    else:
        a = float(np.mean([pc(r) for r in ss]))
        b = float(np.mean([pc(r) for r in uu]))
        d_ = [G9.phi_at(r, SWITCH) for r in us]
        e_ = [G9.phi_at(r, SWITCH) for r in su]
        if any(x is None for x in d_ + e_):
            v["ED0"] = L.inc("the evaluation at the switch is missing")
            ok0 = None
        else:
            dm, em = float(np.mean(d_)), float(np.mean(e_))
            ok0 = a <= 0.35 and b >= 0.60 and dm >= 0.60 and em <= 0.35
            v["ED0"] = {"status": "SUPPORTED" if ok0 else "REFUTED", "phi_c_SS": a, "phi_c_UU": b, "phi_c_US_at_switch": dm, "phi_c_SU_at_switch": em}

    def gated(res):
        return {"status": "VOID", "why": "prerequisite ED0 failed"} if ok0 is False else res

    v["ED1"] = gated(L.rule_ge(L.paired(us, ss, pc), 0.25, "V16 US vs SS"))
    if su is None or uu is None:
        v["ED2"] = L.inc("cells SU or UU of V = 16 missing")
    else:
        m_su = float(np.mean([pc(r) for r in su]))
        gap = float(np.mean([pc(x) - pc(y) for x, y in zip(uu, su)]))
        v["ED2"] = gated({"status": "SUPPORTED" if (m_su >= 0.50 and gap <= 0.30) else "REFUTED", "phi_c_SU": m_su, "gap_UU_minus_SU": gap})
    a, b = rho_obj(root, th, 16, "US"), rho_obj(root, th, 16, "SS")
    v["ED3"] = gated(L.rule_ge(None if a is None or b is None else [x - y for x, y in zip(a, b)], 0.10, "V16 US vs SS (rho_obj)"))
    v["ED4"] = L.rule_ge(L.paired(cell(root, 8, "US"), cell(root, 8, "SS"), pc), 0.25, "V8 US vs SS")
    e9 = {k: G9.cell(root, 16, k, None) for k in ("US", "SU")}
    v["ED5a"] = welch(None if su is None else [pc(r) for r in su], None if e9["SU"] is None else [pc(r) for r in e9["SU"]], 0.20, "V16 SU of E9b and E9", +1)
    v["ED5b"] = welch(None if e9["US"] is None else [pc(r) for r in e9["US"]], None if us is None else [pc(r) for r in us], 0.20, "V16 US of E9 and E9b", +1)
    desc = {"status": "DESCRIPTIVE", "cells": {}, "trajectory_phi_c": {}, "recovery_step_SU": {}, "lr_fraction_at_step": None}
    for V in (16, 8):
        for sched in SCHEDS:
            rec = cell(root, V, sched)
            if rec is None:
                continue
            key = "V%d %s" % (V, sched)
            rho = rho_obj(root, th, V, sched)
            desc["cells"][key] = {"phi_class": float(np.mean([pc(r) for r in rec])), "phi_colour": float(np.mean([L.phi(r, "colour") for r in rec])), "B_class": float(np.mean([L.bits(r) for r in rec])),
                                  "rho_obj": None if rho is None else float(np.mean(rho)), "game_acc": float(np.mean([r["game"]["acc"] for r in rec]))}
            steps = sorted({d["step"] for r in rec for d in r["dynamics"] if d["step"] >= SWITCH and "word" in d})
            traj = {}
            for st in steps:
                vals = [G9.phi_at(r, st) for r in rec]
                if all(x is not None for x in vals):
                    traj[str(st)] = float(np.mean(vals))
            desc["trajectory_phi_c"][key] = traj
            if sched == "SU":
                firsts = []
                for r in rec:
                    cross = [d["step"] for d in sorted(r["dynamics"], key=lambda d: d["step"]) if d["step"] > SWITCH and "word" in d and d["word"]["mi_frac"]["shape"] >= 0.5]
                    firsts.append(cross[0] if cross else None)
                desc["recovery_step_SU"][key] = firsts
    try:
        desc["lr_fraction_at_step"] = json.load(open(os.path.join(root, "runs_synth", name(16, "SU", SEEDS[0]), "lr_schedule.json")))
    except (OSError, ValueError):
        pass
    v["ED6"] = desc
    v["may_claim"], v["never_claim"] = [], ["that the early commitment of the CIFAR runs is of this kind", "irreversibility (only: not undone within 3,000 steps of this schedule)", "a mechanism of natural images from a small CNN on a synthetic world", "a theorem about learning dynamics"]
    if v["ED1"]["status"] == "SUPPORTED":
        v["may_claim"].append("in the synthetic world a class learned first persists after the colour becomes shared also when the second phase is trained with the first phase's learning-rate profile: the persistence of block E9 is not a consequence of the decayed learning rate")
    if v["ED2"]["status"] == "SUPPORTED":
        v["may_claim"].append("with the first phase's learning-rate profile in the second phase, a colour-committed word recovers the class when the colour stops being useful: the non-recovery of block E9 was a consequence of the decayed learning rate")
    if v["ED2"]["status"] == "REFUTED" and v["ED0"]["status"] == "SUPPORTED":
        v["may_claim"].append("a colour-committed word does not recover the class within 3,000 steps even with the first phase's learning-rate profile in the second phase")
    return v


def report(v):
    L_ = ["BLOCK E9b OF THE PRE-REGISTRATION (is the early commitment still there with a restarted learning rate?), applied mechanically", ""]
    for k, t in (("ED0", "prerequisites"), ("ED1", "hysteresis survives the restart, final S, V = 16"), ("ED2", "recovery under the restart, final U, V = 16"), ("ED3", "the objective, final S"), ("ED4", "hysteresis in the tie regime, V = 8"),
                 ("ED5a", "recovery faster than in block E9"), ("ED5b", "persistence weaker than in block E9"), ("ED6", "descriptive")):
        d = v[k]
        L_.append("%s  %s: %s  %s" % (k, t, d["status"], L.short(d) if k != "ED6" else json.dumps({a: b for a, b in d.items() if a != "status"}, default=float)[:4500]))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth9b_verdict.json", v, ("ED0", "ED1", "ED2", "ED3", "ED4", "ED5a", "ED5b"))
    print(report(v))


if __name__ == "__main__":
    main()
