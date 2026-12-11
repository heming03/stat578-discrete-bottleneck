"""Block E9 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E9"), applied mechanically to runs_synth/syn9_*/{eval.json,codes.npy}.

    python synth9_gate.py [--root DIR] > runs_core/synth9_report.txt          # also writes runs_core/synth9_verdict.json

Is the early commitment reversible?  Schedules of two phases of 3,000 steps with the same total budget and the same learning-rate schedule; U = `w5_class_only` (class copied, colour redrawn in each view), S = `w6_colour_shared`
(class and colour copied).  SS, UU, US, SU name the world of the first and of the second phase; the FINAL phase is the same in the pairs (SS, US) and (UU, SU).  rsend / rheads / rrecv / rhead: in US the Sender's backbone and head /
the three heads (send_head, embedding, recv_head) / the Receiver's backbone + recv_head + embedding / the Sender's head is re-initialised at the switch (AdamW moments of those parameters cleared).  V = 16 (the class is needed in S:
delta 0.82 bit) and V = 8 (tie).  Seeds 50-54, paired across schedules.  phi_c = word share of the class factor; rho_obj = I(M; b) of the learned code / I_opt of the best code of the same size in the FINAL world
(synth_theory_predictions_w9.json).
  EC0  prerequisites (V = 16, means over seeds): phi_c(SS) <= 0.35; phi_c(UU) >= 0.60; the class has been learned by the end of the first phase of US (phi_c at step 3000 >= 0.60) and not of SU (<= 0.35).  If one fails the rules EC1-EC4 are VOID.
  EC1  hysteresis, final S (V = 16): mean of phi_c(US) - phi_c(SS) >= +0.25, lower end of the 95% t interval above 0.
  EC2  recovery, final U (V = 16): mean phi_c(SU) >= 0.50 and mean of phi_c(UU) - phi_c(SU) <= 0.30.
  EC3  the objective, final S (V = 16): mean of rho_obj(US) - rho_obj(SS) >= +0.10, lower end above 0.
  EC4a the Sender carries the commitment: mean of phi_c(US_rsend) - phi_c(US) <= -0.25.
  EC4b the heads do not: |mean of phi_c(US_rheads) - phi_c(US)| <= 0.25.
  EC4c the Receiver carries part of it: mean of phi_c(US_rrecv) - phi_c(US) <= -0.15.
  EC5  hysteresis in the tie regime (V = 8): mean of phi_c(US) - phi_c(SS) >= +0.25, lower end above 0.
  EC6  descriptive: the trajectory of phi_c after the switch (steps 3000 ... 6000), the first evaluation after the switch at which phi_c(SU) >= 0.5 (per seed), cell means of the Sender's class bits, rho_obj, game accuracy.
A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(50, 55))
CELLS = {16: [("SS", None), ("UU", None), ("US", None), ("SU", None), ("US", "rsend"), ("US", "rheads"), ("US", "rrecv"), ("US", "rhead")], 8: [("SS", None), ("UU", None), ("US", None), ("SU", None)]}
SWITCH = 3000


def name(V, sched, rs, s):
    return "syn9_V%d_%s%s_s%d" % (V, sched, ("_" + rs) if rs else "", s)


def cell(root, V, sched, rs=None):
    return L.cell(root, lambda s: name(V, sched, rs, s), SEEDS)


def theory(root):
    try:
        return json.load(open(os.path.join(root, "runs_core", "synth_theory_predictions_w9.json")))
    except (OSError, ValueError):
        return None


def at_step(r, step):
    for d in r.get("dynamics", []):
        if d["step"] == step and not d.get("after_reset"):
            return d
    return None


def phi_at(r, step, f="shape"):
    d = at_step(r, step)
    return None if d is None or "word" not in d else d["word"]["mi_frac"][f]


def rho_obj(root, th, V, sched, rs=None):
    rec = cell(root, V, sched, rs)
    if rec is None or th is None:
        return None
    w = "s" if sched[1] == "S" else "u"
    opt = th["worlds"][w]["per_V"][str(V)]["I_opt"]
    vals = [L.learned_info(root, name(V, sched, rs, s), r["eps"], V) for s, r in zip(SEEDS, rec)]
    return None if any(v is None for v in vals) else [v / opt for v in vals]


def pc(r):
    return L.phi(r, "shape")


def decide(root):
    th = theory(root)
    v = {}
    c = {k: cell(root, 16, *k) if isinstance(k, tuple) else None for k in (("SS", None), ("UU", None), ("US", None), ("SU", None))}
    ss, uu, us, su = c[("SS", None)], c[("UU", None)], c[("US", None)], c[("SU", None)]
    if any(x is None for x in (ss, uu, us, su)):
        v["EC0"] = L.inc("cells SS, UU, US or SU of V = 16 missing")
        ok0 = None
    else:
        a = float(np.mean([pc(r) for r in ss]))
        b = float(np.mean([pc(r) for r in uu]))
        d_ = [phi_at(r, SWITCH) for r in us]
        e_ = [phi_at(r, SWITCH) for r in su]
        if any(x is None for x in d_ + e_):
            v["EC0"] = L.inc("the evaluation at the switch is missing")
            ok0 = None
        else:
            dm, em = float(np.mean(d_)), float(np.mean(e_))
            ok0 = a <= 0.35 and b >= 0.60 and dm >= 0.60 and em <= 0.35
            v["EC0"] = {"status": "SUPPORTED" if ok0 else "REFUTED", "phi_c_SS": a, "phi_c_UU": b, "phi_c_US_at_switch": dm, "phi_c_SU_at_switch": em}

    def gated(res):
        return {"status": "VOID", "why": "prerequisite EC0 failed"} if ok0 is False else res

    v["EC1"] = gated(L.rule_ge(L.paired(us, ss, pc), 0.25, "V16 US vs SS"))
    if su is None or uu is None:
        v["EC2"] = L.inc("cells SU or UU of V = 16 missing")
    else:
        m_su = float(np.mean([pc(r) for r in su]))
        gap = float(np.mean([pc(x) - pc(y) for x, y in zip(uu, su)]))
        v["EC2"] = gated({"status": "SUPPORTED" if (m_su >= 0.50 and gap <= 0.30) else "REFUTED", "phi_c_SU": m_su, "gap_UU_minus_SU": gap})
    a, b = rho_obj(root, th, 16, "US"), rho_obj(root, th, 16, "SS")
    v["EC3"] = gated(L.rule_ge(None if a is None or b is None else [x - y for x, y in zip(a, b)], 0.10, "V16 US vs SS (rho_obj)"))
    ra, rb, rc = cell(root, 16, "US", "rsend"), cell(root, 16, "US", "rheads"), cell(root, 16, "US", "rrecv")
    v["EC4a"] = gated(L.rule_le(L.paired(ra, us, pc), -0.25, "V16 US_rsend vs US"))
    if rb is None or us is None:
        v["EC4b"] = L.inc("cells US_rheads or US of V = 16 missing")
    else:
        d = L.paired(rb, us, pc)
        m, lo, hi = L.ci(d)
        v["EC4b"] = gated({"status": "SUPPORTED" if abs(m) <= 0.25 else "REFUTED", "mean": m, "ci95": [lo, hi], "per_seed": d})
    v["EC4c"] = gated(L.rule_le(L.paired(rc, us, pc), -0.15, "V16 US_rrecv vs US"))
    v["EC5"] = L.rule_ge(L.paired(cell(root, 8, "US"), cell(root, 8, "SS"), pc), 0.25, "V8 US vs SS")
    desc = {"status": "DESCRIPTIVE", "cells": {}, "trajectory_phi_c": {}, "recovery_step_SU": {}}
    for V, cells in CELLS.items():
        for sched, rs in cells:
            rec = cell(root, V, sched, rs)
            if rec is None:
                continue
            key = "V%d %s%s" % (V, sched, ("_" + rs) if rs else "")
            rho = rho_obj(root, th, V, sched, rs)
            desc["cells"][key] = {"phi_class": float(np.mean([pc(r) for r in rec])), "phi_colour": float(np.mean([L.phi(r, "colour") for r in rec])), "B_class": float(np.mean([L.bits(r) for r in rec])),
                                  "rho_obj": None if rho is None else float(np.mean(rho)), "game_acc": float(np.mean([r["game"]["acc"] for r in rec]))}
            steps = sorted({d["step"] for r in rec for d in r["dynamics"] if d["step"] >= SWITCH and "word" in d})
            traj = {}
            for st in steps:
                vals = [phi_at(r, st) for r in rec]
                if all(x is not None for x in vals):
                    traj[str(st)] = float(np.mean(vals))
            desc["trajectory_phi_c"][key] = traj
            if sched == "SU":
                firsts = []
                for r in rec:
                    cross = [d["step"] for d in sorted(r["dynamics"], key=lambda d: d["step"]) if d["step"] > SWITCH and "word" in d and d["word"]["mi_frac"]["shape"] >= 0.5]
                    firsts.append(cross[0] if cross else None)
                desc["recovery_step_SU"][key] = firsts
    v["EC6"] = desc
    v["may_claim"], v["never_claim"] = [], ["that the early commitment of the CIFAR runs is of this kind", "a mechanism of natural images from a small CNN on a synthetic world", "irreversibility (only: not undone within 3,000 steps)", "a theorem about learning dynamics"]
    if v["EC1"]["status"] == "SUPPORTED":
        v["may_claim"].append("in the synthetic world the learned code depends on the order of the training distributions when the final distribution and the budget are the same: a class factor learned first persists after the colour becomes shared")
    if v["EC1"]["status"] == "REFUTED" and v["EC0"]["status"] == "SUPPORTED":
        v["may_claim"].append("in the synthetic world the final code does not depend on what the first half of training looked like: the shortfall is a property of the final distribution, not of a path")
    return v


def report(v):
    L_ = ["BLOCK E9 OF THE PRE-REGISTRATION (is the early commitment reversible?), applied mechanically", ""]
    for k, t in (("EC0", "prerequisites"), ("EC1", "hysteresis, final S, V = 16"), ("EC2", "recovery, final U, V = 16"), ("EC3", "the objective, final S"), ("EC4a", "Sender reset removes the persistence"),
                 ("EC4b", "head reset leaves it"), ("EC4c", "Receiver reset removes part of it"), ("EC5", "hysteresis in the tie regime, V = 8"), ("EC6", "descriptive")):
        d = v[k]
        L_.append("%s  %s: %s  %s" % (k, t, d["status"], L.short(d) if k != "EC6" else json.dumps({a: b for a, b in d.items() if a != "status"}, default=float)[:4000]))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth9_verdict.json", v, ("EC0", "EC1", "EC2", "EC3", "EC4a", "EC4b", "EC4c", "EC5"))
    print(report(v))


if __name__ == "__main__":
    main()
