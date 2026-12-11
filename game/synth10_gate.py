"""Block E10 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E10"), applied mechanically to runs_synth/syn10_*/{eval.json, codes.npy}.

    python synth10_gate.py [--root DIR] > runs_core/synth10_report.txt          # also writes runs_core/synth10_verdict.json

Does raising the number of symbols that a word USES, at a fixed nominal vocabulary, let the class factor in?  Cells: the worlds d0 (w6_colour_shared) at V = 8, 16, 32 and d4 (w7_pos0_s) at V = 64, 128, 256; arms B (the
recipe of block E7: balance 0.01), R (the same plus the revival of unused symbols, train_synth_r.py --revive_every 100 --revive_until 4500) and, at d4 V = 256 and d0 V = 16 only, P (balance 0.1, no revival); seeds
90-94, shared by the arms (the same seed: the same initial weights and training-batch stream).  Per run: B = the Sender backbone's linear-probe bits about the class (sender.shape.bits); k = the number of distinct
symbols of the final word on the 5,184 clean latent states (codes.npy); I = I(M; b) of that code (the finite-alphabet theory); rho_obj = I / I_opt(V) with I_opt from the frozen runs_core/synth_theory_predictions_w10.json.
Differences are paired by seed with a 95% t interval.  PRIMARY cells: (d4, 256), (d4, 128), (d0, 16); NEGATIVE CONTROLS: (d4, 64), below the 72 colour-by-position states, and (d0, 8), at the 8 colour states.
  E10-0  manipulation check: in every primary cell the mean k/V of R is >= 0.75 and the paired difference of k/V (R - B) is >= 0.25 on average with the lower end of its interval above 0.  A cell passes or fails on
         its own; the rules that use a failing cell are VOID.  A negative control passes when the mean k/V of R is >= 0.75 and the difference (R - B) is above 0 with its interval above 0.
  E10-1  d4, V = 256: the paired difference of B (R - B) is >= 1.0 bit on average, its interval above 0, and the mean B of R is >= 1.29 bit.     E10-2  the same at d4, V = 128.
  E10-3  negative control d4, V = 64: the mean B of R is < 1.0 bit.
  E10-4  d0, V = 16: the mean B of R is >= 1.29 bit and the paired difference (R - B) is >= 0.5 bit on average with its interval above 0.
  E10-5  negative control d0, V = 8: the mean B of R is < 0.6 bit.
  E10-6  a second route: P at d4, V = 256 reaches a mean k/V >= 0.6 and a mean B >= 1.29 bit.
  E10-7a/b  the intervention raises the information of the word: at d4 V = 256 (a) and d0 V = 16 (b) the paired difference of rho_obj (R - B) is >= 0.10 on average with its interval above 0.
  E10-D  descriptive: every cell and arm (B, k, I, rho_obj, the word's shares), the paired differences, the revival events.
A rule with a missing run is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one; a run whose stored arguments differ from the registered arm stops the gate.
"""
import argparse
import json
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(90, 95))
COND = {"d0": "w6_colour_shared", "d4": "w7_pos0_s"}
CELLS = (("d0", 8), ("d0", 16), ("d0", 32), ("d4", 64), ("d4", 128), ("d4", 256))
P_CELLS = (("d4", 256), ("d0", 16))
PRIMARY = (("d4", 256), ("d4", 128), ("d0", 16))
CONTROLS = (("d4", 64), ("d0", 8))
LEVEL = 1.29
ARMS = {"B": {"balance": 0.01, "revive_every": 0}, "R": {"balance": 0.01, "revive_every": 100, "revive_until": 4500, "revive_margin": 0.5, "revive_noise": 0.05, "revive_probe": 1024},
        "P": {"balance": 0.1, "revive_every": 0}}
FIXED = {"bg_contrast": 0.05, "mode": "discrete", "emit": "argmax", "tau": 1.0, "balance_mode": "all", "steps": 6000, "batch_size": 128, "lr": 1e-3, "wd": 1e-2, "warmup": 300, "arch": "small", "phases": "",
         "pretrain": "", "reset": ""}


def name(w, V, arm, s):
    return "syn10_%s_V%d_%s_s%d" % (w, V, arm, s)


def check_args(r, w, V, arm, s, nm):
    a = r.get("args", {})
    want = dict(FIXED, cond=COND[w], vocab=V, seed=s, **ARMS[arm])
    bad = {k: (a.get(k), x) for k, x in want.items() if a.get(k) != x}
    if bad:
        raise SystemExit("run %s does not have the registered arguments: %s" % (nm, bad))


def theory(root):
    try:
        return json.load(open(os.path.join(root, "runs_core", "synth_theory_predictions_w10.json")))
    except (OSError, ValueError):
        return None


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
        check_args(r, w, V, arm, s, nm)
        p = os.path.join(root, "runs_synth", nm, "codes.npy")
        if not os.path.exists(p):
            return None
        codes = np.load(p)
        k = int(np.unique(codes).size)
        I = L.learned_info(root, nm, r["eps"], V)
        Iopt = th["worlds"][w]["per_V"][str(V)]["I_opt"]
        m = {"B": L.bits(r), "k": k, "kV": k / V, "I": I, "rho": I / Iopt, "phi": {f: r["word"]["mi_frac"][f] for f in ("shape", "colour", "pos")}}
        rv = r.get("revival") or {}
        m["revived_total"] = rv.get("revived_total", 0)
        m["events"] = [[e["step"], e.get("used_in_training"), e.get("dead"), e.get("revived")] for e in rv.get("events", [])]
        out.append(m)
    return out


def diffs(a, b, key):
    return [x[key] - y[key] for x, y in zip(a, b)]


def mean(c, key):
    return float(np.mean([x[key] for x in c]))


def manipulation(Rc, Bc, primary):
    d = diffs(Rc, Bc, "kV")
    m, lo, hi = L.ci(d)
    ok = mean(Rc, "kV") >= 0.75 and lo > 0 and (m >= 0.25 if primary else m > 0)
    return {"pass": bool(ok), "kV_R": mean(Rc, "kV"), "kV_B": mean(Bc, "kV"), "diff": m, "ci95": [lo, hi]}


def b_rule(Rc, Bc, min_diff, min_level):
    d = diffs(Rc, Bc, "B")
    m, lo, hi = L.ci(d)
    ok = m >= min_diff and lo > 0 and mean(Rc, "B") >= min_level
    return {"status": "SUPPORTED" if ok else "REFUTED", "mean": m, "ci95": [lo, hi], "B_R": mean(Rc, "B"), "B_B": mean(Bc, "B"), "per_seed": d}


def level_rule(Rc, below):
    x = [r["B"] for r in Rc]
    m, lo, hi = L.ci(x)
    return {"status": "SUPPORTED" if m < below else "REFUTED", "B_R": m, "ci95": [lo, hi], "threshold": below, "per_seed": x}


def decide(root):
    th = theory(root)
    C = {(w, V, arm): cell(root, th, w, V, arm) for w, V in CELLS for arm in ("B", "R")}
    C.update({(w, V, "P"): cell(root, th, w, V, "P") for w, V in P_CELLS})
    v = {}
    man = {}
    for w, V in PRIMARY + CONTROLS:
        Rc, Bc = C[(w, V, "R")], C[(w, V, "B")]
        man["%s_V%d" % (w, V)] = None if Rc is None or Bc is None else manipulation(Rc, Bc, (w, V) in PRIMARY)
    prim = [man["%s_V%d" % c] for c in PRIMARY]
    if any(x is None for x in prim):
        v["E10-0"] = L.inc("a run of a primary cell is missing")
    else:
        v["E10-0"] = {"status": "SUPPORTED" if all(x["pass"] for x in prim) else "REFUTED"}
    v["E10-0"]["cells"] = man

    def gated(w, V, fn):
        m = man["%s_V%d" % (w, V)]
        if m is None:
            return L.inc("a run of the cell (%s, V = %d) is missing" % (w, V))
        if not m["pass"]:
            return {"status": "VOID", "why": "the manipulation check failed in this cell"}
        return fn(C[(w, V, "R")], C[(w, V, "B")])

    v["E10-1"] = gated("d4", 256, lambda R, B: b_rule(R, B, 1.0, LEVEL))
    v["E10-2"] = gated("d4", 128, lambda R, B: b_rule(R, B, 1.0, LEVEL))
    v["E10-3"] = gated("d4", 64, lambda R, B: level_rule(R, 1.0))
    v["E10-4"] = gated("d0", 16, lambda R, B: b_rule(R, B, 0.5, LEVEL))
    v["E10-5"] = gated("d0", 8, lambda R, B: level_rule(R, 0.6))
    Pc = C[("d4", 256, "P")]
    if Pc is None:
        v["E10-6"] = L.inc("a run of the P cell of d4, V = 256 is missing")
    else:
        v["E10-6"] = {"status": "SUPPORTED" if mean(Pc, "kV") >= 0.6 and mean(Pc, "B") >= LEVEL else "REFUTED", "kV_P": mean(Pc, "kV"), "B_P": mean(Pc, "B")}

    def rho_rule(R, B):
        return L.rule_ge(diffs(R, B, "rho"), 0.10, "rho_obj")

    v["E10-7a"] = gated("d4", 256, rho_rule)
    v["E10-7b"] = gated("d0", 16, rho_rule)
    desc = {"status": "DESCRIPTIVE", "cells": {}, "paired": {}}
    for (w, V, arm), c in sorted(C.items()):
        if c is None:
            continue
        desc["cells"]["%s_V%d_%s" % (w, V, arm)] = {"B": mean(c, "B"), "B_seeds": [x["B"] for x in c], "k": mean(c, "k"), "kV": mean(c, "kV"), "I": mean(c, "I"), "rho_obj": mean(c, "rho"),
                                                    "phi": {f: float(np.mean([x["phi"][f] for x in c])) for f in ("shape", "colour", "pos")}, "revived_total": mean(c, "revived_total")}
        if arm == "R":
            desc["cells"]["%s_V%d_%s" % (w, V, arm)]["events_first_seed"] = c[0]["events"]
    for w, V in CELLS:
        for arm in ("R", "P"):
            if C.get((w, V, arm)) is None or C.get((w, V, "B")) is None:
                continue
            out = {}
            for key in ("B", "k", "I", "rho"):
                m, lo, hi = L.ci(diffs(C[(w, V, arm)], C[(w, V, "B")], key))
                out[key] = [m, lo, hi]
            desc["paired"]["%s_V%d_%s-B" % (w, V, arm)] = out
    v["E10-D"] = desc
    v["may_claim"] = claims(v, desc)
    v["never_claim"] = ["anything about CIFAR-10 or natural images", "that reviving unused symbols is a good training method", "that the threshold equals the number of competitor states",
                        "a capacity law", "that unused symbols are the only cause of the shortfall against the information-optimal code", "a theorem"]
    return v


def claims(v, desc):
    st = {k: v[k]["status"] for k in ("E10-0", "E10-1", "E10-2", "E10-3", "E10-4", "E10-5", "E10-6", "E10-7a", "E10-7b")}
    out = []
    controls_failed = [k for k in ("E10-3", "E10-5") if st[k] == "REFUTED"]
    if controls_failed:
        out.append("a negative control failed (%s): the revival changes how the class is learned even where the word cannot make room for it, so no gain at a larger V can be attributed to the codebook size" % ", ".join(controls_failed))
    else:
        if st["E10-1"] == "SUPPORTED" and st["E10-2"] == "SUPPORTED" and st["E10-3"] == "SUPPORTED":
            out.append("in the synthetic world d4, making the word use more of its symbols (reviving the unused ones) brings the class into the Sender backbone at V = 128 and 256, where the standard recipe leaves it out, but not at V = 64, below the 72 colour-by-position states")
        if st["E10-4"] == "SUPPORTED" and st["E10-5"] == "SUPPORTED":
            out.append("in the synthetic world d0, the same revival brings the class in at V = 16 and not at V = 8, the number of colour states")
    for k, cellname in (("E10-1", "d4_V256_R-B"), ("E10-2", "d4_V128_R-B"), ("E10-4", "d0_V16_R-B")):
        if st[k] == "REFUTED":
            d = desc["paired"].get(cellname, {})
            out.append("%s: in this cell the revival raised the number of symbols used without meeting the class criterion (change of the class bits %+.2f, of I(M; b) %+.2f bit): filling the codebook did not by itself bring the class in as the threshold read off blocks E7/E7b predicted" % (
                k, d.get("B", [float("nan")])[0], d.get("I", [float("nan")])[0]))
    if st["E10-6"] == "SUPPORTED":
        out.append("at d4, V = 256 a ten times stronger usage-balance weight also fills the codebook and brings the class in (this arm has no negative control)")
    return out


def report(v):
    L_ = ["BLOCK E10 OF THE PRE-REGISTRATION (does the used codebook, not the nominal vocabulary, decide when the class enters?), applied mechanically", ""]
    L_.append("E10-0  manipulation check: %s  %s" % (v["E10-0"]["status"], json.dumps(v["E10-0"].get("cells"), default=float)))
    for k, t in (("E10-1", "d4 V256: revival brings the class in"), ("E10-2", "d4 V128: the same"), ("E10-3", "negative control d4 V64"), ("E10-4", "d0 V16: revival brings the class in"),
                 ("E10-5", "negative control d0 V8"), ("E10-6", "P (balance 0.1) at d4 V256"), ("E10-7a", "rho_obj rises at d4 V256"), ("E10-7b", "rho_obj rises at d0 V16")):
        L_.append("%s  %s: %s  %s" % (k, t, v[k]["status"], L.short(v[k])))
    L_.append("")
    L_.append("E10-D  every cell (means over the five seeds): B = class probe bits, k = symbols used on the clean states, I = I(M; b), rho_obj = I / I_opt, phi = the word's shares")
    for key, c in v["E10-D"]["cells"].items():
        L_.append("  %-12s B %5.2f  [%s]   k %6.1f  k/V %.2f   I %5.2f  rho_obj %.3f   phi shape %.2f colour %.2f pos %.2f   revived %.0f" % (
            key, c["B"], " ".join("%.2f" % x for x in c["B_seeds"]), c["k"], c["kV"], c["I"], c["rho_obj"], c["phi"]["shape"], c["phi"]["colour"], c["phi"]["pos"], c["revived_total"]))
    L_.append("  paired differences against B (mean [95% t interval]):")
    for key, d in v["E10-D"]["paired"].items():
        L_.append("  %-16s " % key + "   ".join("%s %+.3f [%+.3f, %+.3f]" % (m, d[m][0], d[m][1], d[m][2]) for m in ("B", "k", "I", "rho")))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth10_verdict.json", v, ("E10-0", "E10-1", "E10-2", "E10-3", "E10-4", "E10-5", "E10-6", "E10-7a", "E10-7b"))
    print(report(v))


if __name__ == "__main__":
    main()
