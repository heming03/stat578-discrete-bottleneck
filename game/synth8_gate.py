"""Block E8 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E8"), applied mechanically to runs_synth/syn8_*/{eval.json,codes.npy}.

    python synth8_gate.py [--root DIR] > runs_core/synth8_report.txt          # also writes runs_core/synth8_verdict.json

Does making the class factor easy to read change what the word takes?  Two worlds: s6 = the colour-shared world of block E6 (class and colour both copied into both views; V = 8: the objective is TIED between a code
with and a code without the class, V = 16, 64: the class is needed), st = the strict world (class copied, colour shared but noisy: the class is strictly the better factor at every V).  Initialisations of the
backbones before the game (train_synth_x.py --pretrain): none (random), cb = both agents pretrained to read the class, cs = Sender only, cr = Receiver only, kb = both agents pretrained on the colour (the control for
'any pretraining'), ckb = both agents pretrained on class and colour.  Seeds 40-44 (paired across initialisations: the same seed has the same training-batch stream and the same random weights before pretraining).
phi_c = the share of the class factor's entropy identified by the word (word.mi_frac.shape); rho_obj = I(M; b) of the learned code / I_opt of the best code of the same size (synth_theory_predictions_w8.json).
  EA0  manipulation check (prerequisite): in every pretrained run each pretrained agent's backbone reads the pretrained factor (probe bits after >= 2.0 for the class, >= 2.5 for the colour) and read the class
       with <= 1.0 bit before.  A cell that fails is reported and its comparisons are VOID.
  EA1  tie regime (s6, V = 8): mean over seeds of phi_c(cb) - phi_c(none) >= +0.30, lower end of the 95% t interval above 0.
  EA2  where the class is needed (s6, V = 16): mean of rho_obj(ckb) - rho_obj(none) >= +0.15, lower end above 0.
  EA3  specificity (s6, V = 8 and 16): the mean over the two V of mean[phi_c(kb) - phi_c(none)] <= +0.10 (making the colour more readable does not select the class).
  EA4  the gap of block E6 replicates (s6, random initialisation): at V = 16 and 64 the mean rho_obj <= 0.75 and the mean phi_c <= 0.35; at V = 8 the mean rho_obj <= 0.80.
  EA5a strict world (st, V = 6, random initialisation): mean rho_obj <= 0.85 and mean phi_c <= 0.60 (the learned word falls short of an optimum that is not tied).
  EA5b strict world (st, V = 6): mean of rho_obj(cb) - rho_obj(none) >= +0.15, lower end above 0.
  EA6  which agent (s6, V = 8): mean of phi_c(cr) - phi_c(cs) >= +0.10 (a class factor that only the Receiver can read reaches the word more than one that only the Sender can read).
  EA7  descriptive: cell means of phi_c, phi_colour, the Sender's class bits B, rho_obj, game accuracy, the manipulation values.
A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = tuple(range(40, 45))
CELLS = {("s6", 8): ("none", "cb", "cs", "cr", "kb", "ckb"), ("s6", 16): ("none", "cb", "cs", "cr", "kb", "ckb"), ("s6", 64): ("none", "cb", "ckb"),
         ("st", 6): ("none", "cb", "kb"), ("st", 16): ("none", "cb", "kb")}
AGENTS = {"cb": ("sender", "receiver"), "cs": ("sender",), "cr": ("receiver",), "kb": ("sender", "receiver"), "ckb": ("sender", "receiver")}
FACTORS_OF = {"cb": ("shape",), "cs": ("shape",), "cr": ("shape",), "kb": ("colour",), "ckb": ("shape", "colour")}
NEEDED_BITS = {"shape": 2.0, "colour": 2.5}


def name(w, V, i, s):
    return "syn8_%s_V%d_%s_s%d" % (w, V, i, s)


def cell(root, w, V, i):
    return L.cell(root, lambda s: name(w, V, i, s), SEEDS)


def theory(root):
    try:
        return json.load(open(os.path.join(root, "runs_core", "synth_theory_predictions_w8.json")))
    except (OSError, ValueError):
        return None


def rho_obj_cell(root, th, w, V, i):
    rs = cell(root, w, V, i)
    if rs is None or th is None:
        return None
    opt = th["worlds"][w]["per_V"][str(V)]["I_opt"]
    vals = [L.learned_info(root, name(w, V, i, s), r["eps"], V) for s, r in zip(SEEDS, rs)]
    return None if any(v is None for v in vals) else [v / opt for v in vals]


def manip_ok(rs, init):
    """True when every run of the cell passed the manipulation check (EA0), None when the cell is not a pretrained one."""
    if init == "none":
        return None
    for r in rs:
        pre = (r.get("pretrain") or {}).get("agents") or {}
        for ag in AGENTS[init]:
            if ag not in pre:
                return False
            for f in FACTORS_OF[init]:
                if not pre[ag]["after"][f] >= NEEDED_BITS[f]:
                    return False
            if pre[ag]["before"]["shape"] > 1.0:
                return False
    return True


def decide(root):
    th = theory(root)
    v = {}
    # EA0
    bad, total, missing = [], 0, False
    for (w, V), inits in CELLS.items():
        for i in inits:
            if i == "none":
                continue
            rs = cell(root, w, V, i)
            if rs is None:
                missing = True
                continue
            total += 1
            if not manip_ok(rs, i):
                bad.append("%s V%d %s" % (w, V, i))
    v["EA0"] = L.inc("some pretrained cells are missing") if missing else {"status": "SUPPORTED" if not bad else "REFUTED", "cells_checked": total, "failed_cells": bad}
    failed = set(bad)

    def void(w, V, *inits):
        return any("%s V%d %s" % (w, V, i) in failed for i in inits)

    def two(w, V, a, b, fn, thr, kind="ge"):
        if void(w, V, a, b):
            return {"status": "VOID", "why": "the manipulation check failed in a cell of this comparison"}
        d = L.paired(cell(root, w, V, a), cell(root, w, V, b), fn)
        return (L.rule_ge if kind == "ge" else L.rule_le)(d, thr, "%s V%d %s vs %s" % (w, V, a, b))

    v["EA1"] = two("s6", 8, "cb", "none", lambda r: L.phi(r, "shape"), 0.30)
    # EA2: rho_obj difference
    if void("s6", 16, "ckb"):
        v["EA2"] = {"status": "VOID", "why": "the manipulation check failed in a cell of this comparison"}
    else:
        a, b = rho_obj_cell(root, th, "s6", 16, "ckb"), rho_obj_cell(root, th, "s6", 16, "none")
        v["EA2"] = L.rule_ge(None if a is None or b is None else [x - y for x, y in zip(a, b)], 0.15, "s6 V16 ckb vs none (or the theory file)")
    # EA3
    ds = []
    for V in (8, 16):
        if void("s6", V, "kb"):
            ds = None
            break
        d = L.paired(cell(root, "s6", V, "kb"), cell(root, "s6", V, "none"), lambda r: L.phi(r, "shape"))
        if d is None:
            ds = "missing"
            break
        ds.append(d)
    v["EA3"] = ({"status": "VOID", "why": "the manipulation check failed"} if ds is None else L.inc("cells of EA3 missing") if ds == "missing" else
                L.rule_le([float(np.mean([ds[0][k], ds[1][k]])) for k in range(len(SEEDS))], 0.10, "EA3"))
    # EA4
    parts = {}
    for V, thr_rho, thr_phi in ((8, 0.80, None), (16, 0.75, 0.35), (64, 0.75, 0.35)):
        rho, rs = rho_obj_cell(root, th, "s6", V, "none"), cell(root, "s6", V, "none")
        if rho is None or rs is None:
            parts[V] = None
            continue
        mr = float(np.mean(rho))
        mp = float(np.mean([L.phi(r, "shape") for r in rs]))
        parts[V] = {"rho_obj": mr, "phi_c": mp, "ok": mr <= thr_rho and (thr_phi is None or mp <= thr_phi)}
    v["EA4"] = L.inc("cells of the random initialisation of s6 missing") if any(x is None for x in parts.values()) else {"status": "SUPPORTED" if all(x["ok"] for x in parts.values()) else "REFUTED", "by_V": {str(k): x for k, x in parts.items()}}
    # EA5
    rho, rs = rho_obj_cell(root, th, "st", 6, "none"), cell(root, "st", 6, "none")
    if rho is None or rs is None:
        v["EA5a"] = L.inc("the random-initialisation cell of st at V = 6 missing")
    else:
        mr, mp = float(np.mean(rho)), float(np.mean([L.phi(r, "shape") for r in rs]))
        v["EA5a"] = {"status": "SUPPORTED" if (mr <= 0.85 and mp <= 0.60) else "REFUTED", "rho_obj": mr, "phi_c": mp}
    if void("st", 6, "cb"):
        v["EA5b"] = {"status": "VOID", "why": "the manipulation check failed in a cell of this comparison"}
    else:
        a, b = rho_obj_cell(root, th, "st", 6, "cb"), rho_obj_cell(root, th, "st", 6, "none")
        v["EA5b"] = L.rule_ge(None if a is None or b is None else [x - y for x, y in zip(a, b)], 0.15, "st V6 cb vs none")
    v["EA6"] = two("s6", 8, "cr", "cs", lambda r: L.phi(r, "shape"), 0.10)
    # EA7
    desc = {"status": "DESCRIPTIVE", "cells": {}}
    for (w, V), inits in CELLS.items():
        for i in inits:
            rs = cell(root, w, V, i)
            if rs is None:
                continue
            rho = rho_obj_cell(root, th, w, V, i)
            desc["cells"]["%s V%d %s" % (w, V, i)] = {"phi_class": float(np.mean([L.phi(r, "shape") for r in rs])), "phi_colour": float(np.mean([L.phi(r, "colour") for r in rs])),
                                                      "B_class": float(np.mean([L.bits(r) for r in rs])), "rho_obj": None if rho is None else float(np.mean(rho)),
                                                      "game_acc": float(np.mean([r["game"]["acc"] for r in rs])), "manipulation_ok": manip_ok(rs, i)}
    v["EA7"] = desc
    v["may_claim"], v["never_claim"] = [], ["that accessibility explains the CIFAR interaction", "that the word is information-optimal or that it is not, for any world other than these two", "a mechanism of natural images from a small CNN on a synthetic world", "a theorem about learning dynamics"]
    if v["EA1"]["status"] == "SUPPORTED":
        v["may_claim"].append("in the synthetic world, where the objective does not distinguish a code with the class from one without it, making the class easy to read at the start decides that the word takes it")
    if v["EA1"]["status"] == "REFUTED":
        v["may_claim"].append("making the class easy to read at the start does not by itself make the word take it where the objective is tied")
    if v["EA2"]["status"] == "SUPPORTED":
        v["may_claim"].append("the shortfall of the learned word relative to the information-optimal code, where the class is needed, shrinks when both factors are easy to read at the start")
    return v


def report(v):
    L_ = ["BLOCK E8 OF THE PRE-REGISTRATION (does making the class factor easy to read change what the word takes?), applied mechanically", ""]
    for k, t in (("EA0", "manipulation check"), ("EA1", "tie regime: accessibility decides (s6, V = 8)"), ("EA2", "accessibility closes the objective gap where the class is needed (s6, V = 16)"),
                 ("EA3", "specificity: colour pretraining does not select the class"), ("EA4", "the gap of block E6 replicates"), ("EA5a", "strict world: the learned word falls short"),
                 ("EA5b", "strict world: accessibility restores the optimum"), ("EA6", "which agent: Receiver-readable class vs Sender-readable class"), ("EA7", "descriptive")):
        d = v[k]
        L_.append("%s  %s: %s  %s" % (k, t, d["status"], L.short(d) if k != "EA7" else json.dumps(d["cells"], default=float)[:3000]))
    L_ += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "synth8_verdict.json", v, ("EA0", "EA1", "EA2", "EA3", "EA4", "EA5a", "EA5b", "EA6"))
    print(report(v))


if __name__ == "__main__":
    main()
