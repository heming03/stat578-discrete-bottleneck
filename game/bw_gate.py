"""Block BW of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block BW"), applied mechanically.      python bw_gate.py [--root DIR] > runs_core/bw_report.txt     # also writes runs_core/bw_verdict.json

When does a late usage-balance push stop working?  Block BT found post hoc that a push of weight 0.3 after the five warm-up epochs brought about 50 (full) and 66 (crop) new symbols into use, all of them within five epochs of
the push, and that the count then stayed.  New runs (train_game_bs.py): one word of V = 128 with the recipe of the main sweep, balance weight 0.01 until epoch P and 0.3 from epoch P on, P = 10, 25, 50, full augmentation,
seeds 0-4 (bw_V128_full_p<P>_s<k>), and crop-and-flip with P = 25, seeds 0-2 (descriptive).  u(e) = symbols in use on the test set after e epochs (metrics.csv); births = symbols in use at the end and not after epoch P
(bw_codes.npz); the references of block BT (LP: P = 5) and block CB (P = 0) are described, not used by a rule.  Differences are per seed with 95% t intervals.
  BW0  manipulation: every full run uses <= 60 symbols after P epochs (its code at the push is the recipe's).  A failure voids BW1-BW5.
  BW1 / BW2 / BW3  the mean number of births of the full runs with P = 10 / 25 / 50 is >= 20, lower end of the 95% interval above 0.
  BW4  later pushes reach fewer symbols: births(P = 10) - births(P = 50) per seed: mean >= 20, lower end above 0.
  BW5  the count freezes after the push: in every full run |u(P + 10) - u(100)| <= 3.
  BW-D descriptive: every cell (symbols in use at P, P + 10 and at the end, births and deaths from P, probe, the game's test accuracy), the crop cell, and the references.
A missing run makes a rule INCOMPLETE; wrong stored arguments stop the gate; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import numpy as np

import bt_gate as B
import cb_gate as CB
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2, 3, 4)
CELLS = (("full", 10, SEEDS), ("full", 25, SEEDS), ("full", 50, SEEDS), ("crop", 25, (0, 1, 2)))
FIXED = dict(B.FIXED, save_epochs="10,25,50,75")
PUSH_MAX, BIRTHS, DROP, FREEZE = 60.0, 20.0, 20.0, 3.0
RULES = ["BW0", "BW1", "BW2", "BW3", "BW4", "BW5"]


def name(pol, p, s):
    return "bw_V128_%s_p%d_s%d" % (pol, p, s)


def load(root):
    z_path = os.path.join(root, "runs_core", "stability", "bw_codes.npz")
    z = np.load(z_path, allow_pickle=False) if os.path.exists(z_path) else None
    out = {}
    for pol, p, seeds in CELLS:
        for s in seeds:
            run = name(pol, p, s)
            CB.check_args(root, run, dict(FIXED, balance=0.01, balance_to=0.3, balance_switch=p, seed=s), pol)
            d = {"probe": CB.probe(root, run), "acc": CB.metric_last(root, run, "test_acc"), "u_push": B.used_at(root, run, p), "u_after": B.used_at(root, run, p + 10), "u_end": B.used_at(root, run, 100)}
            for a, key in ((str(p), "set_push"), ("final", "set_end")):
                d[key] = set(np.unique(z["%s:%s" % (run, a)]).tolist()) if z is not None and "%s:%s" % (run, a) in z.files else None
            out[(pol, p, s)] = d
    return out


def births(d):
    return None if d["set_push"] is None or d["set_end"] is None else len(d["set_end"] - d["set_push"])


def decide(root):
    D = load(root)
    v = {}
    full = {p: [D[("full", p, s)] for s in SEEDS] for p in (10, 25, 50)}
    have = lambda *xs: all(x is not None for x in xs)
    u_push = {p: [d["u_push"] for d in full[p]] for p in full}
    if any(not have(*x) for x in u_push.values()):
        v["BW0"] = L.inc("runs missing")
    else:
        v["BW0"] = {"status": "SUPPORTED" if all(u <= PUSH_MAX for x in u_push.values() for u in x) else "REFUTED", "u_at_push": u_push, "threshold": PUSH_MAX}

    def gated(fn):
        r = fn()
        if r["status"] == "INCOMPLETE" or v["BW0"]["status"] == "SUPPORTED":
            return r
        if v["BW0"]["status"] == "INCOMPLETE":
            return L.inc("the manipulation check BW0 is incomplete")
        return {"status": "VOID", "why": "the manipulation check BW0 failed", "would_be": r}

    def births_rule(p):
        b = [births(d) for d in full[p]]
        if not have(*b):
            return L.inc("runs or the export missing")
        m, lo, hi = B.interval(b)
        return {"status": "SUPPORTED" if (m >= BIRTHS and lo > 0) else "REFUTED", "mean": m, "ci95": [lo, hi], "per_seed": [float(x) for x in b], "threshold": BIRTHS}

    for rule, p in (("BW1", 10), ("BW2", 25), ("BW3", 50)):
        v[rule] = gated(lambda p=p: births_rule(p))

    def drop():
        b10, b50 = [births(d) for d in full[10]], [births(d) for d in full[50]]
        if not have(*b10, *b50):
            return L.inc("runs or the export missing")
        return B.rule_thr([a - c for a, c in zip(b10, b50)], DROP)

    v["BW4"] = gated(drop)

    def freeze():
        gaps = {p: [None if not have(d["u_after"], d["u_end"]) else abs(d["u_after"] - d["u_end"]) for d in full[p]] for p in full}
        if any(not have(*g) for g in gaps.values()):
            return L.inc("runs missing")
        return {"status": "SUPPORTED" if all(x <= FREEZE for g in gaps.values() for x in g) else "REFUTED", "largest_gap": {str(p): float(max(g)) for p, g in gaps.items()}, "threshold": FREEZE}

    v["BW5"] = gated(freeze)
    desc = {"status": "DESCRIPTIVE", "cells": {}}
    for pol, p, seeds in CELLS:
        rows = [D[(pol, p, s)] for s in seeds]
        c = {}
        for key in ("u_push", "u_after", "u_end", "probe", "acc"):
            x = [r[key] for r in rows]
            if have(*x):
                c[key] = float(np.mean(x))
                c[key + "_seeds"] = x
        if all(r["set_push"] is not None and r["set_end"] is not None for r in rows):
            c["births"] = [len(r["set_end"] - r["set_push"]) for r in rows]
            c["deaths"] = [len(r["set_push"] - r["set_end"]) for r in rows]
        desc["cells"]["%s_p%d" % (pol, p)] = c
    v["BW-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), never()
    return v


def never():
    return ["that a push changes only the symbols in use: while 0.3 applies, the backbone's gradient changes too", "that the end of the window is a property of the epoch rather than of the learning-rate phase or of the training so far",
            "anything beyond CIFAR-10, one word of V = 128, this recipe, 100 epochs and a push to weight 0.3", "a mechanism"]


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    ok = [p for r, p in (("BW1", 10), ("BW2", 25), ("BW3", 50)) if st[r] == "SUPPORTED"]
    no = [p for r, p in (("BW1", 10), ("BW2", 25), ("BW3", 50)) if st[r] == "REFUTED"]
    if ok:
        out.append("a push of weight 0.3 at epoch %s still brings at least 20 new symbols into use on average (full augmentation)" % ", ".join(map(str, ok)))
    if no:
        out.append("a push at epoch %s brings fewer than 20 new symbols into use on average (full augmentation)" % ", ".join(map(str, no)))
    if st["BW4"] == "SUPPORTED":
        out.append("later pushes reach fewer symbols: the push at epoch 10 brings at least 20 more new symbols than the push at epoch 50")
    elif st["BW4"] == "REFUTED":
        out.append("the push at epoch 50 is not shown to reach at least 20 fewer symbols than the push at epoch 10")
    if st["BW5"] == "SUPPORTED":
        out.append("after a push the count is constant again within ten epochs (within 3 symbols of its final value in every run)")
    elif st["BW5"] == "REFUTED":
        out.append("in some run the count was still moving more than 3 symbols ten epochs after the push")
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK BW OF THE PRE-REGISTRATION (when does a late usage-balance push stop working?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out += ["", "BW-D, cell means: symbols in use after P epochs, P + 10 epochs and at the end; probe (percent); the game's test accuracy; births and deaths from epoch P (per seed)"]
    for key, c in v["BW-D"]["cells"].items():
        out.append("  %-10s used %s   probe %s  acc %s   births %s deaths %s" % (key, "/".join("%.1f" % c[k] if k in c else "-" for k in ("u_push", "u_after", "u_end")),
                   "%.2f" % c["probe"] if "probe" in c else "-", "%.4f" % c["acc"] if "acc" in c else "-", c.get("births"), c.get("deaths")))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "bw_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()
