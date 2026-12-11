"""Block BT of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block BT"), applied mechanically.      python bt_gate.py [--root DIR] > runs_core/bt_report.txt     # also writes runs_core/bt_verdict.json

When does the usage-balance pressure set the symbols in use?  New runs (train_game_bs.py): one word of V = 128 with the recipe of the main sweep, the balance weight 0.3 for the five warm-up epochs and 0.01
after them (EP, early pulse) or 0.01 first and 0.3 after (LP, late pulse), full augmentation and crop-and-flip, seeds 0-4 (bt_V128_{full,crop}_{ep,lp}_s{k}).  References of block CB: w = 0.01 V128_s<k>,
crop_V128_s<k>; the continuous message cont_s<k>, crop_cont_s<k>; w = 0.3 throughout cb_V128_*_b0.3_s<k> (described).  u(e) = symbols in use on the test set after e epochs (metrics.csv, the evaluation row of
epoch index e-1); births(5 -> end) = symbols used at the end and not after epoch 5 (bt_codes.npz); probe = the Sender's linear probe (percent, readouts.json); I(arm) = (full - crop) - (cont - crop_cont),
per seed.  Differences and ratios are per seed with a 95% t interval.
Manipulation checks:  BT0a  every EP run uses >= 96 symbols after epoch 5 (the early pulse fills).  BT0b  every LP run uses <= 60 symbols (full) or <= 40 (crop) after epoch 5 (its first five epochs are the recipe's).
  BT1  (needs BT0b) births in LP: under both policies the mean births(5 -> end) >= 20 with the lower end above 0.
  BT2  (needs BT0b) LP fills: mean u(100) >= 96 under both policies.
  BT3  (needs BT0a) EP retains: r = (u_EP(100) - u_ref(100)) / (u_EP(5) - u_ref(100)) with u_ref the same seed's w = 0.01 reference: under both policies mean r >= 0.75 with the lower end above 0.5.
  BT4  (needs BT0a) EP reverts: under both policies mean r <= 0.25 with the upper end below 0.5.
  BT5  (needs BT0b) the interaction under LP: mean I(LP) >= 5.0, lower end above 0.        BT6  (needs BT0a) the same for EP.
  BT7  (needs BT0b) LP removes at least 5 points of it: mean I(0.01) - I(LP) >= 5.0, lower end above 0.        BT8  (needs BT0a) the same for EP.
  BT-D descriptive: every cell (probe, u after 5, 10, 25, 50, 100 epochs, births and deaths from 5 and from 10 to the end, the game's test accuracy) and I per arm, with the references and block CB.
A failed manipulation check makes the rules that need it VOID.  A rule with a missing run is INCOMPLETE; the gate stops on a run whose stored arguments are not those of its cell, and refuses to overwrite a complete
verdict file with an all-INCOMPLETE one.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

import cb_gate as CB
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2, 3, 4)
T975 = {2: 12.706204736, 3: 4.30265273, 4: 3.182446305, 5: 2.776445105}          # the 97.5% points of Student t for n = 2..5 values
POLICIES = ("full", "crop")
ARMS = {"ep": (0.3, 0.01), "lp": (0.01, 0.3)}
FIXED = dict({k: v for k, v in CB.FIXED.items()}, balance_switch=5, save_epochs="5,10,25,50", workers=6)
FILL, LP5_MAX, BIRTHS, KEEP, KEEP_LO, BACK, BACK_HI, THR = 96.0, {"full": 60.0, "crop": 40.0}, 20.0, 0.75, 0.5, 0.25, 0.5, 5.0
RULES = ["BT0a", "BT0b", "BT1", "BT2", "BT3", "BT4", "BT5", "BT6", "BT7", "BT8"]
NEEDS = {"BT1": "BT0b", "BT2": "BT0b", "BT3": "BT0a", "BT4": "BT0a", "BT5": "BT0b", "BT6": "BT0a", "BT7": "BT0b", "BT8": "BT0a"}


def name(pol, arm, s):
    return "bt_V128_%s_%s_s%d" % (pol, arm, s)


def used_at(root, run, e):
    """u(e): the evaluation row of epoch index e-1 in metrics.csv, or None"""
    try:
        for r in csv.DictReader(open(os.path.join(root, "runs", run, "metrics.csv"))):
            if r.get("used") not in (None, "") and int(r["epoch"]) == e - 1:
                return float(r["used"])
    except OSError:
        pass
    return None


def load(root):
    """every BT run's numbers; None entries where a file is missing.  Stops on wrong arguments."""
    z_path = os.path.join(root, "runs_core", "stability", "bt_codes.npz")
    z = np.load(z_path, allow_pickle=False) if os.path.exists(z_path) else None
    out = {}
    for arm, (w0, w1) in ARMS.items():
        for pol in POLICIES:
            for s in SEEDS:
                run = name(pol, arm, s)
                CB.check_args(root, run, dict(FIXED, balance=w0, balance_to=w1, seed=s), pol)
                d = {"probe": CB.probe(root, run), "acc": CB.metric_last(root, run, "test_acc")}
                for e in (5, 10, 25, 50, 100):
                    d["u%d" % e] = used_at(root, run, e)
                for a in ("5", "10", "final"):
                    d["set" + a] = set(np.unique(z["%s:%s" % (run, a)]).tolist()) if z is not None and "%s:%s" % (run, a) in z.files else None
                out[(arm, pol, s)] = d
    return out


def interval(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = T975[len(x)] * float(x.std(ddof=1)) / math.sqrt(len(x))
    return m, m - h, m + h


def rule_thr(d, thr):
    m, lo, hi = interval(d)
    return {"status": "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": thr, "per_seed": [float(a) for a in d]}


def have(*xs):
    return all(x is not None for x in xs)


def decide(root):
    D = load(root)
    refs = {(pol, w): CB.cell(root, pol, w) for pol in POLICIES for w in ("0.01", "cont", "0.3")}
    v = {}

    def vals(arm, pol, key):
        out = [D[(arm, pol, s)][key] for s in SEEDS]
        return out if have(*out) else None

    # manipulation checks
    for rule, arm, ok in (("BT0a", "ep", lambda pol, u: u >= FILL), ("BT0b", "lp", lambda pol, u: u <= LP5_MAX[pol])):
        u5 = {pol: vals(arm, pol, "u5") for pol in POLICIES}
        if any(x is None for x in u5.values()):
            v[rule] = L.inc("runs of %s are missing" % arm.upper())
        else:
            v[rule] = {"status": "SUPPORTED" if all(ok(pol, u) for pol in POLICIES for u in u5[pol]) else "REFUTED", "u5": u5}

    def births(pol, s):
        d = D[("lp", pol, s)]
        return None if d["set5"] is None or d["setfinal"] is None else len(d["setfinal"] - d["set5"])

    def retention(pol, s):
        d, ref = D[("ep", pol, s)], refs[(pol, "0.01")]["used"][s]
        if not have(d["u5"], d["u100"], ref) or d["u5"] - ref <= 0:
            return None
        return (d["u100"] - ref) / (d["u5"] - ref)

    def interaction(arm):
        f = vals(arm, "full", "probe")
        c = vals(arm, "crop", "probe")
        cf, cc = refs[("full", "cont")]["probe"], refs[("crop", "cont")]["probe"]
        if f is None or c is None or not have(*cf, *cc):
            return None
        return [(f[i] - c[i]) - (cf[i] - cc[i]) for i in range(len(SEEDS))]

    P = {k: refs[k]["probe"] for k in refs}
    I0 = None
    if have(*(x for k in (("full", "0.01"), ("crop", "0.01"), ("full", "cont"), ("crop", "cont")) for x in P[k])):
        I0 = [(P[("full", "0.01")][i] - P[("crop", "0.01")][i]) - (P[("full", "cont")][i] - P[("crop", "cont")][i]) for i in range(len(SEEDS))]

    def per_policy(fn, ok):
        cells = {}
        for pol in POLICIES:
            x = [fn(pol, s) for s in SEEDS]
            if not have(*x):
                return L.inc("a run or an export is missing")
            m, lo, hi = interval(x)
            cells[pol] = {"mean": m, "ci95": [lo, hi], "per_seed": [float(a) for a in x], "ok": bool(ok(m, lo, hi))}
        return {"status": "SUPPORTED" if all(c["ok"] for c in cells.values()) else "REFUTED", "cells": cells}

    def filled():
        cells = {pol: vals("lp", pol, "u100") for pol in POLICIES}
        if any(x is None for x in cells.values()):
            return L.inc("LP runs are missing")
        m = {pol: float(np.mean(x)) for pol, x in cells.items()}
        return {"status": "SUPPORTED" if all(a >= FILL for a in m.values()) else "REFUTED", "mean_u100": m, "threshold": FILL}

    def interaction_rule(arm, minus=False):
        I = interaction(arm)
        if I is None or (minus and I0 is None):
            return L.inc("runs missing")
        d = [I0[i] - I[i] for i in range(len(SEEDS))] if minus else I
        return rule_thr(d, THR)

    raw = {"BT1": lambda: per_policy(births, lambda m, lo, hi: m >= BIRTHS and lo > 0), "BT2": filled,
           "BT3": lambda: per_policy(retention, lambda m, lo, hi: m >= KEEP and lo > KEEP_LO), "BT4": lambda: per_policy(retention, lambda m, lo, hi: m <= BACK and hi < BACK_HI),
           "BT5": lambda: interaction_rule("lp"), "BT6": lambda: interaction_rule("ep"), "BT7": lambda: interaction_rule("lp", True), "BT8": lambda: interaction_rule("ep", True)}
    for rule, fn in raw.items():
        r = fn()
        need = v[NEEDS[rule]]["status"]
        if r["status"] == "INCOMPLETE" or need == "SUPPORTED":
            v[rule] = r
        elif need == "INCOMPLETE":
            v[rule] = L.inc("the manipulation check %s is incomplete" % NEEDS[rule])
        else:
            v[rule] = {"status": "VOID", "why": "the manipulation check %s failed" % NEEDS[rule], "would_be": r}

    desc = {"status": "DESCRIPTIVE", "cells": {}, "interaction": {}}
    for arm in ARMS:
        for pol in POLICIES:
            c = {}
            for key in ("probe", "acc", "u5", "u10", "u25", "u50", "u100"):
                x = vals(arm, pol, key)
                if x is not None:
                    c[key] = float(np.mean(x))
                    c[key + "_seeds"] = x
            for a in ("5", "10"):
                if all(D[(arm, pol, s)]["set" + a] is not None and D[(arm, pol, s)]["setfinal"] is not None for s in SEEDS):
                    c["births_from_" + a] = [len(D[(arm, pol, s)]["setfinal"] - D[(arm, pol, s)]["set" + a]) for s in SEEDS]
                    c["deaths_from_" + a] = [len(D[(arm, pol, s)]["set" + a] - D[(arm, pol, s)]["setfinal"]) for s in SEEDS]
            desc["cells"]["%s_%s" % (arm, pol)] = c
        I = interaction(arm)
        if I is not None:
            m, lo, hi = interval(I)
            desc["interaction"][arm] = {"mean": m, "ci95": [lo, hi], "per_seed": I}
    for w in ("0.01", "0.3"):
        for pol in POLICIES:
            c = refs[(pol, w)]
            if have(*c["probe"], *c["used"], *c["acc"]):
                desc["cells"]["ref%s_%s" % (w, pol)] = {"probe": float(np.mean(c["probe"])), "u100": float(np.mean(c["used"])), "acc": float(np.mean(c["acc"]))}
    if I0 is not None:
        m, lo, hi = interval(I0)
        desc["interaction"]["0.01"] = {"mean": m, "ci95": [lo, hi], "per_seed": I0}
    v["BT-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), never()
    return v


def never():
    return ["that the timing arms change only the number of symbols in use: while the weight 0.3 applies, it also changes the gradient that the backbone receives",
            "anything beyond CIFAR-10, one word of V = 128, this recipe, 100 epochs and a switch after the five warm-up epochs", "that a lock-in, or its absence, holds for other penalties or later switches",
            "anything about the continuous message or other alphabet sizes"]


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["BT1"] == "SUPPORTED":
        out.append("a 30 times stronger usage-balance weight applied after the warm-up brings at least 20 new symbols into use on average under both policies: the set in use after epoch 5 is not locked against a later penalty")
    elif st["BT1"] == "REFUTED":
        out.append("after the warm-up even a 30 times stronger usage-balance weight brings fewer than 20 new symbols into use on average under some policy")
    if st["BT3"] == "SUPPORTED":
        out.append("symbols brought into use during the warm-up stay in use under the recipe's weight: under the same objective for the last 95 epochs the number in use depends on the history")
    elif st["BT4"] == "SUPPORTED":
        out.append("once the strong penalty is removed after the warm-up, the number in use returns toward the recipe's: it follows the current objective")
    elif st["BT3"] == st["BT4"] == "REFUTED":
        out.append("after the early pulse the number in use is neither largely kept nor largely given up: the report gives the retention")
    for rule, arm in (("BT6", "early"), ("BT5", "late")):
        if st[rule] == "SUPPORTED":
            out.append("with the codebook-usage pressure applied %s, the interaction stays at least 5 points" % ("only during the warm-up" if arm == "early" else "only after the warm-up"))
    for rule, arm in (("BT8", "early"), ("BT7", "late")):
        if st[rule] == "SUPPORTED":
            out.append("the %s pulse removes at least 5 points of the interaction: block CB's reading is revised" % arm)
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK BT OF THE PRE-REGISTRATION (when does the usage-balance pressure set the symbols in use?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out += ["", "BT-D, cell means: symbols used after 5/10/25/50/100 epochs; probe (percent); the game's test accuracy; births and deaths from epoch 5 to the end"]
    for key, c in v["BT-D"]["cells"].items():
        u = "/".join("%.1f" % c[k] if k in c else "-" for k in ("u5", "u10", "u25", "u50", "u100"))
        b = "births %s deaths %s" % (c.get("births_from_5"), c.get("deaths_from_5")) if "births_from_5" in c else ""
        out.append("  %-14s used %-32s probe %s  acc %s  %s" % (key, u, "%.2f" % c["probe"] if "probe" in c else "-", "%.4f" % c["acc"] if "acc" in c else "-", b))
    for w, d in v["BT-D"]["interaction"].items():
        out.append("  interaction %-5s %+.2f [%+.2f, %+.2f]  per seed %s" % (w, d["mean"], d["ci95"][0], d["ci95"][1], " ".join("%+.2f" % x for x in d["per_seed"])))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "bt_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()
