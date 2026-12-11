"""Block CB of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block CB"): is the CIFAR-10 interaction of the one-word channel with the colour jitter a matter of how many of its symbols the word
uses?  Applied mechanically to runs/cb_*/{readouts.json, metrics.csv, args.json} and the reference runs of the main sweep.

    python cb_gate.py [--root DIR] > runs_core/cb_report.txt          # also writes runs_core/cb_verdict.json

New runs (train_game.py): one word of V = 128 with the recipe of the main sweep but the usage-balance weight w = 0.1 or 0.3 instead of 0.01, under the full augmentation and crop-and-flip, seeds 0-4
(cb_V128_{full,crop}_b{w}_s{k}).  References: w = 0.01: V128_s<k> and crop_V128_s<k>; the continuous message: cont_s<k> and crop_cont_s<k>.  Measure: the Sender's linear probe (percent, readouts.json); used =
distinct symbols on the test set at the last epoch (metrics.csv).  Interaction of dose w, per seed: I(w) = (full_w - crop_w) - (cont - crop_cont).  Differences are paired by seed with a 95% t interval.
  CB0a manipulation, w = 0.3: the mean number of symbols used is >= 96 of 128 under both policies.  If it fails, CB1-CB3 are VOID.
  CB0b manipulation, w = 0.1: used(0.1) - used(0.01) >= 20 on average with the lower end above 0, under both policies.  If it fails, CB4 is VOID.
  CB1  the interaction survives a filled codebook: mean I(0.3) >= 5.0, lower end above 0.
  CB2  filling the codebook removes at least 5 points of the interaction: mean I(0.01) - I(0.3) >= 5.0, lower end above 0.
  CB3  filling the codebook rescues the crop-only word: mean crop(0.3) - crop(0.01) >= 5.0, lower end above 0.
  CB4  the interaction at the intermediate dose: mean I(0.1) >= 5.0, lower end above 0.
  CB5  descriptive: every cell (probe, symbols used, the game's test accuracy), I(w) for the three doses.
A rule with a missing run is INCOMPLETE; a run whose stored arguments differ from the registered ones stops the gate; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
SEEDS = (0, 1, 2, 3, 4)
DOSES = ("0.1", "0.3")
POLICIES = ("full", "crop")
REF = {("full", "0.01"): "V128_s%d", ("crop", "0.01"): "crop_V128_s%d", ("full", "cont"): "cont_s%d", ("crop", "cont"): "crop_cont_s%d"}
FIXED = {"mode": "discrete", "vocab": 128, "epochs": 100, "emit": "argmax", "tau": 1.0, "balance_mode": "all", "dataset": "cifar10", "batch_size": 128, "lr": 1e-3, "wd": 0.01, "warmup": 5,
         "temperature": 0.1, "n_cand": None, "head": "linear", "n_symbols": 1, "quant": "none", "views": "rgb", "tag_bits": 0, "fast": True}
REF_FIXED = {"0.01": {"mode": "discrete", "vocab": 128, "balance": 0.01, "balance_mode": "all", "emit": "argmax", "tau": 1.0, "epochs": 100, "temperature": 0.1, "batch_size": 128},
             "cont": {"mode": "continuous", "msg_dim": 128, "epochs": 100, "temperature": 0.1, "batch_size": 128, "balance": 0.0}}
MIN_FILL = 96.0
MIN_RISE = 20.0
THR = 5.0
RULES = ("CB0a", "CB0b", "CB1", "CB2", "CB3", "CB4")


def name(pol, w, s):
    return "cb_V128_%s_b%s_s%d" % (pol, w, s)


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def probe(root, run):
    r = jload(os.path.join(root, "runs", run, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def metric_last(root, run, key):
    try:
        rows = [r for r in csv.DictReader(open(os.path.join(root, "runs", run, "metrics.csv"))) if r.get(key) not in (None, "")]
    except OSError:
        return None
    if not rows or int(rows[-1]["epoch"]) != 99:
        return None
    return float(rows[-1][key])


def check_args(root, run, want, aug):
    a = jload(os.path.join(root, "runs", run, "args.json"))
    if a is None:
        if probe(root, run) is not None:
            raise SystemExit("run %s has read-outs but no args.json: its arguments cannot be checked" % run)
        return
    bad = {k: (a.get(k), x) for k, x in want.items() if a.get(k) != x}
    got_aug = a.get("aug") or "full"          # the runs made before the option existed store no aug and used the full policy
    if got_aug != aug:
        bad["aug"] = (got_aug, aug)
    if bad:
        raise SystemExit("run %s does not have the registered arguments: %s" % (run, bad))


def cell(root, pol, w):
    """{probe: [...], used: [...], acc: [...]} per seed; None entries for missing runs"""
    out = {"probe": [], "used": [], "acc": []}
    for s in SEEDS:
        if w in DOSES:
            run = name(pol, w, s)
            check_args(root, run, dict(FIXED, balance=float(w), seed=s), pol)
        else:
            run = REF[(pol, w)] % s
            check_args(root, run, dict(REF_FIXED[w], seed=s), pol)
        out["probe"].append(probe(root, run))
        out["used"].append(metric_last(root, run, "used") if w != "cont" else None)
        out["acc"].append(metric_last(root, run, "test_acc"))
    return out


def missing(*xs):
    return any(v is None for x in xs for v in x)


def interval(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    h = T975[n - 1] * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def rule(d, thr):
    m, lo, hi = interval(d)
    return {"status": "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": thr, "per_seed": [float(x) for x in d]}


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def decide(root):
    C = {(pol, w): cell(root, pol, w) for pol in POLICIES for w in ("0.01",) + DOSES + ("cont",)}
    P = {k: v["probe"] for k, v in C.items()}
    U = {k: v["used"] for k, v in C.items()}

    def interaction(w):
        keys = [("full", w), ("crop", w), ("full", "cont"), ("crop", "cont")]
        if missing(*[P[k] for k in keys]):
            return None
        return sub(sub(P[("full", w)], P[("crop", w)]), sub(P[("full", "cont")], P[("crop", "cont")]))

    v = {}
    if missing(U[("full", "0.3")], U[("crop", "0.3")]):
        v["CB0a"] = {"status": "INCOMPLETE", "why": "runs of w = 0.3 missing"}
    else:
        cells = {pol: float(np.mean(U[(pol, "0.3")])) for pol in POLICIES}
        v["CB0a"] = {"status": "SUPPORTED" if all(x >= MIN_FILL for x in cells.values()) else "REFUTED", "mean_used": cells, "threshold": MIN_FILL}
    if missing(U[("full", "0.1")], U[("crop", "0.1")], U[("full", "0.01")], U[("crop", "0.01")]):
        v["CB0b"] = {"status": "INCOMPLETE", "why": "runs of w = 0.1 or of the references missing"}
    else:
        parts = {pol: rule(sub(U[(pol, "0.1")], U[(pol, "0.01")]), MIN_RISE) for pol in POLICIES}
        v["CB0b"] = {"status": "SUPPORTED" if all(x["status"] == "SUPPORTED" for x in parts.values()) else "REFUTED",
                     "cells": {pol: {a: x[a] for a in ("mean", "ci95")} for pol, x in parts.items()}}

    def gated(prereq, fn):
        r = fn()
        if r["status"] == "INCOMPLETE" or v[prereq]["status"] == "SUPPORTED":
            return r
        if v[prereq]["status"] == "INCOMPLETE":
            return {"status": "INCOMPLETE", "why": "the manipulation check %s is incomplete" % prereq}
        return {"status": "VOID", "why": "the manipulation check %s failed" % prereq, "would_be": r}

    inc = {"status": "INCOMPLETE", "why": "runs missing"}
    v["CB1"] = gated("CB0a", lambda: inc if interaction("0.3") is None else rule(interaction("0.3"), THR))

    def cb2():
        if interaction("0.3") is None or interaction("0.01") is None:
            return inc
        return rule(sub(interaction("0.01"), interaction("0.3")), THR)

    v["CB2"] = gated("CB0a", cb2)
    v["CB3"] = gated("CB0a", lambda: inc if missing(P[("crop", "0.3")], P[("crop", "0.01")]) else rule(sub(P[("crop", "0.3")], P[("crop", "0.01")]), THR))
    v["CB4"] = gated("CB0b", lambda: inc if interaction("0.1") is None else rule(interaction("0.1"), THR))
    desc = {"status": "DESCRIPTIVE", "cells": {}, "interaction": {}}
    for (pol, w), c in C.items():
        if not missing(c["probe"]):
            d = {"probe_seeds": c["probe"], "probe": float(np.mean(c["probe"]))}
            for k in ("used", "acc"):
                if not missing(c[k]):
                    d[k + "_seeds"] = c[k]
                    d[k] = float(np.mean(c[k]))
            desc["cells"]["%s_w%s" % (pol, w)] = d
    for w in ("0.01",) + DOSES:
        I = interaction(w)
        if I is not None:
            m, lo, hi = interval(I)
            desc["interaction"][w] = {"mean": m, "ci95": [lo, hi], "per_seed": I}
    v["CB5"] = desc
    v["may_claim"] = claims(v)
    v["never_claim"] = ["that the usage-balance weight changes only the number of symbols used", "anything beyond CIFAR-10, V = 128, this recipe and 100 epochs", "anything about CIFAR-100",
                        "that unused symbols play no role at other capacities", "that the mechanism is that of the synthetic world"]
    return v


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    I = v["CB5"]["interaction"]
    if st["CB1"] == "SUPPORTED":
        out.append("the extra loss that removing the colour jitter costs the one-word channel remains at least 5 points (%.1f) when a usage-balance weight of 0.3 makes the word use at least 96 of its 128 symbols under both policies"
                   % I["0.3"]["mean"])
    elif st["CB1"] == "REFUTED":
        out.append("with the usage-balance weight 0.3 and at least 96 symbols in use, the interaction does not reach 5 points (%.1f)" % I["0.3"]["mean"])
    if st["CB2"] == "SUPPORTED":
        out.append("filling the codebook removes at least 5 points of the interaction (%.1f at w = 0.01, %.1f at w = 0.3)%s" % (I["0.01"]["mean"], I["0.3"]["mean"],
                   "; part of it remains" if st["CB1"] == "SUPPORTED" else ""))
    elif st["CB2"] == "REFUTED" and st["CB1"] == "SUPPORTED":
        out.append("the interaction is not shown to shrink by 5 points when the codebook is filled: it is not a codebook-use artefact of this recipe")
    if st["CB3"] == "SUPPORTED":
        out.append("filling the codebook raises the crop-only word by at least 5 points")
    if st["CB4"] == "SUPPORTED":
        out.append("at the intermediate weight 0.1, which raises the symbols used by at least 20, the interaction is also at least 5 points (%.1f)" % I["0.1"]["mean"])
    return out


def report(v):
    L = ["BLOCK CB OF THE PRE-REGISTRATION (is the CIFAR-10 interaction of the one-word channel a matter of how many symbols it uses?), applied mechanically", ""]
    for k in RULES:
        d = v[k]
        L.append("%s: %s  %s" % (k, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:900]))
    L.append("")
    L.append("CB5  every cell (means over the seeds): probe (percent), symbols used, the game's test accuracy")
    for key, c in sorted(v["CB5"]["cells"].items()):
        L.append("  %-12s probe %6.2f  [%s]   used %s   game acc %s" % (key, c["probe"], " ".join("%.2f" % x for x in c["probe_seeds"]), "%.1f" % c["used"] if "used" in c else "-",
                                                                     "%.4f" % c["acc"] if "acc" in c else "-"))
    for w, d in v["CB5"]["interaction"].items():
        L.append("  interaction at w = %-5s %+.2f [%+.2f, %+.2f]  per seed %s" % (w, d["mean"], d["ci95"][0], d["ci95"][1], " ".join("%+.2f" % x for x in d["per_seed"])))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "cb_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in RULES) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
