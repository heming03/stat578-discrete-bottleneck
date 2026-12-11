"""Block CUb of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block CUb"): do the history effects of block CU survive when the learning rate is restarted at the switch?  Applied mechanically to
runs/cub_*/readouts.json and the reference runs of block CU and of the main sweep.

    python cub_gate.py [--root DIR] > runs_core/cub_report.txt          # also writes runs_core/cub_verdict.json

The curricula of block CU with the learning-rate schedule restarted at epoch 50 (train_game_curr2.py --lr_restart 1: each half its own 5-epoch warm-up and cosine), one word of V = 128, seeds 0-4:
FFr = full augmentation in both halves, CCr = crop-and-flip in both, FCr = full then crop, CFr = crop then full (the constant policies go through the same code with --aug_to equal to --aug, so all four arms have the
same learning rate at every epoch).  The references without restart (one cosine over 100 epochs) are FF = V128_s<k>, CC = crop_V128_s<k> and FC, CF = cu_V128_FC_s<k>, cu_V128_CF_s<k>.  The measure is the Sender's
linear probe (percent, readouts.json); differences are paired by seed with a 95% t interval.
  CUb0 prerequisite: under the restart the two constant policies still differ: mean FFr - CCr >= 10 points with the lower end above 0.  If it fails, CUb1-CUb4 are VOID.
  CUb1 the trace of a jittered first half survives the restart: mean FCr - CCr >= 3.0, lower end above 0.
  CUb2 the deficit of a jitter-free first half survives the restart: mean FFr - CFr >= 3.0, lower end above 0 (FFr has twice the epochs of full augmentation: history and dose together, as in CU2).
  CUb3 the deficit shrinks under the restart: mean (FF - CF) - (FFr - CFr) >= 5.0, lower end above 0.
  CUb4 the trace shrinks under the restart: mean (FC - CC) - (FCr - CCr) >= 5.0, lower end above 0.
  CUb5 at a fixed dose the order matters under the restart in the direction of CU: mean FCr - CFr >= 3.0, lower end above 0.
  CUb6 descriptive: the cells with their seeds, the retained shares under both schedules, the game's test accuracy and the symbols used at epochs 4 and 99, the floor.
A rule with a missing run is INCOMPLETE; a run whose stored arguments differ from its arm stops the gate; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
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
ARMS = {"FFr": ("full", "full"), "CCr": ("crop", "crop"), "FCr": ("full", "crop"), "CFr": ("crop", "full")}
REFS = {"FF": "V128_s%d", "CC": "crop_V128_s%d", "FC": "cu_V128_FC_s%d", "CF": "cu_V128_CF_s%d"}
FIXED = {"mode": "discrete", "vocab": 128, "epochs": 100, "emit": "argmax", "tau": 1.0, "balance": 0.01, "balance_mode": "all", "dataset": "cifar10", "aug_switch": 50, "lr_restart": 1, "batch_size": 128,
         "lr": 1e-3, "wd": 0.01, "warmup": 5, "temperature": 0.1, "n_cand": None, "head": "linear", "n_symbols": 1, "quant": "none", "views": "rgb", "tag_bits": 0, "fast": True}
RULES = ("CUb0", "CUb1", "CUb2", "CUb3", "CUb4", "CUb5")


def name(arm, s):
    return "cub_V128_%s_s%d" % (arm, s)


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def check_args(root, arm, s):
    a = jload(os.path.join(root, "runs", name(arm, s), "args.json"))
    if a is None:
        if probe(root, name(arm, s)) is not None:
            raise SystemExit("run %s has read-outs but no args.json: its arguments cannot be checked" % name(arm, s))
        return
    want = dict(FIXED, aug=ARMS[arm][0], aug_to=ARMS[arm][1], seed=s)
    bad = {k: (a.get(k), x) for k, x in want.items() if a.get(k) != x}
    if bad:
        raise SystemExit("run %s does not have the registered arguments: %s" % (name(arm, s), bad))


def probe(root, run):
    r = jload(os.path.join(root, "runs", run, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def cells(root):
    c = {}
    for arm in ARMS:
        for s in SEEDS:
            check_args(root, arm, s)
        c[arm] = [probe(root, name(arm, s)) for s in SEEDS]
    for k, pat in REFS.items():
        c[k] = [probe(root, pat % s) for s in SEEDS]
    return c


def missing(*cs):
    return any(x is None for c in cs for x in c)


def interval(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    h = T975[n - 1] * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def rule(d, thr):
    m, lo, hi = interval(d)
    return {"status": "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": thr, "per_seed": [float(x) for x in d]}


def diff(a, b):
    return [x - y for x, y in zip(a, b)]


def metrics_at(root, run, key, epoch):
    p = os.path.join(root, "runs", run, "metrics.csv")
    try:
        for r in csv.DictReader(open(p)):
            if int(r["epoch"]) == epoch and r.get(key) not in (None, ""):
                return float(r[key])
    except OSError:
        return None
    return None


def decide(root):
    c = cells(root)
    v = {}

    def need(keys, fn):
        if missing(*[c[k] for k in keys]):
            return {"status": "INCOMPLETE", "why": "runs of %s missing" % ", ".join(keys)}
        return fn()

    v["CUb0"] = need(("FFr", "CCr"), lambda: rule(diff(c["FFr"], c["CCr"]), 10.0))
    gate_ok = v["CUb0"]["status"] == "SUPPORTED"

    def gated(keys, fn):
        r = need(keys, fn)
        if v["CUb0"]["status"] == "REFUTED" and r["status"] != "INCOMPLETE":
            return {"status": "VOID", "why": "prerequisite CUb0 refuted", "would_be": r}
        return r

    v["CUb1"] = gated(("FCr", "CCr"), lambda: rule(diff(c["FCr"], c["CCr"]), 3.0))
    v["CUb2"] = gated(("FFr", "CFr"), lambda: rule(diff(c["FFr"], c["CFr"]), 3.0))
    v["CUb3"] = gated(("FF", "CF", "FFr", "CFr"), lambda: rule(diff(diff(c["FF"], c["CF"]), diff(c["FFr"], c["CFr"])), 5.0))
    v["CUb4"] = gated(("FC", "CC", "FCr", "CCr"), lambda: rule(diff(diff(c["FC"], c["CC"]), diff(c["FCr"], c["CCr"])), 5.0))
    v["CUb5"] = need(("FCr", "CFr"), lambda: rule(diff(c["FCr"], c["CFr"]), 3.0))
    desc = {"status": "DESCRIPTIVE"}
    if not missing(*[c[k] for k in c]):
        desc["cells"] = {k: {"seeds": [float(x) for x in val], "mean": float(np.mean(val))} for k, val in c.items()}
        desc["share_kept_FC"] = {"restart": [float((c["FCr"][i] - c["CCr"][i]) / (c["FFr"][i] - c["CCr"][i])) for i in range(5)],
                                 "single": [float((c["FC"][i] - c["CC"][i]) / (c["FF"][i] - c["CC"][i])) for i in range(5)]}
        desc["share_lost_CF"] = {"restart": [float((c["FFr"][i] - c["CFr"][i]) / (c["FFr"][i] - c["CCr"][i])) for i in range(5)],
                                 "single": [float((c["FF"][i] - c["CF"][i]) / (c["FF"][i] - c["CC"][i])) for i in range(5)]}
        m, lo, hi = interval(diff(c["FCr"], c["CFr"]))
        desc["order_restart_FC_minus_CF"] = {"mean": m, "ci95": [lo, hi]}
        m, lo, hi = interval(diff(c["FC"], c["CF"]))
        desc["order_single_FC_minus_CF"] = {"mean": m, "ci95": [lo, hi]}
        for key, ep in (("test_acc", 99), ("used", 4), ("used", 99), ("exp_H", 99)):
            out = {}
            for arm in ARMS:
                vals = [metrics_at(root, name(arm, s), key, ep) for s in SEEDS]
                if not missing(vals):
                    out[arm] = [float(x) for x in vals]
            desc["%s_epoch%d" % (key, ep)] = out
        fl = [probe(root, "floor_s%d" % s) for s in SEEDS]
        if not missing(fl):
            desc["floor"] = {"seeds": fl, "mean": float(np.mean(fl))}
            desc["floor_limited_cells"] = [k for k, val in desc["cells"].items() if val["mean"] - desc["floor"]["mean"] < 3.0]
    v["CUb6"] = desc
    v["may_claim"], v["never_claim"] = [], ["that the mechanism is that of the synthetic world", "anything about other switch epochs, data sets, backbones, training lengths or the continuous message", "a law",
                                           "that a warm restart is a neutral change of the training"]
    st = {k: v[k]["status"] for k in RULES}
    if gate_ok:
        if st["CUb1"] == "SUPPORTED":
            v["may_claim"].append("with the learning rate restarted at the switch, a jittered first half still leaves the one-word channel above crop-only training throughout"
                                  + (", by less than with the single schedule (part of the trace was the small step size of the second half)" if st["CUb4"] == "SUPPORTED" else ", and the trace is not shown to depend on the decayed learning rate"))
        else:
            v["may_claim"].append("with the learning rate restarted at the switch, the trace of a jittered first half does not reach 3 points: the trace found with the single schedule depended on its decayed learning rate")
        if st["CUb2"] == "SUPPORTED":
            v["may_claim"].append("with the restart, a jitter-free first half still leaves a deficit against full augmentation throughout (history and dose together)"
                                  + (", smaller than with the single schedule" if st["CUb3"] == "SUPPORTED" else ""))
        else:
            v["may_claim"].append("with the restart, a jitter-free first half leaves no deficit of 3 points against full augmentation throughout: the unrepaired deficit of the single schedule depended on its decayed learning rate")
    if st["CUb5"] == "SUPPORTED":
        v["may_claim"].append("at a fixed dose of 50 epochs each and the same learning-rate profile, full augmentation first ends higher than full augmentation last")
    return v


def report(v):
    L = ["BLOCK CUb OF THE PRE-REGISTRATION (do the history effects of block CU survive a restart of the learning rate at the switch?), applied mechanically", ""]
    for k in RULES + ("CUb6",):
        d = v[k]
        L.append("%s: %s  %s" % (k, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:2000]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "cub_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in RULES) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
