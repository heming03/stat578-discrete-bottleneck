"""Block RS (pilot) of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block RS"), applied mechanically.      python rs_gate.py [--root DIR] > runs_core/rs_report.txt     # also writes runs_core/rs_verdict.json

Does the strong usage-balance weight fail to reach new symbols at epoch 50 because the learning rate has decayed?  Per seed 0 and 1 (full augmentation, V = 128, the recipe): a parent that trained the recipe to epoch 50
and kept its state, and four continuations of 50 epochs from that state (train_game_rs.py): A1 weight 0.01 and the original schedule; A2 weight 0.01 and the schedule restarted at epoch 50 (the peak at once, cosine to
zero); A3 weight 0.3 from epoch 50 and the original schedule; A4 weight 0.3 and the restart.  births(arm) = the symbols in use at the end (codes_e100.npy of the arm) that the parent did not use (codes_e50.npy of the
parent).  Every rule must hold in each of the two seeds (two seeds cannot carry an interval).
  RS0  controls (a failure voids RS1-RS4): births(A1) <= 3 and births(A3) <= 3: without a restart neither the recipe's continuation nor a push to 0.3 at epoch 50 brings symbols into use (block BW: 0 in all five runs).
  RS1  primary: births(A4) - births(A3) >= 10: the restart lets the push reach symbols.
  RS2  the restart alone adds none: births(A2) <= 3.
  RS3  the recovery is large: births(A4) >= 20.
  RS4  the backbone: |Sender linear probe(A4) - probe(A3)| <= 2.0 points.
  RS-D descriptive: per run the symbols in use, births, deaths, the effective vocabulary, the game accuracy, the InfoNCE bound, the probe, and the per-epoch statistics of the Sender head's rows (rslog.csv).
A missing run or file makes the rules that need it INCOMPLETE; the gate stops on a run whose stored arguments are not those of its cell, and refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import csv
import json
import os

import numpy as np

import cb_gate as CB
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1)
ARMS = ("A1", "A2", "A3", "A4")
E = 50
CONTROL_MAX, GAIN_MIN, RECOVERY_MIN, PROBE_MAX = 3, 10, 20, 2.0
RULES = ["RS0", "RS1", "RS2", "RS3", "RS4"]
CELL = {"A1": dict(balance_to=None, balance_switch=0, lr_restart_at=0), "A2": dict(balance_to=None, balance_switch=0, lr_restart_at=E),
        "A3": dict(balance_to=0.3, balance_switch=E, lr_restart_at=0), "A4": dict(balance_to=0.3, balance_switch=E, lr_restart_at=E)}
FIXED = dict(CB.FIXED, balance=0.01, epochs=100, eval_every=5, workers=6, fast=True)


def parent(s):
    return "rs_V128_full_E50_parent_s%d" % s


def arm(a, s):
    return "rs_V128_full_E50_%s_s%d" % (a, s)


def codes(root, run, epoch):
    path = os.path.join(root, "runs", run, "codes_e%d.npy" % epoch)
    return set(np.load(path, allow_pickle=False).astype(int).tolist()) if os.path.exists(path) else None


def rslog(root, run):
    path = os.path.join(root, "runs", run, "rslog.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else None


def check_arguments(root, s):
    CB.check_args(root, parent(s), dict(FIXED, seed=s, parent_epoch=E, stop_after_parent=1, balance_to=None, balance_switch=0, lr_restart_at=0), "full")
    for a in ARMS:
        CB.check_args(root, arm(a, s), dict(FIXED, seed=s, parent_epoch=0, stop_after_parent=0, rs_log=1, **CELL[a]), "full")
        args = CB.jload(os.path.join(root, "runs", arm(a, s), "args.json"))
        if args is not None and not args.get("parent_load"):
            raise SystemExit("run %s does not name its parent" % arm(a, s))


def load(root):
    out = {}
    for s in SEEDS:
        check_arguments(root, s)
        p = codes(root, parent(s), E)
        for a in ARMS:
            run = arm(a, s)
            end = codes(root, run, 100)
            d = {"used": CB.metric_last(root, run, "used"), "exp_H": CB.metric_last(root, run, "exp_H"), "acc": CB.metric_last(root, run, "test_acc"), "probe": CB.probe(root, run), "log": rslog(root, run),
                 "births": None if p is None or end is None else len(end - p), "deaths": None if p is None or end is None else len(p - end)}
            out[(a, s)] = d
        out[("parent", s)] = {"used": None if p is None else len(p)}
    return out


def decide(root):
    D = load(root)
    v = {}
    have = lambda *xs: all(x is not None for x in xs)
    births = {(a, s): D[(a, s)]["births"] for a in ARMS for s in SEEDS}

    def per_seed(fn, need):
        vals = {s: [births[(a, s)] for a in need] for s in SEEDS}
        if any(not have(*x) for x in vals.values()):
            return L.inc("runs or the symbols of the parent are missing")
        return fn(vals)

    v["RS0"] = per_seed(lambda b: {"status": "SUPPORTED" if all(b[s][0] <= CONTROL_MAX and b[s][1] <= CONTROL_MAX for s in SEEDS) else "REFUTED",
                                   "births_A1": [b[s][0] for s in SEEDS], "births_A3": [b[s][1] for s in SEEDS], "threshold": CONTROL_MAX}, ("A1", "A3"))

    def gated(fn, need):
        r = per_seed(fn, need)
        if r["status"] == "INCOMPLETE" or v["RS0"]["status"] == "SUPPORTED":
            return r
        if v["RS0"]["status"] == "INCOMPLETE":
            return L.inc("the control rule RS0 is incomplete")
        return {"status": "VOID", "why": "the control rule RS0 failed", "would_be": r}

    v["RS1"] = gated(lambda b: {"status": "SUPPORTED" if all(b[s][1] - b[s][0] >= GAIN_MIN for s in SEEDS) else "REFUTED", "births_A3": [b[s][0] for s in SEEDS], "births_A4": [b[s][1] for s in SEEDS], "threshold": GAIN_MIN}, ("A3", "A4"))
    v["RS2"] = gated(lambda b: {"status": "SUPPORTED" if all(b[s][0] <= CONTROL_MAX for s in SEEDS) else "REFUTED", "births_A2": [b[s][0] for s in SEEDS], "threshold": CONTROL_MAX}, ("A2",))
    v["RS3"] = gated(lambda b: {"status": "SUPPORTED" if all(b[s][0] >= RECOVERY_MIN for s in SEEDS) else "REFUTED", "births_A4": [b[s][0] for s in SEEDS], "threshold": RECOVERY_MIN}, ("A4",))

    def probe_rule():
        pr = {s: [D[("A3", s)]["probe"], D[("A4", s)]["probe"]] for s in SEEDS}
        if any(not have(*x) for x in pr.values()):
            return L.inc("runs or read-outs are missing")
        gaps = [abs(pr[s][1] - pr[s][0]) for s in SEEDS]
        r = {"status": "SUPPORTED" if all(g <= PROBE_MAX for g in gaps) else "REFUTED", "abs_probe_gap": gaps, "threshold": PROBE_MAX}
        if v["RS0"]["status"] == "SUPPORTED":
            return r
        return L.inc("the control rule RS0 is incomplete") if v["RS0"]["status"] == "INCOMPLETE" else {"status": "VOID", "why": "the control rule RS0 failed", "would_be": r}

    v["RS4"] = probe_rule()
    desc = {"status": "DESCRIPTIVE", "runs": {}}
    for s in SEEDS:
        desc["runs"]["parent_s%d" % s] = {"used": D[("parent", s)]["used"]}
        for a in ARMS:
            d = D[(a, s)]
            row = {k: d[k] for k in ("used", "births", "deaths", "exp_H", "acc", "probe")}
            if d["log"]:
                first = [r for r in d["log"] if int(r["epoch"]) in range(E, E + 10)]
                row["adam_unused_first10"] = float(np.mean([float(r["adam_unused"]) for r in first])) if first else None
                row["adam_used_first10"] = float(np.mean([float(r["adam_used"]) for r in first])) if first else None
                row["grad_unused_first10"] = float(np.mean([float(r["grad_unused"]) for r in first])) if first else None
                row["disp_unused_first10"] = float(np.mean([float(r["disp_unused"]) for r in first])) if first else None
                ev = [r for r in d["log"] if r["nce_bits"] != ""]
                row["nce_bits_end"] = float(ev[-1]["nce_bits"]) if ev else None
                row["logp_unused_median_end"] = float(ev[-1]["logp_unused_median"]) if ev else None
            desc["runs"]["%s_s%d" % (a, s)] = row
    v["RS-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), never()
    return v


def never():
    return ["that two seeds show an effect size or a rate (no interval is claimed)", "that the learning rate is the only difference between the arms: the restart also changes the step size of the whole network for 50 epochs",
            "anything beyond CIFAR-10, V = 128, full augmentation, a push to 0.3 at epoch 50 from a recipe run, and these two parents", "a mechanism"]


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["RS0"] == "REFUTED":
        out.append("the controls did not reproduce block BW (a push at epoch 50 without a restart reached symbols, or the recipe's continuation did): nothing is inferred")
        return out
    if st["RS1"] == "SUPPORTED":
        out.append("in both parents, restarting the learning rate lets the strong weight bring at least 10 more symbols into use at epoch 50 than it does without the restart")
    elif st["RS1"] == "REFUTED":
        out.append("in at least one parent, the restart did not let the strong weight bring 10 more symbols into use at epoch 50")
    if st["RS2"] == "SUPPORTED":
        out.append("the restart alone, at the default weight, brings no symbol into use")
    elif st["RS2"] == "REFUTED":
        out.append("in at least one parent the restart alone brought symbols into use, so RS1 is confounded")
    if st["RS3"] == "SUPPORTED":
        out.append("with the restart the push reaches at least 20 symbols in both parents")
    if st["RS4"] == "SUPPORTED":
        out.append("the Sender's probe differs by at most 2 points between A4 and A3")
    elif st["RS4"] == "REFUTED":
        out.append("the Sender's probe differs by more than 2 points between A4 and A3 in at least one parent")
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK RS (PILOT) OF THE PRE-REGISTRATION (does a restart of the learning rate reopen the window at epoch 50?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    out += ["", "RS-D, per run: symbols in use, births, deaths, effective vocabulary, game accuracy, Sender probe (%), mean normalised Adam step of the unused / used rows and mean gradient norm of the unused rows in epochs 50-59"]
    for key, r in v["RS-D"]["runs"].items():
        if key.startswith("parent"):
            out.append("  %-10s used %s" % (key, r["used"]))
            continue
        f = lambda x, fmt: "-" if x is None else fmt % x
        out.append("  %-10s used %s  births %s  deaths %s  exp_H %s  acc %s  probe %s  adam %s / %s  grad %s" % (key, f(r["used"], "%.0f"), f(r["births"], "%d"), f(r["deaths"], "%d"), f(r["exp_H"], "%.1f"), f(r["acc"], "%.3f"),
                   f(r["probe"], "%.2f"), f(r.get("adam_unused_first10"), "%.3g"), f(r.get("adam_used_first10"), "%.3g"), f(r.get("grad_unused_first10"), "%.3g")))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "rs_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()
