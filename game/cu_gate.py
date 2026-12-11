"""Block CU of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block CU"): does the ORDER of the augmentation policies matter for what a narrow channel keeps on CIFAR-10?  Applied mechanically to runs/*/readouts.json.

    python cu_gate.py [--root DIR] > runs_core/cu_report.txt          # also writes runs_core/cu_verdict.json

Curricula of two halves of 50 epochs inside the 100-epoch recipe of the main sweep (train_game_curr.py: one warm-up + cosine schedule over the 100 epochs, so every curriculum has the same learning rate at every epoch):
FC = full augmentation (crop, flip, colour jitter, grayscale) for epochs 0-49 and crop-and-flip only for epochs 50-99; CF = the reverse.  The two constant policies are the existing runs of the main sweep with the same recipe:
FF = full augmentation throughout (runs V128_s<k>, cont_s<k>) and CC = crop-and-flip only throughout (crop_V128_s<k>, crop_cont_s<k>).  FC and CC end under the same policy and FF and CF end under the same policy, so a difference
within such a pair is the trace of the first half (the CIFAR counterpart of the pairs US/SS and SU/UU of block E9 of the synthetic world).  The measure is the Sender's linear probe on CIFAR-10 (percent, readouts.json).
New runs: cu_V128_FC_s<k> and cu_V128_CF_s<k> (one word of V = 128, the hard recipe of the main sweep; seeds 0-4) and cu_cont_FC_s<k> (the continuous message; seeds 0-2).  Differences are taken seed by seed (the same seed is the
same initialisation and the same data order at the start) with a 95% t interval.
  CU1  the trace of a jittered first half (V = 128): mean over seeds 0-4 of probe(FC) - probe(CC) >= +3.0 points and the lower end of the interval above 0.
  CU2  the trace of a first half without the jitter (V = 128): mean of probe(FF) - probe(CF) >= +3.0 points and the lower end above 0.
  CU3  the narrow channel keeps a larger share of the history than the continuous one: with S = (probe(FC) - probe(CC)) / (probe(FF) - probe(CC)) (the share of the gap between the constant policies that a jittered first half
       keeps), mean over seeds 0-2 of S(V = 128) - S(continuous) >= +0.15 and the lower end above 0.
  CU4  descriptive: the cell means with their seeds, the shares S for both channels, the floor-limited flag (a cell within 3 points of the untrained probe of the same seeds, runs floor_s<k>).
A rule with a missing run is INCOMPLETE.
"""
import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
SEEDS_H, SEEDS_C = (0, 1, 2, 3, 4), (0, 1, 2)


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def probe(root, name):
    r = jload(os.path.join(root, "runs", name, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def interval(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n == 1:
        return m, float("nan"), float("nan"), 1
    h = T975.get(n - 1, 1.96) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h, n


def cells(root):
    out = {"V128 FF": [probe(root, "V128_s%d" % s) for s in SEEDS_H], "V128 CC": [probe(root, "crop_V128_s%d" % s) for s in SEEDS_H],
           "V128 FC": [probe(root, "cu_V128_FC_s%d" % s) for s in SEEDS_H], "V128 CF": [probe(root, "cu_V128_CF_s%d" % s) for s in SEEDS_H],
           "cont FF": [probe(root, "cont_s%d" % s) for s in SEEDS_C], "cont CC": [probe(root, "crop_cont_s%d" % s) for s in SEEDS_C],
           "cont FC": [probe(root, "cu_cont_FC_s%d" % s) for s in SEEDS_C]}
    return out


def missing(*cs):
    return any(x is None for c in cs for x in c)


def rule(d, thr, label):
    m, lo, hi, n = interval(d)
    return {"status": "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": thr, "per_seed": [float(x) for x in d]}


def decide(root):
    c = cells(root)
    v = {}
    if missing(c["V128 FC"], c["V128 CC"]):
        v["CU1"] = {"status": "INCOMPLETE", "why": "runs of V = 128 FC or CC missing"}
    else:
        v["CU1"] = rule([a - b for a, b in zip(c["V128 FC"], c["V128 CC"])], 3.0, "V128 FC - CC")
    if missing(c["V128 CF"], c["V128 FF"]):
        v["CU2"] = {"status": "INCOMPLETE", "why": "runs of V = 128 CF or FF missing"}
    else:
        v["CU2"] = rule([a - b for a, b in zip(c["V128 FF"], c["V128 CF"])], 3.0, "V128 FF - CF")
    if missing(c["V128 FC"][:3], c["V128 CC"][:3], c["V128 FF"][:3], c["cont FC"], c["cont CC"], c["cont FF"]):
        v["CU3"] = {"status": "INCOMPLETE", "why": "runs of the continuous channel or of V = 128 (seeds 0-2) missing"}
    else:
        sh = [(c["V128 FC"][i] - c["V128 CC"][i]) / (c["V128 FF"][i] - c["V128 CC"][i]) for i in range(3)]
        sc = [(c["cont FC"][i] - c["cont CC"][i]) / (c["cont FF"][i] - c["cont CC"][i]) for i in range(3)]
        d = [a - b for a, b in zip(sh, sc)]
        r = rule(d, 0.15, "S(V128) - S(cont)")
        r["share_V128"], r["share_cont"] = [float(x) for x in sh], [float(x) for x in sc]
        v["CU3"] = r
    desc = {"status": "DESCRIPTIVE"}
    if not missing(*[c[k] for k in c]):
        desc["cells"] = {k: {"seeds": [float(x) for x in val], "mean": float(np.mean(val))} for k, val in c.items()}
        fl = [probe(root, "floor_s%d" % s) for s in SEEDS_H]
        if not missing(fl):
            desc["floor"] = {"seeds": fl, "mean": float(np.mean(fl))}
            desc["floor_limited_cells"] = [k for k, val in desc["cells"].items() if not k.startswith("cont") and val["mean"] - desc["floor"]["mean"] < 3.0]
        desc["share_V128_all_seeds"] = [float((c["V128 FC"][i] - c["V128 CC"][i]) / (c["V128 FF"][i] - c["V128 CC"][i])) for i in range(5)]
        desc["share_lost_V128_CF"] = [float((c["V128 FF"][i] - c["V128 CF"][i]) / (c["V128 FF"][i] - c["V128 CC"][i])) for i in range(5)]
    v["CU4"] = desc
    v["may_claim"], v["never_claim"] = [], ["that the early commitment of block E9 is the same mechanism as the one measured here", "anything about other data sets, backbones, training lengths or switch epochs", "a law"]
    if v["CU1"]["status"] == "SUPPORTED":
        v["may_claim"].append("on CIFAR-10 a one-word channel trained with the colour jitter during the first half of training keeps part of that advantage after the jitter is removed: the order of the augmentation policies matters, not only the final policy")
    if v["CU2"]["status"] == "SUPPORTED":
        v["may_claim"].append("on CIFAR-10 a one-word channel trained without the colour jitter during the first half does not reach the probe of a channel trained with it throughout, even after the jitter is restored")
    if v["CU3"]["status"] == "SUPPORTED":
        v["may_claim"].append("the one-word channel keeps a larger share of the full-augmentation advantage after the jitter is removed than the continuous message does")
    return v


def report(v):
    L = ["BLOCK CU OF THE PRE-REGISTRATION (does the order of the augmentation policies matter for a narrow channel on CIFAR-10?), applied mechanically", ""]
    for k in ("CU1", "CU2", "CU3", "CU4"):
        d = v[k]
        L.append("%s: %s  %s" % (k, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:1400]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "cu_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("CU1", "CU2", "CU3")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
