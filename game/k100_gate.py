"""Block K100 of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block K100"): the first gate's channel-by-augmentation interaction on CIFAR-100, applied mechanically to runs/*/readouts.json.

    python k100_gate.py [--root DIR] > runs_core/k100_report.txt          # also writes runs_core/k100_verdict.json

For a target channel T (the one-word channels V = 2048 and V = 128) and seeds 0, 1, 2 the paired interaction is I_s = drop_s(T) - drop_s(continuous), drop = (full-augmentation probe) - (crop-only probe) of the
Sender's linear probe (percent), the same rule as the first gate's HA (gate.py, interaction_analysis.py): on the raw scale, on the floor-normalised scale (I_s divided by the continuous full-augmentation probe minus
the untrained backbone's probe of the same seed) and on the logit scale.
  K1 (target V = 2048) and K2 (target V = 128): SUPPORTED when I_s is positive in every seed and the 95% t interval (n = 3) lies above 0 on the raw AND the floor-normalised scale and the logit scale is positive in
       every seed; NOT CLAIMED when the sign of the mean differs between scales; REFUTED when the raw mean is not positive; UNRESOLVED otherwise.   (CIFAR-10, V = 128, seeds 2-4: +12.8 points, [+10.4, +15.2])
  K3 (descriptive) the cell means with their seeds, the floors, the drops, and a flag 'floor-limited' for every hard cell whose probe is within 3 points of the untrained floor.
A rule with a missing run is INCOMPLETE.
"""
import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (0, 1, 2)
CHANNELS = (("cont", "continuous"), ("V2048", "one word V = 2048"), ("V128", "one word V = 128"))


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def probe(root, name):
    r = jload(os.path.join(root, "runs", name, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def interval(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n == 1:
        return m, float("nan"), float("nan"), 1
    h = T975.get(n - 1, 1.96) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h, n


def decide(root):
    full = {c: [probe(root, "c100_%s_s%d" % (c, s)) for s in SEEDS] for c, _ in CHANNELS}
    crop = {c: [probe(root, "c100_crop_%s_s%d" % (c, s)) for s in SEEDS] for c, _ in CHANNELS}
    floor = [probe(root, "c100_floor_s%d" % s) for s in SEEDS]
    v = {}
    for rule, target in (("K1", "V2048"), ("K2", "V128")):
        needed = full[target] + crop[target] + full["cont"] + crop["cont"] + floor
        if any(x is None for x in needed):
            v[rule] = {"status": "INCOMPLETE", "why": "runs or floors missing for target %s" % target}
            continue
        per = {"raw": [], "norm": [], "logit": []}
        for i in range(len(SEEDS)):
            drop, drop_c = full[target][i] - crop[target][i], full["cont"][i] - crop["cont"][i]
            per["raw"].append(drop - drop_c)
            per["norm"].append((drop - drop_c) / (full["cont"][i] - floor[i]))
            per["logit"].append((logit(full[target][i] / 100) - logit(crop[target][i] / 100)) - (logit(full["cont"][i] / 100) - logit(crop["cont"][i] / 100)))
        iv = {k: interval(x) for k, x in per.items()}
        if len({iv[k][0] > 0 for k in iv}) > 1:
            status, why = "NOT CLAIMED", "the sign of the mean interaction differs between scales"
        elif iv["raw"][0] <= 0:
            status, why = "REFUTED", "the raw interaction is not positive"
        elif all(x > 0 for x in per["raw"] + per["norm"] + per["logit"]) and iv["raw"][1] > 0 and iv["norm"][1] > 0:
            status, why = "SUPPORTED", "positive in every seed on every scale, intervals above 0 on the raw and normalised scales"
        else:
            status, why = "UNRESOLVED", "positive on average on every scale but not in every seed or an interval reaches 0"
        v[rule] = {"status": status, "why": why, "per_seed": per, "raw": iv["raw"], "norm": iv["norm"], "logit": iv["logit"]}
    d = {"status": "DESCRIPTIVE"}
    if all(x is not None for c, _ in CHANNELS for x in full[c] + crop[c]):
        d["cells"] = {"%s %s" % (c, aug): {"seeds": cell, "mean": float(np.mean(cell))} for c, _ in CHANNELS for aug, cell in (("full", full[c]), ("crop", crop[c]))}
        if all(x is not None for x in floor):
            d["floor"] = {"seeds": floor, "mean": float(np.mean(floor))}
            d["floor_limited_cells"] = [k for k, c in d["cells"].items() if not k.startswith("cont") and c["mean"] - d["floor"]["mean"] < 3.0]
    v["K3"] = d
    v["may_claim"], v["never_claim"] = [], ["that the interaction is a law", "anything about other data sets or backbones", "a new principle"]
    for rule, tgt in (("K1", "V = 2048"), ("K2", "V = 128")):
        if v[rule]["status"] == "SUPPORTED":
            v["may_claim"].append("on CIFAR-100 too, removing the colour augmentation hurts the one-word channel (%s) more than the continuous channel (positive in every seed on every scale)" % tgt)
    return v


def report(v):
    L = ["BLOCK K100 OF THE PRE-REGISTRATION (the channel-by-augmentation interaction on CIFAR-100), applied mechanically", ""]
    for k in ("K1", "K2", "K3"):
        d = v[k]
        L.append("%s: %s  %s" % (k, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:900]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "k100_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("K1", "K2")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
