"""POST HOC, EXPLORATORY (2026-11-27, written after block E10 and while E10b and CUb ran; no rule depends on it):  python posthoc_cifar_usage.py > runs_core/posthoc_cifar_usage.txt

How many symbols does the CIFAR-10 word use, does removing the colour jitter change that, and does the probe follow the number of symbols used?  Reads metrics.csv (column used: distinct symbols on the test set,
at the evaluation epochs) and readouts.json of the named runs; nothing else is changed.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HEADLINE = (("V = 4", "V4", "crop_V4"), ("V = 128", "V128", "crop_V128"), ("V = 2048", "V2048", "crop_V2048"))
BALANCE = (("V = 128, full policy", ("V128_bal0.003", "V128", "V128_bal0.03"), (0.003, 0.01, 0.03)),
           ("V = 2048, full policy", ("V2048", "V2048_bal0.03", "V2048_bal0.1", "V2048_bal0.3"), (0.01, 0.03, 0.1, 0.3)))


def run(name):
    d = os.path.join(HERE, "runs", name)
    try:
        m = [x for x in csv.DictReader(open(os.path.join(d, "metrics.csv"))) if x.get("used")]
        r = json.load(open(os.path.join(d, "readouts.json")))
    except OSError:
        return None
    if not m:
        return None
    return {"used_first": float(m[0]["used"]), "epoch_first": int(m[0]["epoch"]), "used": float(m[-1]["used"]), "epoch": int(m[-1]["epoch"]), "probe": 100.0 * r["sender"]["linear"]["acc"]}


def cell(prefix, seeds=range(10)):
    return [x for x in (run("%s_s%d" % (prefix, s)) for s in seeds) if x is not None]


def fmt(c, key):
    return "%.1f [%s]" % (np.mean([x[key] for x in c]), " ".join("%g" % round(x[key], 1) for x in c))


def main():
    print("POST HOC, EXPLORATORY: the number of symbols that the CIFAR-10 word uses, and the Sender's linear probe\n")
    print("A. The headline cells (full policy against crop and flip only); used = distinct symbols on the test set")
    for lab, f, c in HEADLINE:
        F, C = cell(f), cell(c)
        print("  %-9s full: used %s (first evaluation, epoch %d: %s)\n            crop: used %s (first evaluation: %s)" % (lab, fmt(F, "used"), F[0]["epoch_first"], fmt(F, "used_first"), fmt(C, "used"),
                                                                                                                  fmt(C, "used_first")))
        print("            probe full %s, crop %s" % (fmt(F, "probe"), fmt(C, "probe")))
    print("\nB. The same policy (full), the number of symbols used moved by the usage-balance weight (the balance loss is part of the recipe, so this changes the loss as well as the usage)")
    for lab, prefixes, weights in BALANCE:
        print("  " + lab)
        for p, w in zip(prefixes, weights):
            c = cell(p)
            print("    balance %-5s n=%d  used %-28s probe %s" % (w, len(c), fmt(c, "used"), fmt(c, "probe")))
    print("\nC. Within-cell relation (headline cells, seeds): correlation of the probe with the symbols used")
    for lab, f, c in HEADLINE:
        for pol, p in (("full", f), ("crop", c)):
            v = cell(p)
            u, a = np.array([x["used"] for x in v]), np.array([x["probe"] for x in v])
            print("  %-9s %-4s n=%d  r = %s" % (lab, pol, len(v), "%.2f" % np.corrcoef(u, a)[0, 1] if np.std(u) > 0 else "undefined (all seeds use the same number)"))


if __name__ == "__main__":
    main()
