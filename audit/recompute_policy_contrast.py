"""THIRD, INDEPENDENT RECOMPUTATION of Table 1 of the paper (the full augmentation against crop-and-flip at the same usage-balance weight, paired by seed).

    python audit/recompute_policy_contrast.py        (from the repository root; Python standard library only: no numpy, no scipy, no code of the experiments, no code of audit_dissociation.py)

It reads the raw per-run files (game/runs/<run>/readouts.json and metrics.csv), forms the within-seed difference full - crop-and-flip for the five seeds, and computes the mean and the 95% t interval (df = 4) by hand; it then
compares every number with audit/dissociation_audit.json (written by audit/audit_dissociation.py) and prints OK or MISMATCH.  The InfoNCE bound is not recomputed here (it needs a forward pass of the stored
models); every other row of Table 1 is: symbols used, effective vocabulary e^H, the entropy H = log2 e^H, the word's class information, the clean-image game accuracy and the Sender's and Receiver's probes.
"""
import csv
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "game", "runs")
T975_DF4 = 2.7764451051977987          # the 97.5% quantile of Student's t with 4 degrees of freedom
SEEDS = range(5)


def last_metric(run, key):
    rows = [r for r in csv.DictReader(open(os.path.join(RUNS, run, "metrics.csv"))) if r.get(key) not in ("", None)]
    assert int(rows[-1]["epoch"]) == 99, run
    return float(rows[-1][key])


def per_run(run):
    r = json.load(open(os.path.join(RUNS, run, "readouts.json")))
    s = r["symbol"]
    return {"used": float(s["used"]), "exp_H": float(s["exp_H"]), "H_bits": math.log2(s["exp_H"]), "class_bits": s["nats"] / math.log(2), "acc": last_metric(run, "test_acc"),
            "s_lin": 100 * r["sender"]["linear"]["acc"], "s_knn": 100 * r["sender"]["knn"], "r_lin": 100 * r["receiver"]["linear"]["acc"]}


def t_interval(d):
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = T975_DF4 * sd / math.sqrt(n)
    return m, m - h, m + h


def main():
    stored = json.load(open(os.path.join(ROOT, "audit", "dissociation_audit.json")))["policy_contrast"]
    pairs = {"CB 0.3": ("cb_V128_full_b0.3_s%d", "cb_V128_crop_b0.3_s%d"), "recipe": ("V128_s%d", "crop_V128_s%d")}
    keys = ["used", "exp_H", "H_bits", "class_bits", "acc", "s_lin", "s_knn", "r_lin"]
    bad = 0
    for lab, (ff, cf) in pairs.items():
        full = [per_run(ff % s) for s in SEEDS]
        crop = [per_run(cf % s) for s in SEEDS]
        print("%s: full - crop-and-flip, five matched seeds" % lab)
        for k in keys:
            m, lo, hi = t_interval([a[k] - b[k] for a, b in zip(full, crop)])
            sm, slo, shi = stored[lab]["d"][k]
            ok = max(abs(m - sm), abs(lo - slo), abs(hi - shi)) < 1e-6
            bad += 0 if ok else 1
            print("  %-10s %9.4f [%9.4f, %9.4f]   audit_dissociation.json %9.4f [%9.4f, %9.4f]   %s" % (k, m, lo, hi, sm, slo, shi, "OK" if ok else "MISMATCH"))
        ahead = sum(1 for a, b in zip(full, crop) if b["acc"] > a["acc"])
        ok = ahead == stored[lab]["sign"]["acc_crop_higher"]
        bad += 0 if ok else 1
        print("  seeds in which the crop-only word has the higher game accuracy: %d of 5 (stored %d)   %s" % (ahead, stored[lab]["sign"]["acc_crop_higher"], "OK" if ok else "MISMATCH"))
    print("")
    print("all numbers of Table 1 that do not need a forward pass agree with audit_dissociation.json" if bad == 0 else "%d MISMATCH(ES)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
