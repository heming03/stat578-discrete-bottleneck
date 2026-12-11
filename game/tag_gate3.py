"""Block T9 of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block T9"), applied mechanically.

    python tag_gate3.py [--root DIR] > runs_core/tag3_report.txt          # also writes runs_core/tag3_verdict.json

Under crop-only augmentation a clean 2-bit shared tag was not taken by the word at all (block T, T8: I_tag 0.00, tag probe 26.3%): the shared colour fills the word.  Does a larger clean tag win?  Crop-only V = 128,
b = 4 and 6, seeds 0 and 1 (runs tagc<b>_V128_s<seed>); quantities as in tag_gate.py (cell means, bits); eta0_crop and the no-tag values from crop_V128 seeds 0-4 (eta0 0.058, I_class 0.26, H 4.47).
  T9a  the word takes the tag at b = 6: I_tag >= 2.0 bit.
  T9b  the class information falls with it: at b = 6, I_class <= 0.67 of its no-tag value.
  T9c  (void unless T9a) the budget model with the augmentation's own eta0: I_class = eta0_crop x (H - I_tag) within max(0.05, 0.30 x predicted) at b = 4 and b = 6; reported at b = 4 whatever T9a says.
  T9d  (descriptive) I_tag, the tag probe and I_class at b = 4 and 6, against the b = 2 cell of block T.
A missing run gives INCOMPLETE.
"""
import argparse
import json
import os

import numpy as np

from tag_gate import Data, summ

HERE = os.path.dirname(os.path.abspath(__file__))
T9A_BITS, T9B_FRAC, T9C_ABS, T9C_REL = 2.0, 0.67, 0.05, 0.30
SEEDS = (0, 1)


def names(b):
    return ["tagc%d_V128_s%d" % (b, s) for s in SEEDS]


def decide(root):
    d = Data(root)
    base = summ(d.base_cell("crop_V128", range(5)))
    c = {"crop V128 b=0": base, "crop V128 b=2 (block T)": summ(d.tagged_cell(["tagc2_V128_s%d" % s for s in SEEDS])), "crop V128 b=4": summ(d.tagged_cell(names(4))), "crop V128 b=6": summ(d.tagged_cell(names(6)))}
    v = {"cells": c}
    if base is None or any(c[k] is None or c[k]["n"] < len(SEEDS) for k in ("crop V128 b=4", "crop V128 b=6")):
        v.update({k: {"status": "INCOMPLETE", "why": "tagged crop-only cells or the no-tag partners missing"} for k in ("T9a", "T9b", "T9c")})
        v["may_claim"], v["never_claim"] = [], []
        return v
    eta0 = base["I_class"] / base["H"]
    b4, b6 = c["crop V128 b=4"], c["crop V128 b=6"]
    v["T9a"] = {"status": "SUPPORTED" if b6["I_tag"] >= T9A_BITS else "REFUTED", "I_tag_b6": b6["I_tag"], "needed": T9A_BITS}
    v["T9b"] = {"status": "SUPPORTED" if b6["I_class"] <= T9B_FRAC * base["I_class"] else "REFUTED", "I_class_b6": b6["I_class"], "no_tag": base["I_class"], "ratio": b6["I_class"] / base["I_class"]}
    rows = {}
    for lab, cell in (("b=4", b4), ("b=6", b6)):
        pred = eta0 * (cell["H"] - cell["I_tag"])
        rows[lab] = {"observed": cell["I_class"], "predicted": pred, "H": cell["H"], "I_tag": cell["I_tag"], "pass": abs(cell["I_class"] - pred) <= max(T9C_ABS, T9C_REL * pred)}
    if v["T9a"]["status"] != "SUPPORTED":
        v["T9c"] = {"status": "VOID", "why": "the word did not take the tag at b = 6 (T9a), so the budget model is not tested", "cells": rows}
    else:
        v["T9c"] = {"status": "SUPPORTED" if all(r["pass"] for r in rows.values()) else "REFUTED", "cells": rows, "eta0_crop": eta0}
    v["T9d"] = {"status": "DESCRIPTIVE", "tag_probe": {k: cell["tag_probe"] for k, cell in c.items() if cell and cell.get("tag_probe") is not None}, "I_tag": {k: cell["I_tag"] for k, cell in c.items() if cell}}
    v["may_claim"], v["never_claim"] = [], ["a new principle", "that an easier game is excluded as the cause", "anything beyond CIFAR-10, V = 128, crop-only, two seeds"]
    if v["T9a"]["status"] == "SUPPORTED":
        v["may_claim"].append("a clean shared tag of enough bits wins against the shared colour under crop-only augmentation and takes bits from the word")
    else:
        v["may_claim"].append("even 6 bits of a clean shared tag are not taken by the word under crop-only augmentation: the shared colour holds the capacity (what is shared decides, not how clean it is)")
    return v


def report(v):
    L = ["BLOCK T9 OF THE PRE-REGISTRATION (does a clean shared tag win against the shared colour under crop-only augmentation?), applied mechanically", ""]
    for lab, c in v["cells"].items():
        L.append("  %-26s %s" % (lab, "missing" if c is None else "n=%d probe %.1f%% tag probe %s H %.2f I_tag %.2f I_class %.3f" % (c["n"], c["probe"], "-" if c.get("tag_probe") is None else "%.1f%%" % c["tag_probe"], c["H"], c["I_tag"] or 0.0, c["I_class"])))
    for k, t in (("T9a", "the word takes the tag at b = 6"), ("T9b", "class information falls at b = 6"), ("T9c", "budget model with the augmentation's own eta0"), ("T9d", "descriptive")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:380]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "tag3_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("T9a", "T9b", "T9c")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
