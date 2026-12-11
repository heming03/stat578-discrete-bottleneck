"""Block MQ of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block MQ"), applied mechanically.

    python mq_gate.py [--root DIR] > runs_core/mq_report.txt          # also writes runs_core/mq_verdict.json

Matched quality (extended protocol, Part B4): does nuisance suppression occur without an equivalent loss of class information?  The pair registered in block R of 2026-11-18 (R1): one hard word V = 2048
(Sender class probe 70.2%, seeds 0-4) against the relaxed V = 4 channel (69.8%, seeds 0-1): the same class accuracy through channels whose nominal capacities differ by 9 bits.  Frozen-backbone linear-probe bits
(backbone_probes.py) about six colour attributes (mean_r, mean_g, mean_b, brightness, contrast, saturation) and three layout attributes (edges, top_minus_bottom, left_minus_right); group means.
  MQ0  the pair is matched: the two class probes (seed means) differ by at most 1.0 point (otherwise the comparison is INVALID and no claim is made).
  MQ1  the hard backbone keeps less colour information: colour-group mean bits (hard V = 2048) <= (relaxed V = 4) - 0.15 bit.
  MQ2  the hard backbone keeps less layout information: layout-group mean bits (hard V = 2048) <= (relaxed V = 4) - 0.15 bit.
  MQ3  (descriptive) the same two group means for every hard cell (V = 128, 2048) and relaxed cell (V = 4 ... 2048) with their class probes.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
COLOUR = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
LAYOUT = ["edges", "top_minus_bottom", "left_minus_right"]
CELLS = {"hard V=2048": ("V2048", 5), "hard V=128": ("V128", 5), "relaxed V=4": ("V4_relaxed", 2), "relaxed V=32": ("V32_relaxed", 2), "relaxed V=128": ("V128_relaxed", 2),
         "relaxed V=512": ("V512_relaxed", 2), "relaxed V=2048": ("V2048_relaxed", 2)}


def cell(root, prefix, n):
    out = []
    for s in range(n):
        b = jload(os.path.join(root, "runs_core", "%s_s%d" % (prefix, s), "backbone_probes.json"))
        if b is None:
            return None
        out.append({"colour": float(np.mean([b["attr"][a]["bits"] for a in COLOUR])), "layout": float(np.mean([b["attr"][a]["bits"] for a in LAYOUT])), "class": 100.0 * b["class"]["acc"]})
    return {k: float(np.mean([x[k] for x in out])) for k in ("colour", "layout", "class")} | {"n": n}


def decide(root):
    v = {"cells": {lab: cell(root, pre, n) for lab, (pre, n) in CELLS.items()}}
    h, r = v["cells"]["hard V=2048"], v["cells"]["relaxed V=4"]
    if h is None or r is None:
        v.update({k: {"status": "INCOMPLETE", "why": "probe files of the matched pair missing"} for k in ("MQ0", "MQ1", "MQ2")})
        v["may_claim"], v["never_claim"] = [], []
        return v
    gap = abs(h["class"] - r["class"])
    v["MQ0"] = {"status": "MATCHED" if gap <= 1.0 else "INVALID", "class_probe_hard": h["class"], "class_probe_relaxed": r["class"], "difference": gap}
    for k, key in (("MQ1", "colour"), ("MQ2", "layout")):
        d = h[key] - r[key]
        v[k] = {"status": ("INVALID" if gap > 1.0 else ("SUPPORTED" if d <= -0.15 else "REFUTED")), "hard": h[key], "relaxed": r[key], "difference": d}
    v["may_claim"], v["never_claim"] = [], ["that matched class accuracy means matched information (it does not)", "that fewer retained attributes is better or worse (retention and invariance are both reported)", "one matched pair is a law"]
    if v["MQ1"]["status"] == "SUPPORTED" and v["MQ2"]["status"] == "SUPPORTED":
        v["may_claim"].append("at the same class accuracy the hard-word backbone keeps less colour and layout information than the relaxed small-vocabulary backbone: suppression of attributes without a loss of class accuracy")
    return v


def report(v):
    L = ["BLOCK MQ OF THE PRE-REGISTRATION (matched quality), applied mechanically", ""]
    for lab, c in v["cells"].items():
        L.append("  %-16s %s" % (lab, "missing" if c is None else "class %.1f%%  colour group %.2f bits  layout group %.2f bits  (n=%d)" % (c["class"], c["colour"], c["layout"], c["n"])))
    for k in ("MQ0", "MQ1", "MQ2"):
        d = v[k]
        L.append("%s: %s  %s" % (k, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"})))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block MQ beyond the table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "mq_verdict.json")
    if os.path.isdir(core) and v["MQ0"]["status"] == "INCOMPLETE" and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
