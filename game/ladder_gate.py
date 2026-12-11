"""Block L of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block L"), applied mechanically.

    python ladder_gate.py [--root DIR] > runs_core/ladder_report.txt      # also writes runs_core/ladder_verdict.json

The ladder from SimCLR to the continuous referential game, one factor at a time (Sender linear probe, %, seed means; temperature 0.1 unless noted):
  SimCLR T = 0.5 (exists)  ->  SimCLR T = 0.1 (exists)  ->  L1 separate encoders  ->  L2 + linear heads  ->  L3 + the game's one-sided loss
  (= the continuous game, which is also reported from its own five runs)  ->  the discretisation stage from existing runs (bits, one symbol).
  HL1  |L1 - SimCLR(0.1)| <= 2.0 points and c1 (weight sharing) < max(c2, c3): wiring the coordination into the network is not the main cost.
  HL2  |L3 - continuous game| <= 1.5 points: the ladder reproduces the game (if this fails no rung cost is claimed).
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
RUNG = [("SimCLR T=0.5, shared, MLP head, NT-Xent", "simclr_T0.5", range(3)), ("SimCLR T=0.1, shared, MLP head, NT-Xent", "simclr_T0.1", range(3)),
        ("L1 separate encoders", "simclr_T0.1_sep", range(3)), ("L2 + linear heads", "simclr_T0.1_seplin", range(3)),
        ("L3 + one-sided loss (= game)", "simclr_T0.1_gamelike", range(2)), ("continuous game (5 seeds)", "cont", range(5))]
STAGE = [("128 bits", "sigk128", range(2)), ("32 bits", "sigk32", range(2)), ("16 bits", "sigk16", range(2)), ("11 bits", "sigk11", range(2)),
         ("one word, V = 2048", "V2048", range(5)), ("7 bits", "sigk7", range(2)), ("one word, V = 128", "V128", range(5))]
TOL_SHARE, TOL_GAME = 2.0, 1.5


def probes(root, prefix, seeds):
    out = []
    for s in seeds:
        r = jload(os.path.join(root, "runs", "%s_s%d" % (prefix, s), "readouts.json"))
        if r:
            out.append(100.0 * r["sender"]["linear"]["acc"])
    return out


def decide(root):
    cells = {lab: probes(root, pre, seeds) for lab, pre, seeds in RUNG}
    stage = {lab: probes(root, pre, seeds) for lab, pre, seeds in STAGE}
    v = {"cells": {k: {"n": len(x), "mean": float(np.mean(x)) if x else None, "values": x} for k, x in cells.items()},
         "stage": {k: {"n": len(x), "mean": float(np.mean(x)) if x else None} for k, x in stage.items()}}
    names = [lab for lab, _, _ in RUNG]
    need = {names[1]: 3, names[2]: 3, names[3]: 3, names[4]: 2, names[5]: 5}
    short = [k for k, n in need.items() if len(cells[k]) < n]
    if short:
        v["HL1"] = v["HL2"] = {"status": "INCOMPLETE", "why": "too few runs: %s" % ", ".join("%s (%d of %d)" % (k, len(cells[k]), need[k]) for k in short)}
        v["may_claim"], v["never_claim"] = [], []
        return v
    m = {k: float(np.mean(x)) for k, x in cells.items()}
    t5, t1, l1, l2, l3, game = (m[n] for n in names)
    c = {"c0_temperature": t5 - t1, "c1_weight_sharing": t1 - l1, "c2_heads": l1 - l2, "c3_loss": l2 - l3}
    v["costs"] = c
    v["total_gap"] = t5 - l3
    v["HL2"] = {"status": "SUPPORTED" if abs(l3 - game) <= TOL_GAME else "REFUTED", "L3": l3, "game": game, "difference": l3 - game}
    ok = abs(l1 - t1) <= TOL_SHARE and c["c1_weight_sharing"] < max(c["c2_heads"], c["c3_loss"])
    v["HL1"] = {"status": "SUPPORTED" if ok else "REFUTED", "within_2_points": bool(abs(l1 - t1) <= TOL_SHARE), "c1_smaller_than_max_c2_c3": bool(c["c1_weight_sharing"] < max(c["c2_heads"], c["c3_loss"]))}
    claims = []
    if v["HL2"]["status"] == "SUPPORTED":
        claims.append("the ladder reproduces the continuous game, so its rung costs are those of the differences between SimCLR and the game (one path, one order)")
        if v["HL1"]["status"] == "SUPPORTED":
            claims.append("hard-wiring the coordination (weight sharing) is not the main cost of the game relative to SimCLR")
    v["may_claim"] = claims
    v["never_claim"] = ["which single factor 'causes' the gap when the factors interact (one path, one order)", "anything beyond CIFAR-10, one backbone, 100 epochs"]
    return v


def report(v):
    L = ["BLOCK L OF THE PRE-REGISTRATION (the ladder from SimCLR to the game), applied mechanically", "", "Sender linear probe (%), seed means (values):"]
    for k, c in v["cells"].items():
        L.append("  %-42s n=%d  %s  %s" % (k, c["n"], "-" if c["mean"] is None else "%.1f" % c["mean"], " ".join("%.1f" % x for x in c["values"])))
    if "costs" in v:
        L.append("")
        L.append("rung costs (points): temperature %.1f | weight sharing %.1f | linear heads %.1f | one-sided loss %.1f | total %.1f" % (
            v["costs"]["c0_temperature"], v["costs"]["c1_weight_sharing"], v["costs"]["c2_heads"], v["costs"]["c3_loss"], v["total_gap"]))
    h = v["HL2"]
    L.append("")
    L.append("HL2  L3 reproduces the continuous game (within %.1f points): %s%s" % (TOL_GAME, h["status"], ("  L3 %.1f, game %.1f (difference %+.1f)" % (h["L3"], h["game"], h["difference"])) if "L3" in h else "  (%s)" % h.get("why", "")))
    h = v["HL1"]
    L.append("HL1  weight sharing is not the main cost: %s%s" % (h["status"], ("  within 2 points of SimCLR(0.1): %s; c1 smaller than max(c2, c3): %s" % (h["within_2_points"], h["c1_smaller_than_max_c2_c3"])) if "within_2_points" in h else "  (%s)" % h.get("why", "")))
    L.append("")
    L.append("discretisation stage (existing runs; Sender probe %, seed means): " + "  ".join("%s %s" % (k, "-" if c["mean"] is None else "%.1f" % c["mean"]) for k, c in v["stage"].items()))
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block L beyond the descriptive rungs"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "ladder_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
