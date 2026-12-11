"""Block S of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block S"), applied mechanically.

    python sens_gate.py [--root DIR] > runs_core/sens_report.txt        # also writes runs_core/sens_verdict.json

Reads runs_core/<run>/sens.json (sensitivity_profile.py).  R_C, R_G = word change rate under the colour / geometry family; D_C, D_G = relative feature
change; L_C, L_G = class accuracy lost by a clean-fitted linear probe.  Cells (seed means): V = 128 words and continuous messages trained under full
(seeds 0-4), crop-only (0-4) and colour-only (0, 1) augmentation.
  SP1  crop-only V = 128: R_C > R_G in at least 4 of 5 seeds; colour-only V = 128: R_G > R_C in both seeds.  Supported if both, partial if one.
  SP2  (R_C / R_G) of the crop-only cell >= 2 x (R_C / R_G) of the colour-only cell.
  SP3  R_C(crop-only) > R_C(full) and R_G(colour-only) > R_G(full).
  SP4  continuous channels, features: (D_C / D_G) of the crop-only cell > (D_C / D_G) of the colour-only cell.
  SP5  accessibility under shift: L_C >= 2 L_G (> 0) for crop-only V = 128 and L_G >= 2 L_C (> 0) for colour-only V = 128 (cell means).
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = {"V128 full": ["V128_s%d" % s for s in range(5)], "V128 crop": ["crop_V128_s%d" % s for s in range(5)], "V128 color": ["color_V128_s%d" % s for s in range(2)],
         "cont full": ["cont_s%d" % s for s in range(5)], "cont crop": ["crop_cont_s%d" % s for s in range(5)], "cont color": ["color_cont_s%d" % s for s in range(2)]}


def load(root):
    out = {}
    for cell, names in CELLS.items():
        runs = []
        for n in names:
            j = jload(os.path.join(root, "runs_core", n, "sens.json"))
            if j:
                runs.append(j["family"])
        out[cell] = runs
    return out


def m(runs, fam, key):
    v = [r[fam][key] for r in runs if key in r[fam]]
    return float(np.mean(v)) if v else None


def decide(root):
    d = load(root)
    need = {"V128 full": 5, "V128 crop": 5, "V128 color": 2, "cont crop": 5, "cont color": 2}
    short = [c for c, k in need.items() if len(d[c]) < k]
    v = {"n_runs": {c: len(r) for c, r in d.items()}}
    if short:
        for k in ("SP1", "SP2", "SP3", "SP4", "SP5"):
            v[k] = {"status": "INCOMPLETE", "why": "too few probed runs: %s" % ", ".join("%s (%d of %d)" % (c, len(d[c]), need[c]) for c in short)}
        v["may_claim"], v["never_claim"] = [], []
        return v
    crop, col, full = d["V128 crop"], d["V128 color"], d["V128 full"]
    n_crop = sum(r["colour"]["flip"] > r["geometry"]["flip"] for r in crop)
    n_col = sum(r["geometry"]["flip"] > r["colour"]["flip"] for r in col)
    ok1 = (n_crop >= 4) + (n_col == 2)
    v["SP1"] = {"status": "SUPPORTED" if ok1 == 2 else ("PARTIAL" if ok1 == 1 else "REFUTED"), "crop_seeds_colour_gt_geometry": int(n_crop), "colour_seeds_geometry_gt_colour": int(n_col)}
    cells = {c: {"R_C": m(d[c], "colour", "flip"), "R_G": m(d[c], "geometry", "flip"), "D_C": m(d[c], "colour", "feat"), "D_G": m(d[c], "geometry", "feat"),
                 "L_C": m(d[c], "colour", "acc_loss"), "L_G": m(d[c], "geometry", "acc_loss")} for c in d if d[c]}
    v["cells"] = cells
    ratio = lambda c, a, b: cells[c][a] / cells[c][b]
    r_crop, r_col = ratio("V128 crop", "R_C", "R_G"), ratio("V128 color", "R_C", "R_G")
    v["SP2"] = {"status": "SUPPORTED" if r_crop >= 2 * r_col else "REFUTED", "ratio_crop": r_crop, "ratio_color": r_col}
    ok3 = (cells["V128 crop"]["R_C"] > cells["V128 full"]["R_C"], cells["V128 color"]["R_G"] > cells["V128 full"]["R_G"])
    v["SP3"] = {"status": "SUPPORTED" if all(ok3) else ("PARTIAL" if any(ok3) else "REFUTED"), "R_C_crop_gt_full": bool(ok3[0]), "R_G_color_gt_full": bool(ok3[1]),
                "R_C": [cells["V128 crop"]["R_C"], cells["V128 full"]["R_C"]], "R_G": [cells["V128 color"]["R_G"], cells["V128 full"]["R_G"]]}
    q_crop, q_col = ratio("cont crop", "D_C", "D_G"), ratio("cont color", "D_C", "D_G")
    v["SP4"] = {"status": "SUPPORTED" if q_crop > q_col else "REFUTED", "ratio_crop": q_crop, "ratio_color": q_col}
    a, b = cells["V128 crop"], cells["V128 color"]
    ok5 = (a["L_C"] > 0 and a["L_C"] >= 2 * a["L_G"], b["L_G"] > 0 and b["L_G"] >= 2 * b["L_C"])
    v["SP5"] = {"status": "SUPPORTED" if all(ok5) else ("PARTIAL" if any(ok5) else "REFUTED"), "crop_colour_loss_at_least_twice_geometry": bool(ok5[0]),
                "color_geometry_loss_at_least_twice_colour": bool(ok5[1]), "crop": [a["L_C"], a["L_G"]], "color": [b["L_C"], b["L_G"]]}
    claims = []
    if v["SP1"]["status"] == "SUPPORTED" and v["SP2"]["status"] == "SUPPORTED":
        claims.append("double dissociation: the word of a crop-only model moves for colour, that of a colour-only model for geometry: what it is invariant to is what the augmentation randomised")
    if v["SP3"]["status"] == "SUPPORTED":
        claims.append("randomising a family is what makes the word insensitive to it (against full augmentation)")
    if v["SP4"]["status"] == "SUPPORTED":
        claims.append("the same dissociation holds for the continuous channel's features")
    if v["SP5"]["status"] == "SUPPORTED":
        claims.append("the class information a clean probe reads breaks under the family that was left shareable")
    v["may_claim"] = claims
    v["never_claim"] = ["a new principle (augmentation invariance is the premise of contrastive learning)", "that an unchanged word proves the information is absent from the features"]
    return v


def report(v):
    L = ["BLOCK S OF THE PRE-REGISTRATION (word-sensitivity profile), applied mechanically", "", "probed runs per cell: " + ", ".join("%s %d" % kv for kv in v["n_runs"].items()), ""]
    for k, title in (("SP1", "the word moves for what was left shareable (crop-only: colour > geometry in >= 4 of 5 seeds; colour-only: geometry > colour in both)"),
                     ("SP2", "double dissociation: (R_C/R_G) crop-only >= 2 x colour-only"), ("SP3", "randomising a family makes the word insensitive to it"),
                     ("SP4", "continuous channel, features: (D_C/D_G) crop-only > colour-only"), ("SP5", "the clean probe loses accuracy under the family left shareable")):
        d = v[k]
        L.append("%s  %s: %s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else ""))
        extra = {kk: vv for kk, vv in d.items() if kk != "status" and kk != "why"}
        if extra:
            L.append("      " + "  ".join("%s %s" % (kk, ("%.3f" % vv) if isinstance(vv, float) else (", ".join("%.3f" % x for x in vv) if isinstance(vv, list) else vv)) for kk, vv in extra.items()))
    if "cells" in v:
        L.append("")
        L.append("Cells (family means; R word change rate, D relative feature change, L class accuracy lost; C colour, G geometry):")
        for c, x in v["cells"].items():
            f = lambda y: "-" if y is None else "%.3f" % y
            L.append("  %-11s R_C %s R_G %s | D_C %s D_G %s | L_C %s L_G %s" % (c, f(x["R_C"]), f(x["R_G"]), f(x["D_C"]), f(x["D_G"]), f(x["L_C"]), f(x["L_G"])))
    L.append("")
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block S beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "sens_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
