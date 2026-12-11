"""Block T of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block T"), applied mechanically: the confirmatory replication of block F on seeds 2 and 3
(prerequisite relaxed to 0.75 b in advance) and the policy-dependence of the budget (crop-only, b = 2, seeds 0 and 1).

    python tag_gate2.py [--root DIR] > runs_core/tag2_report.txt          # also writes runs_core/tag2_verdict.json

Quantities as in tag_gate.py (cell means; bits): H = H(word), I_tag = I(word; tag), I_class = I(word; class), eta0 = I_class / H of the same channel and
augmentation WITHOUT a tag (all five seeds), the Sender linear probe of the class.
  T1  V = 128: I_tag >= 0.75 b for b = 2 and 4.  If it fails T2-T8 are void.
  T2  V = 128, b = 4: I_class <= 0.67 of its no-tag value.
  T3  budget model I_class = eta0 (H - I_tag) within max(0.10, 0.30 predicted) in V128 b=2, V128 b=4, V2048 b=4, V2048 b=6: supported if all four, partial if three.
  T4  placebo (unshared, V = 128, b = 4): I_tag <= 0.15 and |I_class - I_class(no tag)| <= 0.15.
  T5  b = 4: the probe drops more for V = 128 than for the continuous channel in both seeds, and the continuous channel loses at most 5 points.
  T6  b = 4: the relative loss of I_class is smaller at V = 2048 than at V = 128.
  T7  Spearman(I_class, probe) >= 0.85 over nine cells (V128 b=0, 2, 4, placebo; V2048 b=0, 4, 6; crop-only V128 b=0, 2).
  T8  crop-only V = 128, b = 2: I_class within max(0.05, 0.30 predicted) of eta0_crop (H - I_tag).
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import spearman
from tag_gate import Data, summ

HERE = os.path.dirname(os.path.abspath(__file__))
T1_FRAC, T2_FRAC, T3_ABS, T3_REL, T4_TAG, T4_CLASS, T5_CONT, T7_RHO, T8_ABS, T8_REL = 0.75, 0.67, 0.10, 0.30, 0.15, 0.15, 5.0, 0.85, 0.05, 0.30
SEEDS = (2, 3)


def names(prefix, b, chan, shared=True, seeds=SEEDS):
    return ["tag%s%d%s_%s_s%d" % (prefix, b, "" if shared else "u", chan, s) for s in seeds]


def cells(d):
    c = {"V128 b=0": summ(d.base_cell("V128", range(5))), "V2048 b=0": summ(d.base_cell("V2048", range(5))), "cont b=0": summ(d.base_cell("cont", range(5))),
         "crop V128 b=0": summ(d.base_cell("crop_V128", range(5)))}
    c["V128 b=2"] = summ(d.tagged_cell(names("", 2, "V128")))
    c["V128 b=4"] = summ(d.tagged_cell(names("", 4, "V128")))
    c["V128 b=4 unshared"] = summ(d.tagged_cell(names("", 4, "V128", shared=False)))
    c["cont b=4"] = summ(d.tagged_cell(names("", 4, "cont")))
    c["V2048 b=4"] = summ(d.tagged_cell(names("", 4, "V2048")))
    c["V2048 b=6"] = summ(d.tagged_cell(names("", 6, "V2048")))
    c["crop V128 b=2"] = summ(d.tagged_cell(names("c", 2, "V128", seeds=(0, 1))))
    return c


def need(c, labs, keys, n=2):
    return [l for l in labs if c.get(l) is None or c[l]["n"] < (n if "b=0" not in l else 5) or any(c[l].get(k) is None for k in keys)]


def inc(miss):
    return {"status": "INCOMPLETE", "why": "no (or too few) runs for %s" % ", ".join(miss)}


def t1(c):
    m = need(c, ["V128 b=2", "V128 b=4"], ["I_tag"])
    if m:
        return inc(m)
    cells_ = {b: {"I_tag": c["V128 b=%d" % b]["I_tag"], "needed": T1_FRAC * b} for b in (2, 4)}
    return {"status": "SUPPORTED" if all(x["I_tag"] >= x["needed"] for x in cells_.values()) else "REFUTED", "cells": cells_}


def t2(c):
    m = need(c, ["V128 b=0", "V128 b=4"], ["I_class"])
    if m:
        return inc(m)
    r = c["V128 b=4"]["I_class"] / c["V128 b=0"]["I_class"]
    return {"status": "SUPPORTED" if r <= T2_FRAC else "REFUTED", "ratio": r, "I_class_b0": c["V128 b=0"]["I_class"], "I_class_b4": c["V128 b=4"]["I_class"]}


def t3(c):
    labs = [("V128 b=2", "V128 b=0"), ("V128 b=4", "V128 b=0"), ("V2048 b=4", "V2048 b=0"), ("V2048 b=6", "V2048 b=0")]
    m = need(c, [a for a, _ in labs] + ["V128 b=0", "V2048 b=0"], ["I_class", "H"])
    if m:
        return inc(m)
    out, npass = {}, 0
    for lab, base in labs:
        k, eta0 = c[lab], c[base]["eta"]
        pred = eta0 * (k["H"] - k["I_tag"])
        ok = abs(k["I_class"] - pred) <= max(T3_ABS, T3_REL * pred)
        npass += ok
        out[lab] = {"observed": k["I_class"], "predicted": pred, "eta0": eta0, "H": k["H"], "I_tag": k["I_tag"], "pass": bool(ok)}
    return {"status": "SUPPORTED" if npass == 4 else ("PARTIAL" if npass == 3 else "REFUTED"), "cells": out}


def t4(c):
    m = need(c, ["V128 b=0", "V128 b=4 unshared"], ["I_class", "I_tag"])
    if m:
        return inc(m)
    k, base = c["V128 b=4 unshared"], c["V128 b=0"]["I_class"]
    return {"status": "SUPPORTED" if k["I_tag"] <= T4_TAG and abs(k["I_class"] - base) <= T4_CLASS else "REFUTED", "I_tag": k["I_tag"], "I_class": k["I_class"], "I_class_b0": base}


def t5(c):
    m = need(c, ["V128 b=0", "V128 b=4", "cont b=0", "cont b=4"], ["probe"])
    if m:
        return inc(m)
    out = {}
    for i, s in enumerate(SEEDS):
        dv = c["V128 b=0"]["probes"][s] - c["V128 b=4"]["probes"][i]
        dc = c["cont b=0"]["probes"][s] - c["cont b=4"]["probes"][i]
        out[s] = {"drop_V128": dv, "drop_cont": dc, "ok": bool(dv > dc and dc <= T5_CONT)}
    return {"status": "SUPPORTED" if all(x["ok"] for x in out.values()) else "REFUTED", "seeds": out}


def t6(c):
    m = need(c, ["V128 b=0", "V128 b=4", "V2048 b=0", "V2048 b=4"], ["I_class"])
    if m:
        return inc(m)
    a = 1 - c["V128 b=4"]["I_class"] / c["V128 b=0"]["I_class"]
    b = 1 - c["V2048 b=4"]["I_class"] / c["V2048 b=0"]["I_class"]
    return {"status": "SUPPORTED" if b < a else "REFUTED", "relative_loss_V128": a, "relative_loss_V2048": b}


def t7(c):
    labs = ["V128 b=0", "V128 b=2", "V128 b=4", "V128 b=4 unshared", "V2048 b=0", "V2048 b=4", "V2048 b=6", "crop V128 b=0", "crop V128 b=2"]
    m = need(c, labs, ["I_class", "H", "probe"])
    if m:
        return inc(m)
    rho = spearman([c[l]["I_class"] for l in labs], [c[l]["probe"] for l in labs])
    return {"status": "SUPPORTED" if rho >= T7_RHO else "REFUTED", "spearman_I_class": rho, "spearman_H": spearman([c[l]["H"] for l in labs], [c[l]["probe"] for l in labs]), "n_cells": len(labs)}


def t8(c):
    m = need(c, ["crop V128 b=0", "crop V128 b=2"], ["I_class", "H", "I_tag"])
    if m:
        return inc(m)
    k, eta0 = c["crop V128 b=2"], c["crop V128 b=0"]["eta"]
    pred = eta0 * (k["H"] - k["I_tag"])
    return {"status": "SUPPORTED" if abs(k["I_class"] - pred) <= max(T8_ABS, T8_REL * pred) else "REFUTED", "observed": k["I_class"], "predicted": pred, "eta0_crop": eta0,
            "H": k["H"], "I_tag": k["I_tag"], "I_class_b0": c["crop V128 b=0"]["I_class"]}


def decide(root):
    c = cells(Data(root))
    v = {"T1": t1(c), "T2": t2(c), "T3": t3(c), "T4": t4(c), "T5": t5(c), "T6": t6(c), "T7": t7(c), "T8": t8(c), "cells": c}
    v["tag_used"] = v["T1"]["status"] == "SUPPORTED"
    if v["T1"]["status"] == "REFUTED":
        v["note"] = "T1 refuted: the word did not take most of the shared tag, so T2-T8 are void"
    claims = []
    if v["tag_used"]:
        claims.append("a shared nuisance code of b bits is taken into the word (confirmed on new seeds)")
        if v["T2"]["status"] == "SUPPORTED":
            claims.append("the class information of the word falls when a shared tag takes bits")
        if v["T3"]["status"] in ("SUPPORTED", "PARTIAL"):
            claims.append("the class information follows the budget model eta0 x (H - I_tag) at V = 128 and 2048 (%s)" % v["T3"]["status"].lower())
        if v["T4"]["status"] == "SUPPORTED":
            claims.append("an unshared tag in the same pixels takes no bits: it is the shared information, not the pixels")
        if v["T5"]["status"] == "SUPPORTED":
            claims.append("the narrow channel's backbone loses much more than the continuous channel's under the same tag")
        if v["T6"]["status"] == "SUPPORTED":
            claims.append("a wider channel loses a smaller share of its class information")
        if v["T7"]["status"] == "SUPPORTED":
            claims.append("the Sender probe follows the word's class information across tag bits, widths and augmentations (association)")
        if v["T8"]["status"] == "SUPPORTED":
            claims.append("the budget model holds with the augmentation's own exchange rate: the class information lost per tag bit scales with eta0")
    v["may_claim"] = claims
    v["never_claim"] = ["a new principle (Chen, Luo and Li 2021; Tian et al. 2020)", "an exact mutual information (plug-in estimates with a shuffled baseline)",
                        "that an easier game is excluded as the cause (the placebo does not make the game easier)", "anything beyond CIFAR-10 and 2 to 6 bits of a synthetic tag"]
    return v


def report(v):
    L = ["BLOCK T OF THE PRE-REGISTRATION (confirmatory replication of the planted shared tag), applied mechanically", ""]
    for k, title in (("T1", "the word takes the shared tag (I_tag >= 0.75 b at b = 2, 4)"), ("T2", "class information falls to <= 0.67 at b = 4"), ("T3", "budget model I_class = eta0 (H - I_tag), four cells"),
                     ("T4", "placebo takes no bits"), ("T5", "narrow channel's probe drops more than the continuous one (<= 5 points)"), ("T6", "a wider channel loses a smaller share"),
                     ("T7", "probe follows I_class across nine cells"), ("T8", "crop-only budget with the augmentation's own eta0")):
        d = v[k]
        L.append("%s  %s: %s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else ""))
        if "cells" in d and k in ("T1", "T3"):
            for lab, x in d["cells"].items():
                if k == "T1":
                    L.append("      b=%s: I_tag %.2f (needs %.2f)" % (lab, x["I_tag"], x["needed"]))
                else:
                    L.append("      %-10s observed %.3f predicted %.3f (eta0 %.3f, H %.2f, I_tag %.2f) %s" % (lab, x["observed"], x["predicted"], x["eta0"], x["H"], x["I_tag"], "ok" if x["pass"] else "OFF"))
        elif k == "T2" and "ratio" in d:
            L.append("      I_class %.3f -> %.3f bits, ratio %.2f" % (d["I_class_b0"], d["I_class_b4"], d["ratio"]))
        elif k == "T4" and "I_tag" in d:
            L.append("      unshared: I_tag %.3f, I_class %.3f (no tag %.3f)" % (d["I_tag"], d["I_class"], d["I_class_b0"]))
        elif k == "T5" and "seeds" in d:
            L.append("      " + "  ".join("seed %d: drop V128 %.1f, drop cont %.1f" % (s, x["drop_V128"], x["drop_cont"]) for s, x in d["seeds"].items()))
        elif k == "T6" and "relative_loss_V128" in d:
            L.append("      relative loss V128 %.2f, V2048 %.2f" % (d["relative_loss_V128"], d["relative_loss_V2048"]))
        elif k == "T7" and "spearman_I_class" in d:
            L.append("      Spearman(I_class, probe) %.2f (needs >= %.2f), Spearman(H, probe) %.2f, %d cells" % (d["spearman_I_class"], T7_RHO, d["spearman_H"], d["n_cells"]))
        elif k == "T8" and "observed" in d:
            L.append("      observed %.3f predicted %.3f (eta0_crop %.3f, H %.2f, I_tag %.2f; no tag I_class %.3f)" % (d["observed"], d["predicted"], d["eta0_crop"], d["H"], d["I_tag"], d["I_class_b0"]))
    if v.get("note"):
        L += ["", v["note"]]
    L += ["", "Cells (seed means: probe %, tag probe %, H, I_tag, I_class, eta; bits):"]
    for lab, x in v["cells"].items():
        if x is None:
            L.append("  %-20s no data" % lab)
        else:
            f = lambda y, fm: (fm % y) if y is not None else "  -  "
            L.append("  %-20s n=%d  probe %s  tag probe %s  H %s  I_tag %s  I_class %s  eta %s" % (lab, x["n"], f(x["probe"], "%5.1f"), f(x["tag_probe"], "%5.1f"), f(x["H"], "%5.2f"), f(x["I_tag"], "%5.2f"), f(x["I_class"], "%5.3f"), f(x["eta"], "%.3f")))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block T beyond the descriptive cells"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "tag2_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
