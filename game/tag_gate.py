"""Block F of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block F"), applied mechanically.

    python tag_gate.py [--root DIR] > runs_core/tag_report.txt        # also writes runs_core/tag_verdict.json

A class-independent b-bit tag is planted in every image after the augmentation (tagdata.py); with a SHARED tag both views carry the same code
(b bits shared across views, whatever the augmentation does), with an UNSHARED tag (placebo) independent codes.  Quantities per cell (seed means,
10,000 clean tagged test images, bits): H = H(word), I_tag = I(word; tag), I_class = I(word; class) (excess plug-in, shuffled baseline),
eta0 = I_class / H of the same channel without a tag (the exchange rate), the Sender linear probe of the class (%), the Sender linear probe of the tag.
  F1  the word takes the shared tag at V = 128: I_tag >= 0.8 b for b = 2 and b = 4.  If F1 fails the tag was not used and F2-F7 are void.
  F2  V = 128, b = 4: I_class <= 0.67 * I_class(b = 0) (a fall of at least a third; the budget model itself predicts 0.4 to 0.6 of it).
  F3  the budget model I_class = eta0 * (H - I_tag), no free parameter, V = 128, b = 2, 4, 6: |observed - predicted| <= max(0.10, 0.30 predicted);
      SUPPORTED if all three cells pass, PARTIAL if two, REFUTED otherwise.
  F4  placebo (unshared tag, V = 128, b = 4): I_tag <= 0.15 and |I_class - I_class(b = 0)| <= 0.15.
  F5  b = 4: the Sender probe drops more for V = 128 than for the continuous channel, in both seeds.
  F6  b = 4: the relative loss of I_class, 1 - I_class(b = 4) / I_class(b = 0), is smaller at V = 2048 than at V = 128 (a wider channel loses less).
  F7  Spearman(I_class, probe) >= 0.85 over the cells with words: V = 128 at b = 0, 2, 4, 6 and placebo 4, V = 2048 at b = 0, 4, 6.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
F1_FRAC, F2_FRAC = 0.8, 0.67
F3_ABS, F3_REL = 0.10, 0.30
F4_TAG, F4_CLASS = 0.15, 0.15
F7_RHO = 0.85


def runs_of(chan, b, shared=True, seeds=(0, 1)):
    tag = "tag%d%s" % (b, "" if shared else "u")
    return ["%s_%s_s%d" % (tag, chan, s) for s in seeds]


class Data:
    def __init__(self, root):
        self.runs, self.core = os.path.join(root, "runs"), os.path.join(root, "runs_core")

    def probe(self, name):
        r = jload(os.path.join(self.runs, name, "readouts.json"))
        return None if r is None else 100.0 * r["sender"]["linear"]["acc"]

    def tag(self, name):
        return jload(os.path.join(self.core, name, "tag.json"))

    def base_words(self, name):
        a = jload(os.path.join(self.core, name, "attributes.json"))
        return None if a is None else a.get("word_info")

    def tagged_cell(self, names):
        out = []
        for n in names:
            t, p = self.tag(n), self.probe(n)
            if t and p is not None and "tag_probe_sender" in t:
                out.append({"name": n, "probe": p, "tag_probe": 100.0 * t["tag_probe_sender"], "H": t.get("H_word"), "I_tag": t.get("I_tag"),
                            "I_class": t.get("I_class"), "eta": t.get("eta")})
        return out

    def base_cell(self, chan, seeds):
        out = []
        for s in seeds:
            n = "%s_s%d" % (chan, s)
            p = self.probe(n)
            w = self.base_words(n)
            if p is None:
                continue
            row = {"name": n, "probe": p, "H": None, "I_tag": 0.0, "I_class": None, "eta": None}
            if w:
                row.update(H=w["H_word"], I_class=w["class"], eta=w["class"] / w["H_word"])
            out.append(row)
        return out


def mean(runs, key):
    v = [r[key] for r in runs if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def summ(runs):
    if not runs:
        return None
    return {"n": len(runs), **{k: mean(runs, k) for k in ("probe", "tag_probe", "H", "I_tag", "I_class", "eta")}, "probes": [r["probe"] for r in runs]}


def cells(data):
    c = {"V128 b=0": summ(data.base_cell("V128", range(5))), "V2048 b=0": summ(data.base_cell("V2048", range(2))), "cont b=0": summ(data.base_cell("cont", range(2)))}
    for chan, bs in (("V128", (2, 4, 6)), ("cont", (4, 6)), ("V2048", (4, 6))):
        for b in bs:
            c["%s b=%d" % (chan, b)] = summ(data.tagged_cell(runs_of(chan, b)))
    c["V128 b=4 unshared"] = summ(data.tagged_cell(runs_of("V128", 4, shared=False)))
    return c


def need(c, labs, keys):
    miss = [l for l in labs if c.get(l) is None or any(c[l].get(k) is None for k in keys)]
    return miss


def f1(c):
    miss = need(c, ["V128 b=2", "V128 b=4"], ["I_tag"])
    if miss:
        return {"status": "INCOMPLETE", "why": "no data for %s" % ", ".join(miss)}
    d = {b: {"I_tag": c["V128 b=%d" % b]["I_tag"], "needed": F1_FRAC * b} for b in (2, 4)}
    ok = all(v["I_tag"] >= v["needed"] for v in d.values())
    if c.get("V128 b=6") and c["V128 b=6"].get("I_tag") is not None:
        d["6 (reported)"] = {"I_tag": c["V128 b=6"]["I_tag"], "needed": F1_FRAC * 6}
    return {"status": "SUPPORTED" if ok else "REFUTED", "cells": d}


def f2(c):
    miss = need(c, ["V128 b=0", "V128 b=4"], ["I_class"])
    if miss:
        return {"status": "INCOMPLETE", "why": "no data for %s" % ", ".join(miss)}
    base, t = c["V128 b=0"]["I_class"], c["V128 b=4"]["I_class"]
    return {"status": "SUPPORTED" if t <= F2_FRAC * base else "REFUTED", "I_class_b0": base, "I_class_b4": t, "ratio": t / base}


def f3(c):
    miss = need(c, ["V128 b=0", "V128 b=2", "V128 b=4", "V128 b=6"], ["I_class", "H", "I_tag"])
    if miss:
        return {"status": "INCOMPLETE", "why": "no data for %s" % ", ".join(miss)}
    eta0 = c["V128 b=0"]["eta"]
    cellres, npass = {}, 0
    for b in (2, 4, 6):
        k = c["V128 b=%d" % b]
        pred = eta0 * (k["H"] - k["I_tag"])
        err = abs(k["I_class"] - pred)
        ok = err <= max(F3_ABS, F3_REL * pred)
        npass += ok
        cellres[b] = {"observed": k["I_class"], "predicted": pred, "H": k["H"], "I_tag": k["I_tag"], "abs_error": err, "pass": bool(ok)}
    return {"status": "SUPPORTED" if npass == 3 else ("PARTIAL" if npass == 2 else "REFUTED"), "eta0": eta0, "cells": cellres}


def f4(c):
    miss = need(c, ["V128 b=0", "V128 b=4 unshared"], ["I_class", "I_tag"])
    if miss:
        return {"status": "INCOMPLETE", "why": "no data for %s" % ", ".join(miss)}
    k, base = c["V128 b=4 unshared"], c["V128 b=0"]["I_class"]
    ok = k["I_tag"] <= F4_TAG and abs(k["I_class"] - base) <= F4_CLASS
    return {"status": "SUPPORTED" if ok else "REFUTED", "I_tag": k["I_tag"], "I_class": k["I_class"], "I_class_b0": base}


def f5(c):
    miss = need(c, ["V128 b=0", "V128 b=4", "cont b=0", "cont b=4"], ["probe"])
    if miss:
        return {"status": "INCOMPLETE", "why": "no data for %s" % ", ".join(miss)}
    out = {}
    for s in (0, 1):
        try:
            dv = c["V128 b=0"]["probes"][s] - c["V128 b=4"]["probes"][s] if s < len(c["V128 b=4"]["probes"]) else None
            dc = c["cont b=0"]["probes"][s] - c["cont b=4"]["probes"][s] if s < len(c["cont b=4"]["probes"]) else None
        except IndexError:
            dv = dc = None
        if dv is None or dc is None:
            return {"status": "INCOMPLETE", "why": "a seed is missing"}
        out[s] = {"drop_V128": dv, "drop_cont": dc, "wider_loses_less": dv > dc}
    n = sum(v["wider_loses_less"] for v in out.values())
    return {"status": "SUPPORTED" if n == 2 else ("UNRESOLVED" if n == 1 else "REFUTED"), "seeds": out}


def f6(c):
    miss = need(c, ["V128 b=0", "V128 b=4", "V2048 b=0", "V2048 b=4"], ["I_class"])
    if miss:
        return {"status": "INCOMPLETE", "why": "no data for %s" % ", ".join(miss)}
    r128 = 1 - c["V128 b=4"]["I_class"] / c["V128 b=0"]["I_class"]
    r2048 = 1 - c["V2048 b=4"]["I_class"] / c["V2048 b=0"]["I_class"]
    return {"status": "SUPPORTED" if r2048 < r128 else "REFUTED", "relative_loss_V128": r128, "relative_loss_V2048": r2048}


def f7(c):
    labs = ["V128 b=0", "V128 b=2", "V128 b=4", "V128 b=6", "V128 b=4 unshared", "V2048 b=0", "V2048 b=4", "V2048 b=6"]
    have = [l for l in labs if c.get(l) and c[l].get("I_class") is not None]
    if len(have) < len(labs):
        return {"status": "INCOMPLETE", "why": "cells without data: %s" % ", ".join(l for l in labs if l not in have)}
    rho = spearman([c[l]["I_class"] for l in labs], [c[l]["probe"] for l in labs])
    rho_h = spearman([c[l]["H"] for l in labs], [c[l]["probe"] for l in labs])
    return {"status": "SUPPORTED" if rho >= F7_RHO else "REFUTED", "spearman_I_class": rho, "spearman_H": rho_h, "n_cells": len(labs)}


def decide(root):
    c = cells(Data(root))
    v = {"F1": f1(c), "F2": f2(c), "F3": f3(c), "F4": f4(c), "F5": f5(c), "F6": f6(c), "F7": f7(c), "cells": c}
    v["tag_used"] = v["F1"]["status"] == "SUPPORTED"
    if v["F1"]["status"] == "REFUTED":
        v["note"] = "F1 refuted: the word did not take the shared tag, so F2-F7 are void"
    claims = []
    if v["tag_used"]:
        claims.append("a shared nuisance code of b bits is taken into the word (I(word; tag) close to b)")
        if v["F2"]["status"] == "SUPPORTED":
            claims.append("the class information of the word falls when a shared tag takes bits")
        if v["F3"]["status"] in ("SUPPORTED", "PARTIAL"):
            claims.append("the class information follows the budget model eta0 * (H - I_tag) (%s)" % v["F3"]["status"].lower())
        if v["F4"]["status"] == "SUPPORTED":
            claims.append("an unshared tag in the same pixels does not take bits: it is the shared information, not the pixels")
        if v["F5"]["status"] == "SUPPORTED":
            claims.append("the narrow channel's backbone loses more than the continuous channel's under the same planted tag (sign only)")
        if v["F6"]["status"] == "SUPPORTED":
            claims.append("a wider channel loses a smaller share of its class information")
        if v["F7"]["status"] == "SUPPORTED":
            claims.append("the Sender probe follows the word's class information across tag bits and widths (association)")
    v["may_claim"] = claims
    v["never_claim"] = ["a new principle (feature suppression by easy shared features is Chen, Luo and Li 2021; InfoMin is Tian et al. 2020)",
                        "an exact mutual information (plug-in estimates with a shuffled baseline)",
                        "a causal word -> backbone path from the probe-I_class association"]
    return v


def report(v):
    L = ["BLOCK F OF THE PRE-REGISTRATION (planted shared tag), applied mechanically", ""]
    for k, title in (("F1", "the word takes the shared tag (I_tag >= 0.8 b at b = 2, 4)"), ("F2", "class information of the word falls (b = 4: to at most 0.67 of its value)"),
                     ("F3", "budget model I_class = eta0 (H - I_tag), V = 128"), ("F4", "placebo: an unshared tag takes no bits"),
                     ("F5", "the narrow channel's probe drops more than the continuous channel's"), ("F6", "a wider channel loses a smaller share"),
                     ("F7", "probe follows I_class across cells")):
        d = v[k]
        L.append("%s  %s: %s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else ""))
        if k == "F1" and "cells" in d:
            L.append("      " + "  ".join("b=%s: I_tag %.2f (needs %.1f)" % (b, x["I_tag"], x["needed"]) for b, x in d["cells"].items()))
        if k == "F2" and "ratio" in d:
            L.append("      I_class %.3f -> %.3f bits, ratio %.2f" % (d["I_class_b0"], d["I_class_b4"], d["ratio"]))
        if k == "F3" and "cells" in d:
            L.append("      eta0 %.3f;  " % d["eta0"] + "  ".join("b=%d: observed %.3f predicted %.3f (H %.2f, I_tag %.2f) %s" % (b, x["observed"], x["predicted"], x["H"], x["I_tag"], "ok" if x["pass"] else "OFF") for b, x in d["cells"].items()))
        if k == "F4" and "I_tag" in d:
            L.append("      unshared b = 4: I_tag %.3f, I_class %.3f (no tag: %.3f)" % (d["I_tag"], d["I_class"], d["I_class_b0"]))
        if k == "F5" and "seeds" in d:
            L.append("      " + "  ".join("seed %d: drop V128 %.1f, drop cont %.1f" % (s, x["drop_V128"], x["drop_cont"]) for s, x in d["seeds"].items()))
        if k == "F6" and "relative_loss_V128" in d:
            L.append("      relative loss of I_class at b = 4: V128 %.2f, V2048 %.2f" % (d["relative_loss_V128"], d["relative_loss_V2048"]))
        if k == "F7" and "spearman_I_class" in d:
            L.append("      Spearman(I_class, probe) %.2f (needs >= %.2f), Spearman(H, probe) %.2f over %d cells" % (d["spearman_I_class"], F7_RHO, d["spearman_H"], d["n_cells"]))
    if v.get("note"):
        L.append("")
        L.append(v["note"])
    L.append("")
    L.append("Cells (seed means: probe %, tag probe %, H, I_tag, I_class, eta; bits):")
    for lab, c in v["cells"].items():
        if c is None:
            L.append("  %-20s no data" % lab)
        else:
            f = lambda x, fm: (fm % x) if x is not None else "  -  "
            L.append("  %-20s n=%d  probe %s  tag probe %s  H %s  I_tag %s  I_class %s  eta %s" % (lab, c["n"], f(c["probe"], "%5.1f"), f(c["tag_probe"], "%5.1f"), f(c["H"], "%5.2f"),
                                                                                                   f(c["I_tag"], "%5.2f"), f(c["I_class"], "%5.3f"), f(c["eta"], "%.3f")))
    L.append("")
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block F beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "tag_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
