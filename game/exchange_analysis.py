"""Block E of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block E"), applied mechanically.

    python exchange_analysis.py [--root DIR] > runs_core/exchange_report.txt     # also writes runs_core/exchange_verdict.json

The rules were written on 2026-11-20 after the first gate (verdict STOP) and before the colour-only runs were trained.  Nothing here reopens HB of
the first gate.  The quantities:  I = I(word; class) and H = H(word) in bits on the 10,000 clean test images (excess plug-in information, shuffled
baseline: attributes.py, word_info), eta = I / H, the class-explained fraction of the word's entropy (Theil's uncertainty coefficient), and the
Sender linear probe (%).  Cell values are means over the seeds present.

  HC1  eta of the full-augmentation cells V = 32 and V = 512 (seeds 0-2) lies in [0.14, 0.23]; refuted if either lies outside.
  HC2  eta of the colour-only V = 128 cell is below 0.12 (at least 1.5 times under the full value 0.183); refuted otherwise.
  HD   pooled over 15 cells, Spearman(I, probe) >= 0.85 and it exceeds Spearman(H, probe) by at least 0.25.  Out-of-sample check (reported, not
       part of HD's wording): the colour-only cell's rank by probe is within one place of its rank by I.  An association, not a mediation.
  HB2  Delta S_color (model-free, colour-only minus full) has a range of at least 0.3 bit (else untestable); for the colour-only V = 128 words
       (seeds 0-1 against full seeds 0-1) Spearman(Delta S, Delta C) > 0.5 AND the mean Delta C of the attributes with Delta S above the median
       exceeds the mean Delta C of the others AND, pooled over both interventions (crop-only seeds 2-4, colour-only; Delta S and Delta C
       standardised within each; 18 pairs), Spearman > 0.5.  Refuted if Delta C_color < 0 for every attribute.
  HA2  I_color = drop_color(V = 128) - drop_color(continuous), drop = full minus colour-only probe, seeds 0 and 1: positive in both seeds.
If HC1 and HD are both refuted the exchange-rate observation is dropped from the report.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
BAND = (0.14, 0.23)
HC2_LIMIT = 0.12
HD_RHO, HD_GAP = 0.85, 0.25
HB_RHO, RANGE_MIN = 0.5, 0.3


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def rank(x):
    """average ranks (ties share their mean rank)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() if x.std() > 0 else 1.0)


def seeds(prefix, lo, hi):
    return ["%s_s%d" % (prefix, s) for s in range(lo, hi + 1)]


SEEN = [("full V=4", seeds("V4", 0, 4)), ("full V=128", seeds("V128", 0, 4)), ("full V=2048", seeds("V2048", 0, 1)), ("full 7 bits", seeds("sigk7", 0, 1)),
        ("crop V=4", seeds("crop_V4", 0, 4)), ("crop V=128", seeds("crop_V128", 0, 4)), ("crop V=2048", seeds("crop_V2048", 0, 1)), ("crop 7 bits", seeds("crop_sigk7", 0, 1))]
NEW_FULL = [("full V=32", seeds("V32", 0, 2)), ("full V=512", seeds("V512", 0, 2)), ("full V=10", seeds("V10", 0, 1)), ("full 5 bits", seeds("sigk5", 0, 1)),
            ("full 9 bits", seeds("sigk9", 0, 1)), ("full 11 bits", seeds("sigk11", 0, 1))]
COLOR = [("color V=128", seeds("color_V128", 0, 1))]


class Data:
    def __init__(self, root):
        self.root = root
        self.runs, self.core = os.path.join(root, "runs"), os.path.join(root, "runs_core")

    def probe(self, name):
        r = jload(os.path.join(self.runs, name, "readouts.json"))
        return None if r is None else 100.0 * r["sender"]["linear"]["acc"]

    def words(self, name):
        a = jload(os.path.join(self.core, name, "attributes.json"))
        return None if a is None else a.get("word_info")

    def cell(self, names):
        out = []
        for n in names:
            w, p = self.words(n), self.probe(n)
            if w and p is not None:
                out.append({"name": n, "probe": p, "H": w["H_word"], "I": w["class"], "eta": w["class"] / w["H_word"], "w": w})
        return out


def cell_summary(runs):
    if not runs:
        return None
    return {"n": len(runs), "probe": float(np.mean([r["probe"] for r in runs])), "H": float(np.mean([r["H"] for r in runs])),
            "I": float(np.mean([r["I"] for r in runs])), "eta": float(np.mean([r["eta"] for r in runs])),
            "eta_runs": [r["eta"] for r in runs], "names": [r["name"] for r in runs]}


def mean_attr(runs):
    return {a: float(np.mean([r["w"][a] for r in runs])) for a in ATTRS + ["class", "H_word"]}


def hc1(cells):
    out = {"cells": {}}
    for lab in ("full V=32", "full V=512"):
        c = cells.get(lab)
        if c is None or c["n"] < 3:
            return {"status": "INCOMPLETE", "why": "%s needs seeds 0-2 (have %d)" % (lab, 0 if c is None else c["n"])}
        out["cells"][lab] = {"eta": c["eta"], "inside": BAND[0] <= c["eta"] <= BAND[1], "eta_runs": c["eta_runs"]}
    out["status"] = "SUPPORTED" if all(v["inside"] for v in out["cells"].values()) else "REFUTED"
    out["exploratory"] = {lab: {"eta": cells[lab]["eta"], "inside": BAND[0] <= cells[lab]["eta"] <= BAND[1], "n": cells[lab]["n"]}
                          for lab in ("full V=10", "full 5 bits", "full 9 bits", "full 11 bits") if cells.get(lab)}
    return out


def hc2(cells):
    c = cells.get("color V=128")
    if c is None:
        return {"status": "INCOMPLETE", "why": "no colour-only V = 128 word information"}
    return {"status": "SUPPORTED" if c["eta"] < HC2_LIMIT else "REFUTED", "eta": c["eta"], "n": c["n"], "eta_runs": c["eta_runs"], "limit": HC2_LIMIT}


def hd(cells):
    labs = [lab for lab, _ in SEEN + NEW_FULL + COLOR]
    missing = [lab for lab in labs if cells.get(lab) is None]
    if missing:
        return {"status": "INCOMPLETE", "why": "cells without data: %s" % ", ".join(missing)}
    P = np.array([cells[l]["probe"] for l in labs])
    I = np.array([cells[l]["I"] for l in labs])
    H = np.array([cells[l]["H"] for l in labs])
    rho_i, rho_h = spearman(I, P), spearman(H, P)
    ok = rho_i >= HD_RHO and (rho_i - rho_h) >= HD_GAP
    k = labs.index("color V=128")
    rp, ri = rank(P)[k], rank(I)[k]
    return {"status": "SUPPORTED" if ok else "REFUTED", "spearman_I": rho_i, "spearman_H": rho_h, "gap": rho_i - rho_h, "n_cells": len(labs),
            "oos_colour_rank_probe": float(rp), "oos_colour_rank_I": float(ri), "oos_within_one_place": bool(abs(rp - ri) <= 1.0),
            "cells": {l: {"probe": float(p), "I": float(i), "H": float(h)} for l, p, i, h in zip(labs, P, I, H)}}


def delta_attr(full_runs, other_runs):
    f, o = mean_attr(full_runs), mean_attr(other_runs)
    return np.array([o[a] - f[a] for a in ATTRS])


def hb2(data, shared_full, shared_color):
    if not shared_color or not shared_full:
        return {"status": "INCOMPLETE", "why": "model-free shared bits missing"}
    dS = np.array([shared_color["policies"]["color"][a]["shared_bits"] - shared_full["policies"]["full"][a]["shared_bits"] for a in ATTRS])
    rng = float(dS.max() - dS.min())
    if rng < RANGE_MIN:
        return {"status": "UNTESTABLE", "why": "range of Delta S_color is %.2f bit (< %.1f)" % (rng, RANGE_MIN), "delta_S": dict(zip(ATTRS, dS.tolist()))}
    full01 = data.cell(seeds("V128", 0, 1))
    col01 = data.cell(seeds("color_V128", 0, 1))
    if len(full01) < 2 or len(col01) < 1:
        return {"status": "INCOMPLETE", "why": "needs full V128 seeds 0-1 and colour-only V128 words (have %d, %d)" % (len(full01), len(col01))}
    dC = delta_attr(full01, col01)
    rho = spearman(dS, dC)
    top = dS > np.median(dS)
    sel = float(dC[top].mean() - dC[~top].mean())
    # pooled with the crop-only intervention (strict tier of the first gate: crop seeds 2-4 against full seeds 2-4)
    f_s, c_s = data.cell(seeds("V128", 2, 4)), data.cell(seeds("crop_V128", 2, 4))
    pooled = float("nan")
    dS_crop = None
    shared_crop = shared_full["policies"].get("crop")
    if len(f_s) >= 1 and len(c_s) >= 1 and shared_crop:
        dS_crop = np.array([shared_crop[a]["shared_bits"] - shared_full["policies"]["full"][a]["shared_bits"] for a in ATTRS])
        dC_crop = delta_attr(f_s, c_s)
        pooled = spearman(np.concatenate([zscore(dS_crop), zscore(dS)]), np.concatenate([zscore(dC_crop), zscore(dC)]))
    out = {"delta_S": dict(zip(ATTRS, dS.tolist())), "delta_C": dict(zip(ATTRS, dC.tolist())), "range_S": rng, "spearman": rho,
           "selection_contrast": sel, "spearman_pooled": pooled, "n_runs": [len(full01), len(col01)],
           "attributes_rising": [a for a, v in zip(ATTRS, dC) if v > 0]}
    if bool(np.all(dC < 0)):
        out.update(status="REFUTED", why="the word's information falls for every attribute (nine attributes are not what the word is made of)")
    elif rho > HB_RHO and sel > 0 and pooled > HB_RHO:
        out.update(status="SUPPORTED", why="rho > 0.5, the attributes that became shareable gain more, and the pooled correlation also exceeds 0.5")
    else:
        out.update(status="UNRESOLVED", why="at least one of the three conditions is not met")
    return out


def ha2(data):
    out = {"seeds": {}}
    for s in (0, 1):
        names = ["V128_s%d" % s, "color_V128_s%d" % s, "cont_s%d" % s, "color_cont_s%d" % s]
        v = [data.probe(n) for n in names]
        if any(x is None for x in v):
            return {"status": "INCOMPLETE", "why": "missing probe for seed %d (%s)" % (s, ", ".join(n for n, x in zip(names, v) if x is None))}
        drop_d, drop_c = v[0] - v[1], v[2] - v[3]
        out["seeds"][s] = {"drop_V128": drop_d, "drop_cont": drop_c, "interaction": drop_d - drop_c, "probes": dict(zip(names, v))}
    signs = [out["seeds"][s]["interaction"] > 0 for s in (0, 1)]
    out["status"] = "SUPPORTED" if all(signs) else ("UNRESOLVED" if any(signs) else "REFUTED")
    return out


def decide(root):
    data = Data(root)
    shared_full = jload(os.path.join(data.core, "view_shared_info.json"))
    shared_color = jload(os.path.join(data.core, "view_shared_info_color.json"))
    cells = {lab: cell_summary(data.cell(names)) for lab, names in SEEN + NEW_FULL + COLOR}
    v = {"HC1": hc1(cells), "HC2": hc2(cells), "HD": hd(cells), "HB2": hb2(data, shared_full, shared_color), "HA2": ha2(data), "cells": cells}
    claims = []
    if v["HC1"]["status"] == "SUPPORTED":
        claims.append("class bits per used bit of the word (eta) is about the same at V = 32 and V = 512 as at the seen vocabularies, under full augmentation")
    if v["HC2"]["status"] == "SUPPORTED":
        claims.append("removing the crop lowers eta, as removing colour did: the augmentation sets the exchange rate")
    if v["HD"]["status"] == "SUPPORTED":
        claims.append("across channels and augmentations the Sender probe follows the word's class information, not its used bits (an association, not a mediation)")
    if v["HB2"]["status"] == "SUPPORTED":
        claims.append("the word's information moves toward the attributes that became shareable under a second intervention")
    if v["HA2"]["status"] == "SUPPORTED":
        claims.append("the V = 128 channel loses more than the continuous channel also when the crop is removed (two seeds, sign only)")
    v["drop_exchange_rate"] = v["HC1"]["status"] == "REFUTED" and v["HD"]["status"] == "REFUTED"
    v["may_claim"] = claims
    v["never_claim"] = ["a new principle", "an exact mutual information (the InfoNCE quantities are lower bounds; I(W; class) is a plug-in estimate)",
                        "a causal word -> backbone path (I(W; class) and the probe are both read from the same backbone)",
                        "anything about the continuous channel from I(W; class)"]
    return v


def report(v):
    L = ["BLOCK E OF THE PRE-REGISTRATION, applied mechanically (rules in REPORT_NOTES.md, written 2026-11-20 before the runs)", ""]
    h = v["HC1"]
    L.append("HC1  eta of the unseen vocabularies V = 32, 512 in [%.2f, %.2f] (full augmentation, seeds 0-2): %s%s" % (BAND[0], BAND[1], h["status"], ("  (%s)" % h["why"]) if "why" in h else ""))
    for lab, d in h.get("cells", {}).items():
        L.append("      %-12s eta %.3f  inside: %s  runs %s" % (lab, d["eta"], d["inside"], " ".join("%.3f" % x for x in d["eta_runs"])))
    for lab, d in h.get("exploratory", {}).items():
        L.append("      [exploratory] %-12s eta %.3f  inside: %s  n=%d" % (lab, d["eta"], d["inside"], d["n"]))
    h = v["HC2"]
    L.append("HC2  eta of the colour-only V = 128 cell below %.2f: %s%s" % (HC2_LIMIT, h["status"], ("  eta %.3f (n=%d; runs %s)" % (h["eta"], h["n"], " ".join("%.3f" % x for x in h["eta_runs"]))) if "eta" in h else "  (%s)" % h.get("why", "")))
    h = v["HD"]
    if "spearman_I" in h:
        L.append("HD   pooled over %d cells: Spearman(I, probe) %.2f, Spearman(H, probe) %.2f, gap %.2f (needs >= %.2f and >= %.2f): %s" % (h["n_cells"], h["spearman_I"], h["spearman_H"], h["gap"], HD_RHO, HD_GAP, h["status"]))
        L.append("      out-of-sample check, colour-only cell: rank by probe %.0f, by I %.0f, within one place: %s" % (h["oos_colour_rank_probe"], h["oos_colour_rank_I"], h["oos_within_one_place"]))
    else:
        L.append("HD   %s  (%s)" % (h["status"], h.get("why", "")))
    h = v["HB2"]
    if "spearman" in h:
        L.append("HB2  colour-only intervention: Spearman(Delta S, Delta C) %+.2f, selection contrast %+.3f bit, pooled with crop-only %+.2f, range of Delta S %.2f: %s  (%s)" % (h["spearman"], h["selection_contrast"], h["spearman_pooled"], h["range_S"], h["status"], h["why"]))
        L.append("      Delta S: " + " ".join("%s %+.2f" % (a[:8], h["delta_S"][a]) for a in ATTRS))
        L.append("      Delta C: " + " ".join("%s %+.3f" % (a[:8], h["delta_C"][a]) for a in ATTRS))
        L.append("      attributes whose word information rises: %s" % (", ".join(h["attributes_rising"]) or "none"))
    else:
        L.append("HB2  %s  (%s)" % (h["status"], h.get("why", "")))
    h = v["HA2"]
    if "seeds" in h:
        L.append("HA2  interaction under colour-only, raw: %s  -> %s" % ("  ".join("seed %d %+.2f (drop V128 %.1f, drop cont %.1f)" % (s, d["interaction"], d["drop_V128"], d["drop_cont"]) for s, d in h["seeds"].items()), h["status"]))
    else:
        L.append("HA2  %s  (%s)" % (h["status"], h.get("why", "")))
    L.append("")
    L.append("Cells (probe %, H(W) bits, I(W;class) bits, eta; seed means):")
    for lab, c in v["cells"].items():
        if c:
            L.append("  %-13s n=%d  probe %5.1f  H %5.2f  I %5.3f  eta %.3f" % (lab, c["n"], c["probe"], c["H"], c["I"], c["eta"]))
        else:
            L.append("  %-13s no data" % lab)
    L.append("")
    if v["drop_exchange_rate"]:
        L.append("HC1 and HD are both refuted: the exchange-rate observation is DROPPED from the report (reported as a falsified post hoc pattern).")
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block E beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "exchange_verdict.json"), "w"), indent=1, default=float)
    print(report(v))                                  # chain_e1.sh redirects this into runs_core/exchange_report.txt


if __name__ == "__main__":
    main()
