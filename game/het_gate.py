"""Block X of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block X"), applied mechanically.

    python het_gate.py [--root DIR] > runs_core/het_report.txt            # also writes runs_core/het_verdict.json

Heterogeneous parties: the Sender sees the luminance of the image, the Receiver its colour differences (R - Y, G - Y, B - Y); no weight sharing is possible.
Crop-and-flip augmentation, seeds 0 and 1.  Cells: continuous message, one word V = 2048, V = 128, 32 bits; control with both agents on the luminance
(continuous, V = 2048).  Sender = luminance backbone (probed on luminance inputs), Receiver = colour-difference backbone.  Floors: untrained backbones.
  HX1  the compression gap of the Sender, probe(continuous) - probe(V = 2048), is at most half of the homogeneous RGB crop-only gap (19.2): <= 9.6 points.
  HX2  eta = I(word; class) / H(word) of the heterogeneous V = 128 cell exceeds the full-augmentation value 0.183.
  HX3  the Sender's probe at heterogeneous V = 128 exceeds the untrained luminance backbone by at least 5 points.
  HX4  eta(heterogeneous V = 2048) > eta(luminance-luminance V = 2048).
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = {"het continuous": "x_lumchroma_cont", "het V=2048": "x_lumchroma_V2048", "het V=128": "x_lumchroma_V128", "het 32 bits": "x_lumchroma_sigk32",
         "lum-lum continuous": "x_lum_cont", "lum-lum V=2048": "x_lum_V2048"}
RGB_GAP, GAP_FRAC, ETA_FULL, FLOOR_MARGIN = 19.2, 0.5, 0.183, 5.0


def runs(root, prefix, seeds=(0, 1)):
    out = []
    for s in seeds:
        name = "%s_s%d" % (prefix, s)
        r = jload(os.path.join(root, "runs", name, "readouts.json"))
        if not r:
            continue
        a = jload(os.path.join(root, "runs_core", name, "attributes.json"))
        w = a.get("word_info") if a else None
        out.append({"sender": 100.0 * r["sender"]["linear"]["acc"], "receiver": 100.0 * r["receiver"]["linear"]["acc"],
                    "eta": (w["class"] / w["H_word"]) if w else None, "H": w["H_word"] if w else None, "I": w["class"] if w else None})
    return out


def mean(rs, key):
    v = [r[key] for r in rs if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def decide(root):
    c = {lab: runs(root, pre) for lab, pre in CELLS.items()}
    floors = {"lumchroma": runs(root, "floor_lumchroma"), "lum": runs(root, "floor_lum")}
    v = {"cells": {lab: {"n": len(r), "sender": mean(r, "sender"), "receiver": mean(r, "receiver"), "eta": mean(r, "eta"), "H": mean(r, "H"), "I": mean(r, "I")} for lab, r in c.items()},
         "floors": {k: {"n": len(r), "sender": mean(r, "sender"), "receiver": mean(r, "receiver")} for k, r in floors.items()}}
    inc = lambda why: {"status": "INCOMPLETE", "why": why}
    if len(c["het continuous"]) < 2 or len(c["het V=2048"]) < 2:
        v["HX1"] = inc("needs heterogeneous continuous and V = 2048, 2 seeds each")
    else:
        gap = v["cells"]["het continuous"]["sender"] - v["cells"]["het V=2048"]["sender"]
        v["HX1"] = {"status": "SUPPORTED" if gap <= GAP_FRAC * RGB_GAP else "REFUTED", "gap": gap, "limit": GAP_FRAC * RGB_GAP}
    eta128 = v["cells"]["het V=128"]["eta"]
    v["HX2"] = inc("needs heterogeneous V = 128, 2 seeds") if len(c["het V=128"]) < 2 or eta128 is None else \
        {"status": "SUPPORTED" if eta128 > ETA_FULL else "REFUTED", "eta": eta128, "full_augmentation_eta": ETA_FULL, "eta_V2048": v["cells"]["het V=2048"]["eta"]}
    fl = v["floors"]["lumchroma"]["sender"]
    if len(c["het V=128"]) < 2 or fl is None:
        v["HX3"] = inc("needs heterogeneous V = 128 and the untrained backbones")
    else:
        margin = v["cells"]["het V=128"]["sender"] - fl
        v["HX3"] = {"status": "SUPPORTED" if margin >= FLOOR_MARGIN else "REFUTED", "probe": v["cells"]["het V=128"]["sender"], "floor": fl, "margin": margin}
    e_h, e_l = v["cells"]["het V=2048"]["eta"], v["cells"]["lum-lum V=2048"]["eta"]
    v["HX4"] = inc("needs V = 2048 words in the heterogeneous and the luminance-luminance cells") if e_h is None or e_l is None else \
        {"status": "SUPPORTED" if e_h > e_l else "REFUTED", "eta_het": e_h, "eta_lumlum": e_l}
    claims = []
    if v["HX1"]["status"] == "SUPPORTED":
        claims.append("when the two parties share no colour by construction, a one-word channel costs at most half of what it costs under crop-only RGB training")
    if v["HX2"]["status"] == "SUPPORTED":
        claims.append("views chosen to share only structure raise the class share of the word above the augmentation-defined value")
    if v["HX3"]["status"] == "SUPPORTED":
        claims.append("the heterogeneous narrow channel does not collapse below the untrained backbone")
    if v["HX4"]["status"] == "SUPPORTED":
        claims.append("splitting the modality, not just removing colour, raises the class share of the word")
    v["may_claim"] = claims
    v["never_claim"] = ["anything about other modalities (one heterogeneous pair on 32 x 32 images)", "a new principle (CMC, Tian et al. 2019, splits luminance and colour with a continuous loss; InfoMin)"]
    return v


def report(v):
    L = ["BLOCK X OF THE PRE-REGISTRATION (heterogeneous parties: luminance Sender, colour-difference Receiver), applied mechanically", ""]
    for k, title in (("HX1", "compression gap of the Sender <= %.1f points (half of the RGB crop-only %.1f)" % (GAP_FRAC * RGB_GAP, RGB_GAP)), ("HX2", "eta(het V=128) > %.3f" % ETA_FULL),
                     ("HX3", "Sender probe at het V=128 >= floor + %.0f" % FLOOR_MARGIN), ("HX4", "eta(het V=2048) > eta(lum-lum V=2048)")):
        d = v[k]
        extra = "  ".join("%s %s" % (kk, ("%.3f" % vv) if isinstance(vv, float) else vv) for kk, vv in d.items() if kk not in ("status", "why"))
        L.append("%s  %s: %s%s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else "", ("  [" + extra + "]") if extra else ""))
    L.append("")
    L.append("Cells (Sender = luminance backbone on luminance inputs; Receiver = its own input type; probes in %, seed means):")
    for lab, c in v["cells"].items():
        f = lambda y, fm: "  -  " if y is None else fm % y
        L.append("  %-20s n=%d  Sender %s  Receiver %s  H %s  I(word;class) %s  eta %s" % (lab, c["n"], f(c["sender"], "%5.1f"), f(c["receiver"], "%5.1f"), f(c["H"], "%5.2f"), f(c["I"], "%5.3f"), f(c["eta"], "%.3f")))
    L.append("  untrained backbones: " + "  ".join("%s (n=%d): Sender %s Receiver %s" % (k, d["n"], "-" if d["sender"] is None else "%.1f" % d["sender"], "-" if d["receiver"] is None else "%.1f" % d["receiver"]) for k, d in v["floors"].items()))
    L.append("  context, homogeneous RGB crop-only: continuous 61.0, V = 2048 41.8, V = 128 37.5, 128 bits 58.4; eta 0.058 (V = 128), 0.082 (V = 2048); full augmentation eta 0.183")
    L.append("")
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block X beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "het_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
