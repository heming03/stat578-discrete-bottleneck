"""Block B of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block B"), applied mechanically.

    python bp_gate.py [--root DIR] > runs_core/bp_report.txt        # also writes runs_core/bp_verdict.json

Reads runs_core/<run>/backbone_probes.json (backbone_probes.py) and, for the words, word_info in runs_core/<run>/attributes.json.  Cells: V128 and cont under full
(seeds 0-4), crop-only (0-4) and colour-only (0-1) augmentation.  Colour attributes: mean_r, mean_g, mean_b, brightness, contrast, saturation; layout attributes:
top_minus_bottom, left_minus_right, edges.
  BP1  colour bits of the backbone higher under crop-only than under full, for V128 and cont.
  BP2  layout bits of the backbone higher under colour-only than under full, for V128 and cont.
  BP3  V128: (a) backbone bits > word bits for each of the nine attributes in each policy; (b) the six colour attributes: full -> crop-only change positive for the backbone
       and negative for the word.
  BP4  per-class accuracy lost against full augmentation under crop-only is smaller on {airplane, ship, frog} than on {bird, cat, deer, dog, horse}, for V128 and cont.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
COLOUR = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
LAYOUT = ["top_minus_bottom", "left_minus_right", "edges"]
ATTRS = COLOUR + ["edges", "top_minus_bottom", "left_minus_right"]
CLASS_COLOUR, CLASS_SHAPE = [0, 8, 6], [2, 3, 4, 5, 7]
CELLS = {("V128", "full"): ["V128_s%d" % s for s in range(5)], ("V128", "crop"): ["crop_V128_s%d" % s for s in range(5)], ("V128", "color"): ["color_V128_s%d" % s for s in range(2)],
         ("cont", "full"): ["cont_s%d" % s for s in range(5)], ("cont", "crop"): ["crop_cont_s%d" % s for s in range(5)], ("cont", "color"): ["color_cont_s%d" % s for s in range(2)]}


def load(root):
    out = {}
    for key, names in CELLS.items():
        bp, wd = [], []
        for n in names:
            b = jload(os.path.join(root, "runs_core", n, "backbone_probes.json"))
            a = jload(os.path.join(root, "runs_core", n, "attributes.json"))
            if b:
                bp.append(b)
                wd.append(a.get("word_info") if a else None)
        out[key] = {"bp": bp, "words": [w for w in wd if w]}
    return out


def mean_attr(cell, attrs):
    return float(np.mean([[b["attr"][a]["bits"] for a in attrs] for b in cell["bp"]]))


def mean_word(cell, attrs):
    return float(np.mean([[w[a] for a in attrs] for w in cell["words"]])) if cell["words"] else None


def decide(root):
    d = load(root)
    need = {("V128", "full"): 5, ("V128", "crop"): 5, ("V128", "color"): 2, ("cont", "full"): 5, ("cont", "crop"): 5, ("cont", "color"): 2}
    short = [k for k, n in need.items() if len(d[k]["bp"]) < n]
    v = {"n_runs": {"%s %s" % k: len(c["bp"]) for k, c in d.items()}}
    if short:
        for k in ("BP1", "BP2", "BP3", "BP4"):
            v[k] = {"status": "INCOMPLETE", "why": "too few probed runs: %s" % ", ".join("%s %s (%d of %d)" % (c, a, len(d[(c, a)]["bp"]), need[(c, a)]) for c, a in short)}
        v["may_claim"], v["never_claim"] = [], []
        return v
    cm = lambda chan, pol, attrs: mean_attr(d[(chan, pol)], attrs)
    v["table"] = {"%s %s" % k: {a: float(np.mean([b["attr"][a]["bits"] for b in c["bp"]])) for a in ATTRS} for k, c in d.items()}
    v["words"] = {"%s %s" % k: ({a: float(np.mean([w[a] for w in c["words"]])) for a in ATTRS} if c["words"] else None) for k, c in d.items() if k[0] == "V128"}
    r1 = {chan: (cm(chan, "crop", COLOUR), cm(chan, "full", COLOUR)) for chan in ("V128", "cont")}
    v["BP1"] = {"status": "SUPPORTED" if all(a > b for a, b in r1.values()) else "REFUTED", "colour_bits_crop_vs_full": r1}
    r2 = {chan: (cm(chan, "color", LAYOUT), cm(chan, "full", LAYOUT)) for chan in ("V128", "cont")}
    v["BP2"] = {"status": "SUPPORTED" if all(a > b for a, b in r2.values()) else "REFUTED", "layout_bits_colour_only_vs_full": r2}
    if any(not d[("V128", p)]["words"] for p in ("full", "crop", "color")):
        v["BP3"] = {"status": "INCOMPLETE", "why": "word information (attributes.json) missing for some V128 cell"}
    else:
        wins, total = 0, 0
        for pol in ("full", "crop", "color"):
            for a in ATTRS:
                total += 1
                wins += float(np.mean([b["attr"][a]["bits"] for b in d[("V128", pol)]["bp"]])) > float(np.mean([w[a] for w in d[("V128", pol)]["words"]]))
        bb = cm("V128", "crop", COLOUR) - cm("V128", "full", COLOUR)
        ww = mean_word(d[("V128", "crop")], COLOUR) - mean_word(d[("V128", "full")], COLOUR)
        v["BP3"] = {"status": "SUPPORTED" if wins == total and bb > 0 and ww < 0 else "REFUTED", "backbone_exceeds_word": [wins, total], "colour_change_backbone": bb, "colour_change_word": ww}
    out = {}
    for chan in ("V128", "cont"):
        full = np.mean([b["class"]["per_class_acc"] for b in d[(chan, "full")]["bp"]], axis=0)
        crop = np.mean([b["class"]["per_class_acc"] for b in d[(chan, "crop")]["bp"]], axis=0)
        loss = full - crop
        out[chan] = {"loss_colour_classes": float(loss[CLASS_COLOUR].mean()), "loss_shape_classes": float(loss[CLASS_SHAPE].mean()), "loss_by_class": loss.tolist()}
    v["BP4"] = {"status": "SUPPORTED" if all(x["loss_colour_classes"] < x["loss_shape_classes"] for x in out.values()) else "REFUTED", "channels": out}
    claims = []
    if v["BP1"]["status"] == "SUPPORTED":
        claims.append("the backbone retains more about colour attributes when colour is shared across the views (crop-only), in a narrow and in a continuous channel")
    if v["BP2"]["status"] == "SUPPORTED":
        claims.append("the backbone retains more about layout attributes when layout is shared (no crop)")
    if v["BP3"]["status"] == "SUPPORTED":
        claims.append("message and backbone diverge: the backbone keeps far more about the attributes than the word says, and under crop-only the backbone gains colour information while the word loses it")
    if v["BP4"]["status"] == "SUPPORTED":
        claims.append("under crop-only the classes with a characteristic colour lose less accuracy than the classes defined by shape")
    v["may_claim"] = claims
    v["never_claim"] = ["that more retained colour information means a better or worse representation", "that linear-probe bits are the information in the features (a variational lower bound for one probe family)", "a new principle"]
    return v


def report(v):
    L = ["BLOCK B OF THE PRE-REGISTRATION (what the frozen backbone retains about the attributes and the class), applied mechanically", "", "probed runs per cell: " + ", ".join("%s %d" % kv for kv in v["n_runs"].items()), ""]
    for k, title in (("BP1", "colour bits of the backbone higher under crop-only than full (V128 and continuous)"), ("BP2", "layout bits higher under colour-only than full"),
                     ("BP3", "message and backbone diverge (V128)"), ("BP4", "colour-characteristic classes lose less than shape-defined classes under crop-only")):
        d = v[k]
        extra = "  ".join("%s %s" % (kk, json.dumps(vv) if isinstance(vv, (list, dict)) else ("%.3f" % vv if isinstance(vv, float) else vv)) for kk, vv in d.items() if kk not in ("status", "why"))
        L.append("%s  %s: %s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else ""))
        if extra:
            L.append("      " + extra[:900])
    if "table" in v:
        L.append("")
        L.append("Backbone linear-probe bits by attribute (rows: cell; columns: " + ", ".join(a[:8] for a in ATTRS) + "):")
        for k, t in v["table"].items():
            L.append("  %-12s " % k + " ".join("%5.2f" % t[a] for a in ATTRS))
        for k, t in v.get("words", {}).items():
            if t:
                L.append("  words %-6s " % k.split()[1] + " ".join("%5.2f" % t[a] for a in ATTRS))
    L.append("")
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block B beyond the descriptive tables"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "bp_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
