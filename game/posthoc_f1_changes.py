"""POST HOC (written 2026-11-22 AFTER the verdict of block F1 was known; no registered rule is changed by anything here).

    python posthoc_f1_changes.py > runs_core/posthoc_f1_changes.txt

Why.  Block F1 refuted its three rules (F1a: the interaction falls with capacity; F1b: the colour group is gained only by wide channels; F1c: rho(7 bits) < rho(128 bits)) and I first read that as 'the capacity-
dependent selection of the game does not carry over to the quantised SimCLR'.  That reading was too strong: the registered summaries are rho (a rank statistic over nine attributes that is dominated by the order
among small negative changes) and the mean change of a 'colour group' of six attributes that INCLUDES saturation, whose large gain hides what happens to the other five.  This file prints the nine changes
themselves (backbone probe bits, crop-only minus full, seed means), and the means over four groups: saturation (the one winner of the narrow channels), the five other colour attributes (mean_r, mean_g, mean_b,
brightness, contrast), the three layout attributes (edges, top_minus_bottom, left_minus_right) and all eight attributes other than saturation, with the standard deviation over seeds of the paired per-seed
changes (crop-only seed s minus full seed s), for the quantised SimCLR of block F1 (7, 32, 128 bits and continuous; temperature 0.5; three seeds) and for the game's channels of block BC5 (five seeds).
The groups are chosen after looking at the data and are therefore exploratory.
"""
import os

import numpy as np

import bc_gate as B
import f1_gate as G
from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
IDX = {a: i for i, a in enumerate(G.ATTRS)}
GROUPS = {"saturation": ["saturation"], "5 other colour": ["mean_r", "mean_g", "mean_b", "brightness", "contrast"], "layout 3": ["edges", "top_minus_bottom", "left_minus_right"],
          "8 non-saturation": [a for a in G.ATTRS if a != "saturation"]}


def paired(full, crop):
    return [np.asarray(c) - np.asarray(f) for f, c in zip(full, crop)]


def group_stats(per):
    out = {}
    for g, names in GROUPS.items():
        v = np.array([float(np.mean([d[IDX[a]] for a in names])) for d in per])
        out[g] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"))
    return out


def main():
    root = HERE
    sv = jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    dS = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in G.ATTRS])
    rows = []
    for ch in ("7 bits", "32 bits", "128 bits", "continuous"):
        full = [G.bits(root, G.name(ch, "full", s)) for s in G.SEEDS]
        crop = [G.bits(root, G.name(ch, "crop", s)) for s in G.SEEDS]
        if any(x is None for x in full + crop):
            continue
        rows.append(("SimCLR " + ch + " (T 0.5, n=3)", paired(full, crop)))
    for lab, (fp, cp, nf, nc) in B.CHANNELS5.items():
        full, crop = B.bits(root, fp, nf), B.bits(root, cp, nc)
        if len(full) == nf and len(crop) == nc:
            rows.append(("game " + lab + " (n=5)", paired(full, crop)))
    print("change of the backbone's probe bits under crop-only (crop-only minus full), seed means; model-free change of shared bits in the first row")
    print("%-30s" % "", " ".join("%8s" % a[:8] for a in G.ATTRS))
    print("%-30s" % "model-free change", " ".join("%+8.2f" % x for x in dS))
    for lab, per in rows:
        print("%-30s" % lab, " ".join("%+8.2f" % x for x in np.mean(per, axis=0)))
    print("\nmeans over groups of attributes (mean over seeds, sd over the paired per-seed changes)")
    print("%-30s" % "", " ".join("%-18s" % g for g in GROUPS))
    for lab, per in rows:
        st = group_stats(per)
        print("%-30s" % lab, " ".join("%+.2f (sd %.2f)     " % st[g] for g in GROUPS))
    print("\nreading: see report/REPORT_NOTES.md, 'Outcome of block F1' (post hoc paragraph).  The registered statistics are in runs_core/f1_report.txt and are not changed.")


if __name__ == "__main__":
    main()
