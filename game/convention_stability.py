"""Do independently trained Senders converge on the same words (conventions) and on the same features?   python convention_stability.py

Reads runs_core/<run>/attributes_feats.pt (5,000 test images: Sender features, word, label) written by attributes.py.  For every cell with two or
more seeds, over all pairs of seeds: adjusted Rand index of the two partitions of the images into words (invariant to the names of the words),
normalised mutual information of the two words, and linear CKA of the two Sender feature matrices.  Means and ranges only (the pairs share seeds,
so no interval).  Exploratory; the direction predicted before the computation is in report/REPORT_NOTES.md (block E, side question).
"""
import itertools
import json
import os

import numpy as np
import torch

import attr_lib as A

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "runs_core")
CELLS = [("full continuous", "cont", ""), ("crop continuous", "cont", "crop_"), ("full V=4", "V4", ""), ("crop V=4", "V4", "crop_"),
         ("full V=128", "V128", ""), ("crop V=128", "V128", "crop_"), ("full V=2048", "V2048", ""), ("crop V=2048", "V2048", "crop_"),
         ("full 7 bits", "sigk7", ""), ("crop 7 bits", "sigk7", "crop_")]


def nmi(a, b):
    """normalised mutual information (arithmetic mean normalisation) of two integer labelings."""
    a, b = np.asarray(a), np.asarray(b)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    joint = np.zeros((len(ua), len(ub)))
    np.add.at(joint, (ia, ib), 1)
    p = joint / joint.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum()
    ha, hb = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(), -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / ((ha + hb) / 2)) if ha + hb > 0 else float("nan")


def main():
    out = {}
    print("%-16s %5s | %-26s | %-26s | %-26s" % ("cell", "pairs", "ARI of the words mean [min,max]", "NMI of the words mean [min,max]", "CKA of Sender features mean [min,max]"))
    for label, base, pre in CELLS:
        feats = []
        for s in range(5):
            p = os.path.join(CORE, "%s%s_s%d" % (pre, base, s), "attributes_feats.pt")
            if os.path.exists(p):
                feats.append(torch.load(p, map_location="cpu", weights_only=False))
        if len(feats) < 2:
            continue
        ari_l, nmi_l, cka_l = [], [], []
        for i, j in itertools.combinations(range(len(feats)), 2):
            if "sym" in feats[i] and "sym" in feats[j]:
                a, b = feats[i]["sym"].long().numpy(), feats[j]["sym"].long().numpy()
                ari_l.append(float(A.ari(torch.as_tensor(a), torch.as_tensor(b), int(a.max()) + 1, int(b.max()) + 1)))
                nmi_l.append(nmi(a, b))
            cka_l.append(float(A.linear_cka(feats[i]["sender"].float(), feats[j]["sender"].float())))
        fmt = lambda v: "%.3f [%.3f, %.3f]" % (np.mean(v), np.min(v), np.max(v)) if v else "(no words)"
        print("%-16s %5d | %-26s | %-26s | %-26s" % (label, len(cka_l), fmt(ari_l), fmt(nmi_l), fmt(cka_l)))
        out[label] = {"pairs": len(cka_l), "ari": ari_l, "nmi": nmi_l, "cka": cka_l}
    json.dump(out, open(os.path.join(CORE, "convention_stability.json"), "w"), indent=1)
    print("wrote runs_core/convention_stability.json")


if __name__ == "__main__":
    main()
