"""Block LG, the descriptive part (LG-D of the pre-registration).  Written before the first LG run.

    python lg_describe.py [--root DIR] > runs_core/lg_describe.txt

Per arm, means over its seeds: (a) every snapshot: symbols used, the code's excess information about the class and about saturation and blue, the probe, agreement of the augmented views (of the policy that
trained the snapshot) with the reference symbol and between two views (the augmentation's variability of the code, to be set beside the change between snapshots), and every snapshot against the final one
(ARI, matched agreement, CKA, 10-neighbour overlap, same-granularity k-means with its retest); (b) the pairs of lg_pairs.py (consecutive epochs, around the switch, mid-training, the end); (c) the between-seed
floors of the final checkpoints; (d) block ST's frozen reading of which settles first, at epochs 25, 50, 75 and 98, for the constant policies; (e) per seed, the probe at 50 and at the end against the untrained
backbones.
"""
import argparse
import json
import os

import numpy as np

import lg_gate as G
from posthoc_st_summary import per_arm_progress, verdict_at

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [(a, G.SEEDS_C) for a in ("FFr", "CCr", "FCr", "CFr")] + [(a, G.SEEDS_K) for a in ("FF", "CC", "full_b0.3")]
SNAPS = G.EPOCHS


def policy_at(arm, e):
    first = {"FFr": "full", "CCr": "crop", "FCr": "full", "CFr": "crop", "FF": "full", "CC": "crop", "full_b0.3": "full"}[arm]
    second = {"FFr": "full", "CCr": "crop", "FCr": "crop", "CFr": "full", "FF": "full", "CC": "crop", "full_b0.3": "full"}[arm]
    return first if (e != "final" and int(e) <= 50) else second


def mean(v):
    v = [x for x in v if x is not None]
    return None if not v else float(np.mean(v))


def fmt(x, p="%.3f"):
    return "-" if x is None else p % x


def load(root, arm, seeds):
    R, P = [], []
    for s in seeds:
        run = G.name(arm, s)
        a = G.jload(os.path.join(root, "runs_core", "stability", run + ".json"))
        p = G.jload(os.path.join(root, "runs_core", "stability", "lg_pairs_%s.json" % run))
        if a is None or p is None:
            return None, None
        R.append(a)
        P.append(p)
    return R, P


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    root = p.parse_args().root
    floor_probe = [G.final_probe(root, "floor_s%d" % s) for s in range(5)]
    for arm, seeds in ARMS:
        R, P = load(root, arm, seeds)
        if R is None:
            print("%s: runs missing" % arm)
            continue
        print("\n=== %s (seeds %s)" % (arm, ",".join(map(str, seeds))))
        print("  snap  used  I_class I_sat I_blue  probe | view_ref view_ari | vs final: ARI  matched   CKA   kNN  kmARI (retest)")
        for e in SNAPS:
            if any(e not in r["per_checkpoint"] for r in R):
                continue
            ck = [r["per_checkpoint"][e] for r in R]
            pol = policy_at(arm, e)
            ref = [r["to_reference"].get(e) for r in R]
            ref = None if any(x is None for x in ref) else ref
            row = (e, fmt(mean([c["used"] for c in ck]), "%.1f"), fmt(mean([c["excess_mi_bits"]["class"] for c in ck])), fmt(mean([c["excess_mi_bits"]["saturation"] for c in ck])),
                   fmt(mean([c["excess_mi_bits"]["mean_b"] for c in ck])), fmt(mean([100 * c["probe"]["linear_acc"] for c in ck]), "%.2f"),
                   fmt(mean([c["augmentation"][pol]["agree_with_reference"] for c in ck])), fmt(mean([c["augmentation"][pol]["view_ari"] for c in ck])))
            cmpv = ["-"] * 5 + ["-"] if ref is None else [fmt(mean([x[k] for x in ref])) for k in ("ari", "matched_agreement", "cka", "knn10_overlap", "kmeans_ari", "kmeans_retest_ari")]
            print("  %-5s %5s %7s %5s %6s %6s | %8s %8s | %13s %8s %5s %5s %6s (%s)" % (row + tuple(cmpv)))
        print("  pairs of snapshots:      ARI  matched literal recvARI   CKA   (ARI per seed)")
        for key in P[0]:
            v = {k: mean([q[key][k] for q in P]) for k in ("ari", "matched", "literal", "receiver_ari", "cka")}
            print("    %-10s %10.3f %8.3f %7.3f %7.3f %5.3f   %s" % (key, v["ari"], v["matched"], v["literal"], v["receiver_ari"], v["cka"], " ".join("%.3f" % q[key]["ari"] for q in P)))
        fl = G.jload(os.path.join(root, "runs_core", "stability", "floors_lg_%s.json" % arm))
        flo = None if fl is None else {k: mean([x.get(k) for x in fl["pairs"]]) for k in ("ari", "vi_bits", "matched_agreement", "literal_agreement", "receiver_ari", "cka", "knn10_overlap", "kmeans_ari", "kmeans_retest_ari")}
        if flo is not None:
            print("  between-seed floor (final): ARI %s matched %s literal %s recvARI %s CKA %s kNN %s kmARI %s" % tuple(fmt(flo[k]) for k in ("ari", "matched_agreement", "literal_agreement", "receiver_ari", "cka", "knn10_overlap", "kmeans_ari")))
        if flo is not None and arm in ("FFr", "CCr", "FF", "CC", "full_b0.3") and all("0" in r["to_reference"] for r in R):
            for t in ("25", "50", "75", "98"):
                pg = per_arm_progress(R, flo, t)
                print("  ordering at epoch %-3s: %s  (per seed: %s)" % (t, verdict_at(pg), ", ".join(verdict_at(per_arm_progress(R, flo, t, i)) for i in range(len(R)))))
        print("  probe at 50 and final per seed: " + "  ".join("%.2f->%.2f" % (100 * r["per_checkpoint"]["50"]["probe"]["linear_acc"], G.final_probe(root, G.name(arm, s))) for r, s in zip(R, seeds)
              ) + "   (untrained %s)" % fmt(mean(floor_probe), "%.2f"))


if __name__ == "__main__":
    main()
