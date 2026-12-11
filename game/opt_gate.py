"""Block OPT of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block OPT"), applied mechanically.

    python opt_gate.py [--root DIR] > runs_core/opt_report.txt          # also writes runs_core/opt_verdict.json

Optimisation diagnostics and early/late retention on CIFAR-10: 200-epoch runs (twice the main sweep) of the continuous message and of one word V = 128 (hard recipe), full and crop-only augmentation, seeds 0 and 1
(runs opt_<channel>_<aug>_s<seed>), with gradient statistics (gradlog.csv) and checkpoints at epochs 20, 50, 100, 200 whose backbones are probed (runs_core/<run>_e<epoch>/backbone_probes.json: six colour
attributes and three layout attributes, linear-probe bits).  The 100-epoch references are the existing runs cont, V128, crop_cont, crop_V128 (seeds 0, 1).
  OPT1  doubling the training does not remove the interaction: I200 = [p(V128, full) - p(V128, crop)] - [p(cont, full) - p(cont, crop)] at 200 epochs, seed means over the two seeds, is >= 6.0 points and positive in
        both seeds.  (I100 on the same seeds is reported.)
  OPT2  the hard channel's successive gradients agree less: the mean cosine between the Sender-backbone gradients of successive steps over epochs 181-200 is lower for V = 128 than for the continuous channel in at
        least 3 of the 4 (augmentation, seed) pairs.
  OPT3  erasure over training: behind the hard channel under crop-only augmentation the colour group's backbone probe bits fall between epoch 20 and epoch 200 by at least 0.15 bit in both seeds, while behind the
        continuous channel under crop-only augmentation they do not fall by more than 0.05 bit in either seed.   (colour group = mean_r, mean_g, mean_b, brightness, contrast, saturation)
  OPT4  (descriptive, no prediction) the trajectories of the class probe, the colour group and the layout group at epochs 20, 50, 100, 200 for every arm, the gradient statistics of the relaxed arm, and the
        200-epoch probe gain over 100 epochs for each channel.
A rule with a missing run is INCOMPLETE.
"""
import argparse
import csv
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
COLOUR = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
LAYOUT = ["edges", "top_minus_bottom", "left_minus_right"]
SEEDS, EPOCHS = (0, 1), (20, 50, 100, 200)
REF = {("cont", "full"): "cont", ("V128", "full"): "V128", ("cont", "crop"): "crop_cont", ("V128", "crop"): "crop_V128"}


def probe(root, name):
    r = jload(os.path.join(root, "runs", name, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def gradlog(root, name):
    p = os.path.join(root, "runs", name, "gradlog.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    return rows


def late_cos(rows, key="sender_cos", lo=180, hi=200):
    vals = [float(r[key]) for r in rows if lo <= int(r["epoch"]) < hi]
    return float(np.mean(vals)) if vals else None


def group_bits(root, name, epoch, attrs):
    b = jload(os.path.join(root, "runs_core", "%s_e%d" % (name, epoch), "backbone_probes.json"))
    return None if b is None else float(np.mean([b["attr"][a]["bits"] for a in attrs])), (None if b is None else b["class"]["acc"] * 100.0)


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def decide(root):
    v = {}
    p200 = {(ch, aug, s): probe(root, "opt_%s_%s_s%d" % (ch, aug, s)) for ch in ("cont", "V128") for aug in ("full", "crop") for s in SEEDS}
    p100 = {(ch, aug, s): probe(root, "%s_s%d" % (REF[(ch, aug)], s)) for ch in ("cont", "V128") for aug in ("full", "crop") for s in SEEDS}
    v["probe_200"] = {"%s %s s%d" % k: x for k, x in p200.items()}
    v["probe_100_reference"] = {"%s %s s%d" % k: x for k, x in p100.items()}
    # OPT1
    if all(x is not None for x in p200.values()):
        I200 = [(p200[("V128", "full", s)] - p200[("V128", "crop", s)]) - (p200[("cont", "full", s)] - p200[("cont", "crop", s)]) for s in SEEDS]
        I100 = [(p100[("V128", "full", s)] - p100[("V128", "crop", s)]) - (p100[("cont", "full", s)] - p100[("cont", "crop", s)]) for s in SEEDS] if all(x is not None for x in p100.values()) else None
        ok = float(np.mean(I200)) >= 6.0 and all(i > 0 for i in I200)
        v["OPT1"] = {"status": "SUPPORTED" if ok else "REFUTED", "I200": I200, "mean_I200": float(np.mean(I200)), "I100_same_seeds": I100}
    else:
        v["OPT1"] = inc("200-epoch runs incomplete")
    # OPT2
    cos = {}
    for ch in ("cont", "V128"):
        for aug in ("full", "crop"):
            for s in SEEDS:
                rows = gradlog(root, "opt_%s_%s_s%d" % (ch, aug, s))
                cos[(ch, aug, s)] = None if rows is None else late_cos(rows)
    if all(x is not None for x in cos.values()):
        lower = sum(cos[("V128", aug, s)] < cos[("cont", aug, s)] for aug in ("full", "crop") for s in SEEDS)
        v["OPT2"] = {"status": "SUPPORTED" if lower >= 3 else "REFUTED", "pairs_with_lower_hard_cosine": lower, "late_cosine": {"%s %s s%d" % k: x for k, x in cos.items()}}
    else:
        v["OPT2"] = inc("gradient logs incomplete")
    # OPT3 and OPT4
    traj = {}
    for ch in ("cont", "V128"):
        for aug in ("full", "crop"):
            for s in SEEDS:
                n = "opt_%s_%s_s%d" % (ch, aug, s)
                traj[(ch, aug, s)] = {e: (group_bits(root, n, e, COLOUR), group_bits(root, n, e, LAYOUT)) for e in EPOCHS}
    have = all(traj[k][e][0][0] is not None for k in traj for e in (20, 200))
    if have:
        d_hard = [traj[("V128", "crop", s)][200][0][0] - traj[("V128", "crop", s)][20][0][0] for s in SEEDS]
        d_cont = [traj[("cont", "crop", s)][200][0][0] - traj[("cont", "crop", s)][20][0][0] for s in SEEDS]
        ok = all(x <= -0.15 for x in d_hard) and all(x >= -0.05 for x in d_cont)
        v["OPT3"] = {"status": "SUPPORTED" if ok else "REFUTED", "colour_group_change_20_to_200_hard_crop": d_hard, "colour_group_change_20_to_200_cont_crop": d_cont}
    else:
        v["OPT3"] = inc("checkpoint probes incomplete")
    v["OPT4"] = {"status": "DESCRIPTIVE", "trajectories": {"%s %s s%d" % k: {str(e): {"colour_group_bits": traj[k][e][0][0], "class_probe": traj[k][e][0][1], "layout_group_bits": traj[k][e][1][0]} for e in EPOCHS} for k in traj}}
    rel = [gradlog(root, "opt_V128relaxed_full_s%d" % s) for s in SEEDS]
    v["OPT4"]["relaxed_late_cosine"] = [late_cos(r) if r else None for r in rel]
    v["may_claim"], v["never_claim"] = [], ["that optimisation explains or does not explain the gap beyond 200 epochs", "gradient cosines as a causal account of the gap", "two seeds are not an interval"]
    if v["OPT1"]["status"] == "SUPPORTED":
        v["may_claim"].append("twice the training does not close the gap between the narrow and the continuous channel under crop-only augmentation")
    if v["OPT1"]["status"] == "REFUTED":
        v["may_claim"].append("part of the 100-epoch gap is an optimisation-time effect (outcome C in part)")
    if v["OPT3"]["status"] == "SUPPORTED":
        v["may_claim"].append("a narrow channel erases colour information from its backbone over training, a continuous one does not")
    return v


def report(v):
    L = ["BLOCK OPT OF THE PRE-REGISTRATION (optimisation diagnostics and early/late retention), applied mechanically", ""]
    for k, t in (("OPT1", "the interaction survives 200 epochs"), ("OPT2", "the hard channel's successive gradients agree less"), ("OPT3", "erasure of the colour group over training"), ("OPT4", "trajectories (descriptive)")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a not in ("status", "trajectories")}, default=float)[:420]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "opt_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("OPT1", "OPT2", "OPT3")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()
