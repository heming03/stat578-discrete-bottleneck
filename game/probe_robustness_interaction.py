"""Exploratory robustness check (2026-11-22): is the channel-by-augmentation interaction of the first gate a property of the LINEAR probe?

    python probe_robustness_interaction.py [--root DIR]      ->  prints the table and writes runs_core/probe_robustness_interaction.txt

For every channel and every probe family of the frozen Sender backbone (linear = the registered readout of rule HA; MLP; k-NN on the raw features; k-NN on standardised features), the interaction is
    I_s = [p(channel, full) - p(channel, crop-only)] - [p(cont, full) - p(cont, crop-only)]      (points, per seed s)
computed from runs/<run>_s<s>/readouts.json with the same seeds on both sides.  Reported: the per-seed values, their mean and standard deviation; the registered rule (HA) concerns the linear probe at V = 128 only.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHANNELS = [("one word V=4", "V4"), ("one word V=128", "V128"), ("one word V=2048", "V2048"), ("7 bits", "sigk7"), ("128 bits", "sigk128")]


def readout(root, name):
    try:
        return json.load(open(os.path.join(root, "runs", name, "readouts.json")))["sender"]
    except (OSError, ValueError, KeyError):
        return None


def acc(sender, probe):
    if sender is None:
        return None
    if probe == "linear":
        return 100.0 * sender["linear"]["acc"]
    if probe == "mlp":
        return 100.0 * sender["mlp"]["acc"]
    if probe == "knn":
        return 100.0 * sender["knn"]
    return 100.0 * sender["knn_std"]


def table(root):
    out = {}
    for lab, base in CHANNELS:
        for probe in ("linear", "mlp", "knn", "knn_std"):
            vals = []
            for s in range(5):
                q = [acc(readout(root, n % s), probe) for n in (base + "_s%d", "crop_" + base + "_s%d", "cont_s%d", "crop_cont_s%d")]
                if None not in q:
                    vals.append((q[0] - q[1]) - (q[2] - q[3]))
            if len(vals) >= 2:
                out[(lab, probe)] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    a = ap.parse_args()
    t = table(a.root)
    L = ["Interaction I = drop(channel) - drop(continuous), drop = full minus crop-only, in points, by probe family of the frozen Sender backbone (seeds with all four runs; exploratory)",
         "%-18s %-8s %3s  %-40s %8s %6s" % ("channel", "probe", "n", "per-seed values", "mean", "sd")]
    for (lab, probe), v in t.items():
        L.append("%-18s %-8s %3d  %-40s %+8.2f %6.2f" % (lab, probe, len(v), " ".join("%+.1f" % x for x in v), np.mean(v), np.std(v, ddof=1) if len(v) > 1 else float("nan")))
    text = "\n".join(L)
    print(text)
    out = os.path.join(a.root, "runs_core", "probe_robustness_interaction.txt")
    if os.path.isdir(os.path.dirname(out)):
        open(out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
