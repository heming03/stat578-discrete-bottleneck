"""Post hoc (exploratory, 2026-11-22): the analogue of the first gate's channel-by-augmentation interaction in the synthetic world of block E1, at every vocabulary size.

    python synth_interaction_by_v.py [--root DIR]     ->  prints the table and writes runs_core/synth_interaction_by_v.txt

Outcome: the linear-probe bits of the class factor (shape) in the frozen SENDER backbone, from runs_synth/syn_{cu,cs}_V<V>_s<seed>/eval.json (five seeds per cell, colour unshared = CU, colour shared = CS; the
analogue of full and crop-only augmentation) and from the continuous channel syn_{cu,cs}_cont_s<seed>.  For each V:  drop_V = bits(CU, V) - bits(CS, V),  drop_cont likewise, and the interaction
D(V) = drop_V - drop_cont  (positive: the one-word channel loses MORE of the class factor than the continuous channel when the colour becomes shared, as in CIFAR-10, where the interaction at V = 128 is +12.8
points); seeds pair cells by index only, the interval is the 95% t interval over the five per-seed differences (4 degrees of freedom).  Block E1's registered rule SE5 is the same quantity at V = 64 (refuted,
mean -0.59).  Nothing here is a registered test: it is the whole V profile of a rule that was refuted at one V.
"""
import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VS = (4, 8, 16, 32, 64, 128, 256)
T975_DF4 = 2.776
FACTORS = ("shape", "colour", "pos", "scale", "bg")


def load(root, prefix, factor, seeds=range(5)):
    out = []
    for s in seeds:
        try:
            out.append(json.load(open(os.path.join(root, "runs_synth", "%s_s%d" % (prefix, s), "eval.json")))["sender"][factor]["bits"])
        except (OSError, ValueError, KeyError):
            return None
    return np.array(out)


def interval(x):
    m, sd, n = float(np.mean(x)), float(np.std(x, ddof=1)), len(x)
    h = T975_DF4 * sd / math.sqrt(n)
    return m, m - h, m + h


def table(root, factor="shape"):
    cu_c, cs_c = load(root, "syn_cu_cont", factor), load(root, "syn_cs_cont", factor)
    if cu_c is None or cs_c is None:
        return None
    drop_c = cu_c - cs_c
    rows = []
    for V in VS:
        cu, cs = load(root, "syn_cu_V%d" % V, factor), load(root, "syn_cs_V%d" % V, factor)
        if cu is None or cs is None:
            continue
        m, lo, hi = interval((cu - cs) - drop_c)
        rows.append({"V": V, "bits_CU": float(cu.mean()), "bits_CS": float(cs.mean()), "drop": float((cu - cs).mean()), "D": m, "lo": lo, "hi": hi})
    return {"factor": factor, "continuous": {"bits_CU": float(cu_c.mean()), "bits_CS": float(cs_c.mean()), "drop": float(drop_c.mean())}, "rows": rows}


def report(t):
    L = ["Post hoc (exploratory): interaction on the Sender's %s bits between the colour condition and the channel, block E1 data (5 seeds per cell)" % t["factor"],
         "continuous channel: bits CU %.2f, CS %.2f, drop %.2f" % (t["continuous"]["bits_CU"], t["continuous"]["bits_CS"], t["continuous"]["drop"]),
         "   V   bits CU   bits CS    drop     D = drop_V - drop_cont   95% t interval"]
    for r in t["rows"]:
        L.append("%4d   %7.2f   %7.2f   %6.2f   %+10.2f             [%+.2f, %+.2f]" % (r["V"], r["bits_CU"], r["bits_CS"], r["drop"], r["D"], r["lo"], r["hi"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    a = p.parse_args()
    t = table(a.root)
    if t is None:
        print("runs_synth/syn_*_cont_s*/eval.json missing")
        return
    text = report(t)
    print(text)
    out = os.path.join(a.root, "runs_core", "synth_interaction_by_v.txt")
    if os.path.isdir(os.path.dirname(out)):
        open(out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
