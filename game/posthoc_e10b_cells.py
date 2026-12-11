"""POST HOC (written 2026-11-27 after the E10b gate had been applied, recomputed and read):  python posthoc_e10b_cells.py > runs_core/posthoc_e10b_cells.txt

Two readings that the registered rules do not give.  (1) Per run: the exact class share of the word against g of the symbols that the run uses (as in E10b-9), with the colour share, the premise of g; how many runs
of a cell lie above g.  (2) E10b-9 split by whether the run uses at least as many symbols as the competitor factors have states (S_c = 8 in d0, 72 in d4): below S_c no code keeps the competitors, and g = 0 is a
convention there, so those runs make the registered mean smaller without testing the formula.  Nothing here changes a verdict.
"""
import glob
import json
import os

import numpy as np

from synth10b_gate import SC, exact_share
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    runs = []
    for p in sorted(glob.glob(os.path.join(HERE, "runs_synth", "syn10b_*", "codes.npy"))):
        d = os.path.dirname(p)
        _, w, V, arm, s = os.path.basename(d).split("_")
        c = np.load(p).astype(np.int64)
        k = int(np.unique(c).size)
        r = json.load(open(os.path.join(d, "eval.json")))
        runs.append(dict(w=w, V=int(V[1:]), arm=arm, s=int(s[1:]), k=k, share=exact_share(c, "shape"), mi_frac=r["word"]["mi_frac"]["shape"], g=ceiling_share(k, SC[w]),
                         colour=exact_share(c, "colour"), pos=exact_share(c, "pos")))
    print("POST HOC (after block E10b): per run, the exact class share of the word against g(k) of the symbols it uses; colour = the colour share, the premise of g (1 = kept exactly)\n")
    cells = {}
    for x in runs:
        cells.setdefault((x["w"], x["arm"], x["V"]), []).append(x)
    for key in sorted(cells):
        v = cells[key]
        print("  %-3s %s V=%-4d n=%d  above g(k): %d  mean(share - g(k)) %+.3f  mean|share - g(k)| %.3f  colour %.3f (min %.3f)  pos %.3f  seeds share-g: %s" % (
            key[0], key[1], key[2], len(v), sum(x["share"] > x["g"] + 1e-9 for x in v), np.mean([x["share"] - x["g"] for x in v]), np.mean([abs(x["share"] - x["g"]) for x in v]),
            np.mean([x["colour"] for x in v]), min(x["colour"] for x in v), np.mean([x["pos"] for x in v]), " ".join("%+.3f" % (x["share"] - x["g"]) for x in v)))
    d4 = [x for x in runs if x["w"] == "d4"]
    print("\n  E10b-9 (registered: all d4 runs) split by the symbols used")
    for lab, sel in (("all d4 runs", d4), ("d4, k >= 72", [x for x in d4 if x["k"] >= SC["d4"]]), ("d4, k < 72 (g = 0 by convention)", [x for x in d4 if x["k"] < SC["d4"]]),
                     ("d4, arms R and P", [x for x in d4 if x["arm"] != "B"]), ("d4, arm B", [x for x in d4 if x["arm"] == "B"])):
        e = np.array([abs(x["share"] - x["g"]) for x in sel])
        print("    %-34s n=%2d  mean |share - g(k)| %.3f  max %.3f" % (lab, len(e), e.mean() if len(e) else float("nan"), e.max() if len(e) else float("nan")))
    hi = [x for x in d4 if x["k"] >= SC["d4"]]
    a = np.array([(x["share"], x["g"]) for x in hi])
    print("    correlation of share with g(k) over the %d d4 runs with k >= 72: %.3f" % (len(hi), np.corrcoef(a[:, 0], a[:, 1])[0, 1]))
    mf = np.array([x["share"] - x["mi_frac"] for x in runs])
    print("  exact share minus mi_frac over the %d runs: mean %+.4f, largest |difference| %.4f" % (len(runs), mf.mean(), np.abs(mf).max()))


if __name__ == "__main__":
    main()
