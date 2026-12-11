"""POST HOC (written 2026-11-27, after the E10 gate and posthoc_e10_cells.txt had been read; this analysis led to block E10b):  python posthoc_e10_ceiling.py > runs_core/posthoc_e10_ceiling.txt

The class's share of the word, computed exactly (I(M; class) / log2 6 over the 5,184 clean states; beside it the permutation-corrected mi_frac of eval.json), against g, the largest class share of a code that keeps
the competitor factors exactly (synth10b_predictions.ceiling_share): g of the nominal V and g of the number k of symbols that the run's word uses.  All 70 runs of block E10.  No fitted parameter; the formula
was chosen after these results were seen, so nothing here confirms it.
"""
import glob
import json
import os

import numpy as np

from synth10b_gate import SC, exact_share
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cells = {}
    for p in sorted(glob.glob(os.path.join(HERE, "runs_synth", "syn10_*", "codes.npy"))):
        d = os.path.dirname(p)
        _, w, V, arm, s = os.path.basename(d).split("_")
        V = int(V[1:])
        c = np.load(p).astype(np.int64)
        k = int(np.unique(c).size)
        r = json.load(open(os.path.join(d, "eval.json")))
        cells.setdefault((w, V, arm), []).append((exact_share(c, "shape"), r["word"]["mi_frac"]["shape"], ceiling_share(V, SC[w]), ceiling_share(k, SC[w]), k,
                                                  exact_share(c, "colour"), exact_share(c, "pos")))
    print("POST HOC (after block E10): the exact class share of the word against the ceiling g of a code that keeps the competitor factors (S_c = 8 states in d0, 72 in d4)\n")
    allr = []
    for key in sorted(cells):
        v = np.array(cells[key])
        allr += [(key[0], x[0], x[3]) for x in v]
        print("  %-3s V=%-4d %s  k %6.1f  share %.3f (mi_frac %.3f)   g(V) %.3f [share - g %+.3f]   g(k used) %.3f [share - g %+.3f]   premise: colour %.2f, pos %.2f" % (
            key[0], key[1], key[2], v[:, 4].mean(), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean(), (v[:, 0] - v[:, 2]).mean(), v[:, 3].mean(), (v[:, 0] - v[:, 3]).mean(), v[:, 5].mean(), v[:, 6].mean()))
    for lab, sel in (("all runs", [x for x in allr]), ("d0", [x for x in allr if x[0] == "d0"]), ("d4", [x for x in allr if x[0] == "d4"])):
        a = np.array([(x[1], x[2]) for x in sel])
        print("  %-9s n=%d: correlation of share with g(k used) %.3f; mean |share - g(k used)| %.3f, max %.3f" % (lab, len(a), np.corrcoef(a[:, 0], a[:, 1])[0, 1], np.abs(a[:, 0] - a[:, 1]).mean(),
                                                                                                          np.abs(a[:, 0] - a[:, 1]).max()))
    mf = np.array([x[0] - x[1] for v in cells.values() for x in v])
    print("  exact share minus mi_frac over the 70 runs: mean %+.4f, largest |difference| %.4f" % (mf.mean(), np.abs(mf).max()))


if __name__ == "__main__":
    main()
