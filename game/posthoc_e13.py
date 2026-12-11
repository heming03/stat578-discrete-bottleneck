"""POST HOC (after the E13 gate had run): where the capacity of the filled codes goes, compared with the construction behind g24.  python posthoc_e13.py > runs_core/posthoc_e13.txt

Codes are read on the 5,184 clean states (state index in mixed radix, shape slowest: shape 6, colour 8, position 9, size 3, background 4); all factors uniform and independent.  U = (class, colour, size),
the factors the E13 world copies into both views; comp = (colour, size), the 24 competitor states.  For k used symbols the following identity holds exactly (every term in bits):
  log2 k = [log2 k - H(M)]  unequal symbol use
         + [H(M) - I(M;U)]  message variation that follows position or background (not copied, or copied with errors)
         + I(M; comp)       competitor information kept
         + I(M; class)      class information
         + [I(M; class | comp) - I(M; class)]  class information readable only jointly with comp
The construction behind g24(k) (all 24 competitor states kept exactly, each split into class groups) has I(M;comp) = log2 24, no joint term, and I(M;class) = g24(k) log2 6.  Its first two terms are zero
when the class splits can be made equal (k = 48: two groups of three classes per state).  Descriptive; nothing here was registered.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(120, 125)


def entropy(*cols):
    key = np.zeros(len(cols[0]), np.int64)
    for c in cols:
        key = key * (int(c.max()) + 1) + c
    p = np.unique(key, return_counts=True)[1] / len(key)
    return float(-(p * np.log2(p)).sum())


def main():
    ix = np.arange(6 * 8 * 9 * 3 * 4)
    cls, col, size = ix // 864, (ix // 108) % 8, (ix // 4) % 3
    comp = col * 3 + size
    verdict = json.load(open(os.path.join(HERE, "runs_core", "synth13_verdict.json")))
    out = {"runs": {}, "cells": {}}
    for V in (48, 96):
        for arm in ("B", "R"):
            rows = []
            for s in SEEDS:
                name = "syn13_cs_V%d_%s_s%d" % (V, arm, s)
                m = np.unique(np.load(os.path.join(HERE, "runs_synth", name, "codes.npy")), return_inverse=True)[1].astype(np.int64)
                k, hm = int(m.max()) + 1, entropy(m)
                i_u = hm + entropy(cls, comp) - entropy(m, cls, comp)
                i_comp = hm + entropy(comp) - entropy(m, comp)
                i_c = hm + entropy(cls) - entropy(m, cls)
                i_c_comp = i_u - i_comp                                    # I(M; class | comp)
                row = {"k": k, "log2k": float(np.log2(k)), "H_M": hm, "unequal_use": float(np.log2(k) - hm), "not_copied": hm - i_u, "I_comp": i_comp, "I_class": i_c,
                       "joint": i_c_comp - i_c, "I_colour": hm + entropy(col) - entropy(m, col), "I_size": hm + entropy(size) - entropy(m, size)}
                assert abs(row["unequal_use"] + row["not_copied"] + row["I_comp"] + row["I_class"] + row["joint"] - row["log2k"]) < 1e-9
                rows.append(row)
                out["runs"][name] = row
            cell = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
            stored = verdict["E13-D"]["cells"]["V%d_%s" % (V, arm)]
            assert abs(cell["I_class"] / np.log2(6) - stored["phi_c"]) < 1e-9        # same class share as the gate
            out["cells"]["V%d_%s" % (V, arm)] = cell
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_e13.json"), "w"), indent=1)
    print("POST HOC, block E13: log2 k = unequal use + not copied + I(M;comp) + I(M;class) + joint (bits, means over 5 seeds; k = used symbols)")
    print("%-8s %5s %7s | %7s %7s %8s %8s %7s | %8s %7s" % ("cell", "k", "log2 k", "unequal", "notcop", "I(comp)", "I(class)", "joint", "I(col)", "I(size)"))
    for key, c in out["cells"].items():
        print("%-8s %5.1f %7.3f | %7.3f %7.3f %8.3f %8.3f %7.3f | %8.3f %7.3f" % (key, c["k"], c["log2k"], c["unequal_use"], c["not_copied"], c["I_comp"], c["I_class"], c["joint"], c["I_colour"], c["I_size"]))
    print("the construction behind g24 at k = 48: unequal 0, not copied 0, I(comp) %.3f, I(class) 1.000, joint 0" % np.log2(24))
    for V in (48, 96):
        c = out["cells"]["V%d_R" % V]
        print("V=%d filled: competitor information kept %.3f of %.3f bits; the identity I(class) <= log2 k - I(comp) would allow up to %.3f bits of class (not necessarily attainable), the codes carry %.3f"
              % (V, c["I_comp"], np.log2(24), min(np.log2(6), c["log2k"] - c["I_comp"]), c["I_class"]))


if __name__ == "__main__":
    main()
