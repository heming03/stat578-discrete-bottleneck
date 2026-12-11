"""EXPLORATORY analysis EA8 of block E8 (defined in the registration of 2026-11-23 before any run; reported whatever it shows; no threshold):  which early measure predicts the factor that the word takes?

    python posthoc_e8_early.py [--root DIR] > runs_core/posthoc_e8_early.txt      (reads runs_synth/syn8_*/eval.json; cells with at least one run are used, the number of seeds is printed)

For every discrete cell (world, V, initialisation) the REALISED winner is the factor (class or colour) with the larger mean word share if that share is >= 0.30, else 'none'.  Four predictors name a winner from the
first part of training:
  P1  the Sender's probe bits at the start of the game, class minus colour (dynamics step 0; raw bits),
  P2  the Sender's gradient share rho_adj at steps 25 and 50, class minus colour (train_synth_x.py grad_signal),
  P3  the gain of the Sender's probe bits from step 0 to step 300, class minus colour,
  P4  the same difference for the untrained backbone of the world (a constant: class 0.20, colour 2.57 bit, blocks E4/E5), which names the colour in every cell.
Each predicts the factor with the larger value; the score is the share of the cells with a realised winner that it gets right.  The cells are not independent (they share seeds and worlds); the score describes, it does not test.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UNTRAINED = {"shape": 0.20, "colour": 2.57}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    root = ap.parse_args().root
    cells = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(root, "runs_synth", "syn8_*", "eval.json"))):
        name = os.path.basename(os.path.dirname(p))
        parts = name.split("_")                              # syn8 <w> V<V> <init> s<seed>
        cells[(parts[1], int(parts[2][1:]), parts[3])].append(json.load(open(p)))
    rows = []
    for (w, V, init), rs in sorted(cells.items()):
        pc = np.mean([r["word"]["mi_frac"]["shape"] for r in rs])
        pk = np.mean([r["word"]["mi_frac"]["colour"] for r in rs])
        win = "none" if max(pc, pk) < 0.30 else ("class" if pc > pk else "colour")

        def step(r, s):
            for d in r["dynamics"]:
                if d["step"] == s and not d.get("after_reset"):
                    return d
            return None

        p1 = np.mean([step(r, 0)["sender"]["shape"] - step(r, 0)["sender"]["colour"] for r in rs])
        g = [[x for x in r.get("grad_signal", []) if x["step"] in (25, 50)] for r in rs]
        p2 = np.mean([np.mean([x["sender"]["shape"]["rho_adj"] - x["sender"]["colour"]["rho_adj"] for x in gg]) for gg in g if gg]) if any(g) else float("nan")
        p3 = np.mean([(step(r, 300)["sender"]["shape"] - step(r, 0)["sender"]["shape"]) - (step(r, 300)["sender"]["colour"] - step(r, 0)["sender"]["colour"]) for r in rs if step(r, 300)])
        p4 = UNTRAINED["shape"] - UNTRAINED["colour"]
        rows.append((w, V, init, len(rs), pc, pk, win, p1, p2, p3, p4))
    print("EXPLORATORY EA8 of block E8: early predictors of the factor the word takes (%d cells)\n" % len(rows))
    print("%-3s %-4s %-5s %-5s %-6s %-6s %-7s %8s %8s %8s %8s" % ("w", "V", "init", "seeds", "phi_c", "phi_k", "winner", "P1", "P2", "P3", "P4"))
    for r in rows:
        print("%-3s %-4d %-5s %-5d %-6.2f %-6.2f %-7s %8.2f %8.3f %8.2f %8.2f" % r)
    scored = [r for r in rows if r[6] != "none"]
    print("\ncells with a realised winner: %d" % len(scored))
    for k, nm in ((7, "P1 (probe bits at the start)"), (8, "P2 (gradient share, steps 25 and 50)"), (9, "P3 (probe gain by step 300)"), (10, "P4 (untrained backbone)")):
        ok = [r for r in scored if r[k] == r[k] and (("class" if r[k] > 0 else "colour") == r[6])]
        n = len([r for r in scored if r[k] == r[k]])
        print("  %-40s correct in %d of %d cells" % (nm, len(ok), n))


if __name__ == "__main__":
    main()
