"""Block E7b of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E7b"): the rules of block E7, unchanged, applied mechanically to runs_synth/syn7_*/eval.json on EXTENDED grids.

    python synth7b_gate.py [--root DIR] > runs_core/synth7b_report.txt          # also writes runs_core/synth7b_verdict.json

Block E7 could not evaluate its rules because the lower end of its V grid (16) lay above the edge of the worlds d0 and d1 (and d2 in one seed) and the upper end (2,048) below the edge of one seed of inv: a rule that uses a world whose edge is
outside the grid in two or more seeds is INCOMPLETE.  E7b adds the cells V = 4 and 8 for d0, d1, d2 and V = 4096 and 8192 for inv (the same seeds 60-64, the same trainer and arguments, the same run names), and this gate is the gate of E7
(synth7_gate.py: the definition of the edge, the level 1.29 bit, the rules ER0-ER4, the predictors, the censoring flags and the refusal to evaluate censored worlds, all unchanged) with the grids
    d0: V = 4 ... 256;  d1, d2: V = 4 ... 2048;  d3: 64 ... 2048;  d4: 128 ... 2048;  inv: 16 ... 8192.
The rules, thresholds and the statements of what each outcome changes are those of the registration of E7 (ER0 prerequisites; ER1 d3 against d0 >= 2.0 bits; ER2a d1 against d0 >= 1.5 bits; ER2b d2 against d0 >= 1.5 bits; ER3 inv against d0 <= 1.0 bit;
ER3x inv against d0 >= 2.0 bits; ER4 the mean absolute error of the total-information predictor on the held-out worlds >= 1.5 bits; ER5 and ER6 descriptive).  A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a
complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import synth7_gate as G

HERE = os.path.dirname(os.path.abspath(__file__))
GRIDS_B = {"d0": (4, 8, 16, 32, 64, 128, 256), "d1": (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048), "d2": (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
           "d3": G.GRIDS["d3"], "d4": G.GRIDS["d4"], "inv": (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)}
G.GRIDS = dict(GRIDS_B)                    # the functions of synth7_gate read the module-level grids when they are called


def decide(root):
    return G.decide(root)


def report(v):
    return G.report(v).replace("BLOCK E7 OF THE PRE-REGISTRATION", "BLOCK E7b OF THE PRE-REGISTRATION (the rules of block E7 on extended grids)", 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    G.L.write_verdict(args.root, "synth7b_verdict.json", v, ("ER0", "ER1", "ER2a", "ER2b", "ER3", "ER3x", "ER4"))
    print(report(v))


if __name__ == "__main__":
    main()
