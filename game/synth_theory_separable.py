"""Supplement to the finite-alphabet theory (THEORY_DERIVATIONS.md, Proposition 4): how close is the best SEPARABLE code to the numerical optimum?

    python synth_theory_separable.py --out runs_synth/theory_separable.json

A separable code spends V_j blocks on factor j (the best V_j-block partition of that factor alone) and sends the tuple of block indices: V <= prod_j V_j symbols, information I = sum_j I_j(V_j) (the
factors are independent).  The per-factor curves I_j(V_j), V_j = 1..K_j, are exact (exhaustive search over set partitions); the best allocation is found by dynamic programming over the factors for every
budget V.  The result is compared with the Lloyd/DIB optimum of synth_theory.py (runs_core/synth_theory_predictions.json, frozen before the confirmatory runs and not changed here).
The gap between the two is the information that non-separable codes (cells that mix values of several factors) add.
"""
import argparse
import json
import math
import os

import synth_data as S
import synth_theory as T


def best_separable(curves, V):
    """curves[j][v] = I_j(v) for v = 1..K_j.  maximise sum_j curves[j][v_j] subject to prod v_j <= V: DP over factors on the used product."""
    best = {1: (0.0, [1] * len(curves))}                         # product -> (information, allocation)
    for j, c in enumerate(curves):
        new = {}
        for prod, (info, alloc) in best.items():
            for v, val in c.items():
                p = prod * v
                if p > V:
                    continue
                cand = (info + val, alloc[:j] + [v] + alloc[j + 1:])
                if p not in new or cand[0] > new[p][0] + 1e-12:
                    new[p] = cand
        best = new
    return max(best.values(), key=lambda t: t[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs_synth/theory_separable.json")
    p.add_argument("--vs", default="2,4,8,16,32,64,128,256")
    args = p.parse_args()
    vs = [int(v) for v in args.vs.split(",")]
    frozen = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_core", "synth_theory_predictions.json")))
    out = {"vs": vs, "conditions": {}}
    for cond in ("colour_shared", "colour_unshared"):
        e_eff = T.effective_eps(S.CONDITIONS[cond])
        curves = [T.single_factor_curve(k, e) for k, e in zip(S.SIZE_LIST, e_eff)]
        out["conditions"][cond] = {"per_V": {}}
        for V in vs:
            info, alloc = best_separable(curves, V)
            dib = frozen["conditions"][cond]["per_V"][str(V)]["I_Mb"]
            out["conditions"][cond]["per_V"][str(V)] = {"I_separable": info, "allocation_blocks_per_factor": dict(zip(S.FACTORS, alloc)), "I_optimum": dib, "gap": dib - info}
            print("%-16s V=%-4d separable %.3f (blocks %s)  optimum %.3f  gap %+.3f" % (cond, V, info, alloc, dib, dib - info), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
