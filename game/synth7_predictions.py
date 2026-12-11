"""The predictor table of block E7 (written before any run of the block; frozen by SHA-256 in audit/theory_files.sha256).

    python synth7_predictions.py --out runs_core/synth_theory_predictions_w7.json

For the six worlds of block E7 (S-type: class and colour copied into both views; they differ in what else is shared) four candidate numbers that could set the capacity at which the narrow word starts to carry the class
factor (the 'edge'), all computed from the generative model and the finite-alphabet theory, none from a trained network:
  x_info  I_tot(S): the total cross-view information of all factors (bits): the literal reading of the hypothesis H7 (V_edge ~ 2^I_tot),
  x_need  log2 V_need: V_need = the smallest V of the grid {8, 9, 12, 16, 32, 64, 128, 256, 512} at which the best code that ignores the class is worse than the best code by >= 0.25 bit (synth_need.py: the class is then NEEDED
          by the objective; below it the objective is tied or nearly tied between codes with and without the class); if no grid V qualifies, log2 512 + 1,
  x_acc   I_acc: the cross-view information of the factors that the untrained backbone reads (colour and position: probe bits >= 1 at initialisation, blocks E4/E5), in bits,
  x_pres  the number of those factors that carry cross-view information >= 0.005 bit (the presence of an accessible competitor, whatever it carries).
The gate (synth7_gate.py) calibrates each of the four on three worlds by least squares and compares the prediction errors on the other three.
"""
import argparse
import json
import os

import torch

import synth_data as S
import synth_need as N
import synth_theory as T

SIZES = S.SIZE_LIST
WORLDS = {"d0": "w6_colour_shared", "d1": "w7_pos8_s", "d2": "w7_pos5_s", "d3": "w7_pos2_s", "d4": "w7_pos0_s", "inv": "w7_inv_s"}
GRID = (8, 9, 12, 16, 32, 64, 128, 256, 512)
ACCESSIBLE = ("colour", "pos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--restarts", type=int, default=20)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = {"grid": list(GRID), "accessible": list(ACCESSIBLE), "worlds": {}}
    for w, cond in WORLDS.items():
        eps = S.eps_vector(S.CONDITIONS[cond])
        e_eff = T.effective_eps(eps)
        ci = S.cross_view_information(eps)
        per_V = {}
        for V in GRID:
            i_opt = T.best_code(SIZES, e_eff, V, restarts=a.restarts)[2]
            i_nc = N.noclass_best(eps, V, a.restarts)
            per_V[str(V)] = {"I_opt": i_opt, "I_noclass": i_nc, "delta": i_opt - i_nc}
        v_need = next((V for V in GRID if per_V[str(V)]["delta"] >= 0.25), None)
        rec = {"cond": cond, "eps": eps, "cross_view_information": ci, "per_V": per_V, "V_need": v_need,
               "x_info": sum(ci.values()), "x_need": float(__import__("math").log2(v_need if v_need else GRID[-1] * 2)),
               "x_acc": sum(ci[f] for f in ACCESSIBLE), "x_pres": sum(1 for f in ACCESSIBLE if ci[f] >= 0.005)}
        out["worlds"][w] = rec
        print("%-4s %-18s I_tot %.2f  V_need %s  I_acc %.2f  n_acc %d" % (w, cond, rec["x_info"], v_need, rec["x_acc"], rec["x_pres"]), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
