"""The finite-alphabet optimum for the cells of block E10 (written before any E10 run): I_opt(V) = the best I(M; b) found for a V-symbol code in each of the two S-type worlds of the block,
d0 = w6_colour_shared (colour and class copied, position redrawn) and d4 = w7_pos0_s (colour, position and class copied), by synth_theory.best_code (structured, separable and 20 random Lloyd starts; a
lower bound of the optimum).  rho_obj of the gate divides the information of a learned code by this value.

    python synth10_predictions.py > /dev/null          writes runs_core/synth_theory_predictions_w10.json
"""
import json
import os

import torch

import synth_data as S
import synth_theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = {"d0": ("w6_colour_shared", (8, 16, 32)), "d4": ("w7_pos0_s", (64, 128, 256))}
RESTARTS = 20


def main():
    torch.set_num_threads(1)
    out = {"restarts": RESTARTS, "worlds": {}}
    for w, (cond, vs) in WORLDS.items():
        eff = T.effective_eps(dict(S.CONDITIONS[cond]))
        out["worlds"][w] = {"cond": cond, "per_V": {}}
        for V in vs:
            _, h, i = T.best_code(S.SIZE_LIST, eff, V, restarts=RESTARTS, seed=0)
            out["worlds"][w]["per_V"][str(V)] = {"I_opt": float(i), "H_M": float(h)}
            print(w, cond, V, "I_opt %.4f  log2V %.4f" % (i, torch.log2(torch.tensor(float(V))).item()), flush=True)
    json.dump(out, open(os.path.join(HERE, "runs_core", "synth_theory_predictions_w10.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
