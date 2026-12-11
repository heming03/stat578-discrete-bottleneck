"""The finite-alphabet predictions of block E9 (written before any run of the block; frozen by SHA-256 in audit/theory_files.sha256).

    python synth9_predictions.py --out runs_core/synth_theory_predictions_w9.json

The two end-of-schedule worlds of block E9, s = `w6_colour_shared` (class and colour copied) and u = `w5_class_only` (class copied, colour redrawn), at V = 8 and 16: the information I(M; b) of the best V-symbol
code (synth_theory.best_code, 40 random Lloyd starts plus the structured and separable starts; a lower bound of the optimum found by search), of the best code that ignores the class factor, their difference delta
(0: the class is optional, a tie; > 0: needed), the shares phi_f of the optimal code and its Bayes accuracy in the 128-candidate factor-level game.  The gate divides the information of the code that a trained Sender
uses by I_opt: rho_obj.  Information only: nothing here says that a network finds the code.
"""
import argparse
import json
import os

import torch

import synth_data as S
import synth_theory as T

SIZES = S.SIZE_LIST
WORLDS = {"s": ("w6_colour_shared", (8, 16)), "u": ("w5_class_only", (8, 16))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--restarts", type=int, default=40)
    ap.add_argument("--trials", type=int, default=4000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = {"sizes": SIZES, "factors": list(S.FACTORS), "worlds": {}}
    for w, (cond, vs) in WORLDS.items():
        eps = S.eps_vector(S.CONDITIONS[cond])
        e_eff = T.effective_eps(eps)
        rec = {"cond": cond, "eps": eps, "eps_eff": e_eff, "cross_view_information": S.cross_view_information(eps), "per_V": {}}
        for V in vs:
            code, h_m, i_opt = T.best_code(SIZES, e_eff, V, restarts=a.restarts)
            _, _, i_nc = T.best_code(SIZES[1:], e_eff[1:], V, restarts=a.restarts)
            rec["per_V"][str(V)] = {"I_opt": i_opt, "H_M": h_m, "I_noclass": i_nc, "delta": i_opt - i_nc, "phi": dict(zip(S.FACTORS, T.factor_shares(code, SIZES, V))),
                                    "bayes_game_acc": T.bayes_game_accuracy(code, SIZES, eps, V, trials=a.trials)}
            print("%s V=%-3d I_opt %.3f  I_noclass %.3f  delta %.3f  acc %.3f  shares %s" % (w, V, i_opt, i_nc, i_opt - i_nc, rec["per_V"][str(V)]["bayes_game_acc"],
                                                                                         " ".join("%s %.2f" % kv for kv in rec["per_V"][str(V)]["phi"].items())), flush=True)
        out["worlds"][w] = rec
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
