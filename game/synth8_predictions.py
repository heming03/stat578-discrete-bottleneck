"""The finite-alphabet predictions of block E8 (written before any run of the block; frozen by SHA-256 in audit/theory_files.sha256).

    python synth8_predictions.py --out runs_core/synth_theory_predictions_w8.json

For the two worlds of block E8 and the vocabulary sizes of its cells:
  world s6  = synth_data 'w6_colour_shared' (class and colour copied into both views, position redrawn, size and background eps 0.3; the world S of block E6),
  world st  = synth_data 'w8_strict'       (class copied, colour shared but noisy: eps 0.15; the class factor is strictly the better factor),
the factor-level objective of the finite-alphabet theory, the information I(M; b) of the best V-symbol code (synth_theory.best_code: structured and separable starts and 40 random Lloyd starts, each refined by
the Lloyd iteration; a lower bound of the optimum found by search), the same for the best code that does not look at the class factor (the world without the class factor), the difference delta (the value of the
class factor to the objective: delta = 0 means the class is optional, every code that ignores it is exactly as good), the shares phi_f of each factor identified by the optimal code, and the Bayes accuracy of the
128-candidate factor-level game of the optimal code (Monte Carlo, 4,000 games).  The gate of block E8 divides the information of the code that a trained Sender actually uses (from codes.npy) by I_opt: rho_obj.
Information only: nothing here says that a network finds the code.
"""
import argparse
import json
import os

import torch

import synth_data as S
import synth_theory as T

SIZES = S.SIZE_LIST
WORLDS = {"s6": ("w6_colour_shared", (6, 8, 16, 64)), "st": ("w8_strict", (6, 8, 16, 64))}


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
            print("%-3s V=%-3d I_opt %.3f  I_noclass %.3f  delta %.3f  H(M) %.2f  acc %.3f  shares %s" % (
                w, V, i_opt, i_nc, i_opt - i_nc, h_m, rec["per_V"][str(V)]["bayes_game_acc"], " ".join("%s %.2f" % kv for kv in rec["per_V"][str(V)]["phi"].items())), flush=True)
        out["worlds"][w] = rec
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
