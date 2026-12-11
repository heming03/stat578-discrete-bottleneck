"""POST HOC (exploratory, written after the E6 gate was applied; no rule of block E6 depends on it): how good are the codes that the E6 games actually learned, as codes?

    python posthoc_e6_codes.py [--root DIR] > runs_core/posthoc_e6_codes.txt        (reads runs_core/learned_codes_syn6.npz written by synth_codes.py on the compute machine)

Why.  When several codes are exactly tied for the best value of the objective, a learned code that differs from one optimal code is not thereby suboptimal.  The factor-level objective of the finite-alphabet theory
is I(M; b), the information the word carries about what the Receiver sees (the quantity that the InfoNCE bound of the game lower-bounds), and the factor-level game has a Bayes accuracy; both are computed
here for the code each trained Sender actually uses (5,184 clean latent states -> symbol) and compared with
  (a) the best code of the same size (synth_theory.best_code: structured and separable starts + 40 random Lloyd starts; a LOWER bound of the optimum, found by search),
  (b) the best code that does not look at the class factor (the same search on the world without the class factor): the value that the word can reach WITHOUT the class,
  (c) the best code that looks at the class factor only.
If (a) = (b) the class factor is not needed by the objective at this V (the optimum can ignore it: ties); if (a) > (b) strictly, every optimal code has to carry class information.
A learned code with I(M; b) within the Monte-Carlo and search error of (a) is not suboptimal, whichever optimal code it resembles.  Nothing here is a test.
"""
import argparse
import os
import warnings

import numpy as np
import torch

import synth_data as S
import synth_theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = S.SIZE_LIST


def optimum_table(eps, V, restarts=30):
    e_eff = T.effective_eps(eps)
    a, h, i = T.best_code(SIZES, e_eff, V, restarts=restarts)
    a_nc, h_nc, i_nc = T.best_code(SIZES[1:], e_eff[1:], V, restarts=restarts)
    # the best code that uses the class factor only: V' = min(V, K) equal blocks of the class values (information from the closed form of the one-factor quantiser)
    k = SIZES[0]
    vv = max(1, min(V, k))
    i_cl = T.single_factor_best_partitions(k, e_eff[0])[vv][0]
    return {"opt": i, "opt_noclass": i_nc, "class_only": i_cl, "opt_code": a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--trials", type=int, default=1500)
    args = ap.parse_args()
    root, trials = args.root, args.trials
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    z = np.load(os.path.join(root, "runs_core", "learned_codes_syn6.npz"))
    names = sorted({k for k in z.files if "__" not in k})
    print("POST HOC reading of the learned codes of block E6 (%d one-word runs; the numbers of a row are the five seeds 20-24 in order)" % len(names))
    print("I(M;b) = information of the word about what the Receiver sees (bits, factor level, clean latent states, the world's eps); acc = Bayes accuracy of the 128-candidate factor-level game (Monte Carlo, %d trials)\n" % trials)
    groups = {}
    for n in names:
        # syn6_<u|s>_V<V>_c<05|1>_s<seed>
        parts = n.split("_")
        world, V, c = parts[1], int(parts[2][1:]), parts[3]
        groups.setdefault((c, V, world), []).append(n)
    cache = {}
    for (c, V, world), ns in sorted(groups.items(), key=lambda kv: (kv[0][0] != "c05", kv[0][1], kv[0][2])):
        eps = [float(x) for x in z[ns[0] + "__eps"]]
        key = (tuple(eps), V)
        if key not in cache:
            cache[key] = optimum_table(eps, V)
        o = cache[key]
        e_eff = T.effective_eps(eps)
        Q = T.q_matrices(SIZES, e_eff)
        info, accs, shares_cl, shares_co, hs = [], [], [], [], []
        for n in sorted(ns):
            assign = torch.as_tensor(z[n], dtype=torch.long)
            h_m, i_mb, _, _ = T.evaluate_code(assign, SIZES, Q, V)
            phi = T.factor_shares(assign, SIZES, V)
            info.append(i_mb)
            hs.append(h_m)
            shares_cl.append(phi[0])
            shares_co.append(phi[1])
            accs.append(T.bayes_game_accuracy(assign, SIZES, eps, V, trials=trials))
        acc_opt = T.bayes_game_accuracy(o["opt_code"], SIZES, eps, V, trials=trials)
        print("c=%-3s V=%-3d world %s  I(M;b) %s mean %.2f | opt %.2f  no-class opt %.2f  class-only %.2f  | learned/opt %.2f | H(M) mean %.2f | phi_class %s phi_colour %s | acc learned %.3f opt %.3f"
              % (c[1:], V, world.upper(), " ".join("%.2f" % x for x in info), np.mean(info), o["opt"], o["opt_noclass"], o["class_only"], np.mean(info) / o["opt"], np.mean(hs),
                 " ".join("%.2f" % x for x in shares_cl), " ".join("%.2f" % x for x in shares_co), np.mean(accs), acc_opt), flush=True)
    print("\nRead: where opt = no-class opt the class factor is not needed by the objective (ties; the learned code cannot be called suboptimal for leaving it out); learned/opt < 1 is a real gap in the objective")
    print("value (approximation or optimisation, not a tie); a learned I(M;b) above the no-class optimum means the word must carry class information.")


if __name__ == "__main__":
    main()
