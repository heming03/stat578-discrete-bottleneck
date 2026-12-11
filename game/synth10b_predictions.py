"""Predictions of block E10b (written 2026-11-27, after block E10 had been judged and described and before any E10b run):  python synth10b_predictions.py   writes runs_core/synth_theory_predictions_w10b.json

For every cell: g(V), the largest share of the class factor (I(M; class) / log2 6 over the 5,184 clean states) that a code of V symbols can carry while it keeps the competitor factors exactly, that is, while the
word determines every noiseless competitor (colour, and in d4 also position; S_c = 8 states in d0, 72 in d4).  Within one competitor state the six classes are equally likely, so with n symbols for that state the
best split puts them in n groups as equal as possible, f(n) bits (0, 1, 1.585, 1.918, 2.252, 2.585); the gains f(n+1) - f(n) never increase, so giving every competitor state the same number of symbols up to a
remainder of one is optimal.  V < S_c: the competitors cannot be kept, and the prediction of 'competitors first' is no class at all (0).  Also the smooth bound min(1, max(0, (log2 V - log2 S_c) / log2 6)),
which g reaches only when V is a multiple of S_c, and I_opt(V) of the finite-alphabet theory (synth_theory.best_code; only for the descriptive rho_obj).
"""
import json
import math
import os

import torch

import synth_data as S
import synth_theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = {"d0": ("w6_colour_shared", (8, 12, 24)), "d4": ("w7_pos0_s", (72, 96, 160, 192))}
N_CLASS = S.SIZES["shape"]
RESTARTS = 20


def competitor_states(cond):
    """the number of joint states of the noiseless competitor factors (every factor but the class that both views copy)"""
    n = 1
    for f in S.FACTORS:
        if f != "shape" and S.CONDITIONS[cond][f] == 0.0:
            n *= S.SIZES[f]
    return n


def split_entropy(n, K=N_CLASS):
    """entropy (bits) of the most even split of K equally likely classes into n groups"""
    n = min(int(n), K)
    q, r = divmod(K, n)
    return -sum(s / K * math.log2(s / K) for s in [q + 1] * r + [q] * (n - r))


def ceiling_share(V, Sc, K=N_CLASS):
    if V < Sc:
        return 0.0
    base, extra = divmod(V, Sc)
    return ((Sc - extra) * split_entropy(base, K) + extra * split_entropy(base + 1, K)) / Sc / math.log2(K)


def smooth_bound(V, Sc, K=N_CLASS):
    return min(1.0, max(0.0, (math.log2(V) - math.log2(Sc)) / math.log2(K)))


def main():
    torch.set_num_threads(1)
    out = {"restarts": RESTARTS, "worlds": {}}
    for w, (cond, vs) in WORLDS.items():
        Sc = competitor_states(cond)
        assert Sc == {"d0": 8, "d4": 72}[w], (w, Sc)
        eff = T.effective_eps(dict(S.CONDITIONS[cond]))
        out["worlds"][w] = {"cond": cond, "competitor_states": Sc, "per_V": {}}
        for V in vs:
            _, h, i = T.best_code(S.SIZE_LIST, eff, V, restarts=RESTARTS, seed=0)
            row = {"g": ceiling_share(V, Sc), "smooth": smooth_bound(V, Sc), "I_opt": float(i), "H_M": float(h)}
            out["worlds"][w]["per_V"][str(V)] = row
            print(w, cond, "V=%d S_c=%d  g %.4f  smooth %.4f  I_opt %.4f" % (V, Sc, row["g"], row["smooth"], row["I_opt"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "runs_core", "synth_theory_predictions_w10b.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
