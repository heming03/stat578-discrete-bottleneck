"""Tests of the tie structure of section 3.7 of THEORY_DERIVATIONS.md (CPU, about a minute):  python tests_synth_need.py
(1) Proposition 5(i): in world S of block E6 (class and colour noiseless, M = 8) delta(V) = 0 for V = 2, 4, 8 and I_opt = log2 V; (2) Proposition 5(ii): delta(16) >= log2 16 - log2 8 - I_noisy;
(3) world U (colour redrawn, M = 1): the class is needed at V = 2; (4) the strict world of block E8: delta(2) >= 0.5."""
import math

import torch

import synth_data as S
import synth_need as N
import synth_theory as T

torch.set_num_threads(1)


def delta(eps, V, restarts=6):
    e = T.effective_eps(eps)
    i_opt = T.best_code(S.SIZE_LIST, e, V, restarts=restarts)[2]
    return i_opt, i_opt - N.noclass_best(eps, V, restarts)


def run():
    eps = N.WORLDS["e6_s"]
    for V in (2, 4, 8):
        i_opt, d = delta(eps, V)
        assert abs(i_opt - math.log2(V)) < 1e-6 and abs(d) < 1e-6, (V, i_opt, d)
    ci = S.cross_view_information(eps)
    i_noisy = ci["scale"] + ci["bg"]
    i_opt, d = delta(eps, 16)
    assert d >= math.log2(16) - math.log2(8) - i_noisy - 1e-9 and d > 0.25, (d, i_noisy)
    assert delta(N.WORLDS["e6_u"], 2)[1] > 0.5
    assert delta(N.WORLDS["wst_s"], 2)[1] > 0.5
    print("tests_synth_need: ties at V = 2, 4, 8 (delta 0), the bound at V = 16 (%.2f >= %.2f), U and the strict world need the class at V = 2: ok" % (d, math.log2(2) - i_noisy))


if __name__ == "__main__":
    run()
