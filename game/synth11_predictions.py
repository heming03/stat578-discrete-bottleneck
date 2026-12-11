"""Theory of block E11 (the price of readability: at which colour noise does training start to keep the class?), written before any E11 run:  python synth11_predictions.py   writes runs_core/synth11_theory.json

World: the colour-shared world of block E6 (class and colour copied, position redrawn, size and background redrawn with probability 0.3), the colour then redrawn with probability eps in each view; V = 8.  For
every eps, the best I(M; b) found for an 8-symbol code (synth_theory.best_code, 40 random Lloyd starts, and, because that search was found not to be tight, also the Lloyd iteration started from constructed
designs: the eight-colour code, four class cells plus two classes split in colour halves, and the six class cells with two colour splits), the same without looking at the class factor, their difference (the
value of the class to the objective, bits) and the exact finite-candidate cross-entropy of two designs (theory_nonid.exact_product, 128 candidates): the colour code (8 x one colour, all classes) and the class
design (4 x (one class), 2 x (one class, a colour half) twice).
"""
import json
import math
import os

import numpy as np
import torch

import synth_data as S
import synth_theory as T
from theory_nonid import exact_product, factor_index_full

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
V = 8
CLASS_DESIGN = [(1, 8)] * 4 + [(1, 4)] * 4          # classes 0-3 one symbol each; classes 4 and 5 split into two colour halves
COLOUR_DESIGN = [(6, 1)] * 8


def world_eps(eps_colour):
    d = dict(S.CONDITIONS["w6_colour_shared"])
    d["colour"] = eps_colour
    return d


def designs(F):
    c, k = F["shape"], F["colour"]
    colour_code = k.copy()
    class_code = np.where(c < 4, c, 4 + 2 * (c - 4) + (k >= 4))
    return {"colour": colour_code, "class4+2x2": class_code}


def noclass_designs(F):
    return {"colour": F["colour"].copy()}


def main():
    torch.set_num_threads(1)
    F = factor_index_full()
    out = {"V": V, "eps": list(EPS), "per_eps": {}}
    for ec in EPS:
        eps = S.eps_vector(world_eps(ec))
        e_eff = T.effective_eps(eps)
        Q = T.q_matrices(S.SIZE_LIST, e_eff)
        rng = np.random.default_rng(0)
        best_code, _, i_search = T.best_code(S.SIZE_LIST, e_eff, V, restarts=40, seed=0)
        cands = [(i_search, best_code, "search")]
        for lab, code in designs(F).items():
            a = torch.as_tensor(code, dtype=torch.long)
            cands.append((T.evaluate_code(a, S.SIZE_LIST, Q, V)[1], a, lab))
            al, _, il = T.lloyd(S.SIZE_LIST, Q, V, rng, init=a)
            cands.append((il, al, lab + "+lloyd"))
        i_best, code_best, how = max(cands, key=lambda x: x[0])
        sizes_nc, eps_nc = S.SIZE_LIST[1:], e_eff[1:]
        _, _, i_nc = T.best_code(sizes_nc, eps_nc, V, restarts=40, seed=0)
        colour_i = T.evaluate_code(torch.as_tensor(designs(F)["colour"], dtype=torch.long), S.SIZE_LIST, Q, V)[1]
        i_nc = max(i_nc, colour_i)
        e_col = ec * (2 - ec)
        ce_col = exact_product(COLOUR_DESIGN, 6, 8, 0.0, e_col)[0]
        ce_cls = exact_product(CLASS_DESIGN, 6, 8, 0.0, e_col)[0]
        out["per_eps"]["%.2f" % ec] = {"eps_colour": ec, "colour_info_bits": S.cross_view_information(eps)["colour"], "I_best": i_best, "best_from": how,
                                       "best_class_share": T.factor_shares(code_best, S.SIZE_LIST, V)[0], "I_noclass": i_nc, "delta_bits": i_best - i_nc,
                                       "I_colour_code": colour_i, "ce_colour_design": ce_col, "ce_class_design": ce_cls, "ce_gap_nats": ce_col - ce_cls}
        r = out["per_eps"]["%.2f" % ec]
        print("eps %.2f  colour info %.3f bit  I_best %.3f (%s, class share %.2f)  I_noclass %.3f  value of the class %.3f bit  design CE gap %+.3f nats" % (
            ec, r["colour_info_bits"], r["I_best"], r["best_from"], r["best_class_share"], r["I_noclass"], r["delta_bits"], r["ce_gap_nats"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "runs_core", "synth11_theory.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
