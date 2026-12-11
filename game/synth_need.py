"""When does the information-optimal code NEED the class factor?  (finite-alphabet theory, factor level; exploratory tool of the E7 identifiability audit, 2026-11-23)

    python synth_need.py --out runs_core/need_thresholds.json [--worlds name1,name2] [--vs 2,4,8,...]

For a world (an eps vector, synth_data.py) and a vocabulary size V:
  I_opt(V)      the best I(M; b) found for a V-symbol code over ALL five factors (synth_theory.best_code: structured + separable + random Lloyd starts; a lower bound of the optimum),
  I_noclass(V)  the best I(M; b) of a code that does not look at the class factor (the same search in the world without the class factor),
  delta(V)      = I_opt - I_noclass: the value of the class factor to the objective at this V.  delta = 0: the class is OPTIONAL (every code that ignores it is exactly as good as the best code:
                a tie between codes with and without the class); delta > 0: the class is NEEDED (every optimal code carries class information);
  V_need        the smallest V of the grid with delta >= 0.25 bit;
and three simple 'thresholds' that could be confused with it:
  I_tot         the total cross-view information of all factors (bits), the log2 of the candidate threshold V = 2^I_tot of the hypothesis H7,
  N_states      the number of states of the factors that are shared without noise (eps = 0) and are not the class factor, plus 1: the V above which those factors alone can no longer absorb the capacity at
                slope one per bit, so that the class factor is needed (exact for worlds whose non-class shared factors are all noiseless and the class factor is noiseless; the search below is the check),
  I_shared_vis  the cross-view information of the factors that the UNTRAINED backbone reads (probe bits >= 1 at initialisation: colour, position) -- the quantity of an 'accessibility-ordered filling' reading.
Nothing here depends on a trained network.  A tie-free threshold needs strictness: delta(V) is the quantity that says whether the objective itself prefers a code with the class.
"""
import argparse
import json
import math
import os

import torch

import synth_data as S
import synth_theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = S.SIZE_LIST
UNTRAINED_READS = ("colour", "pos")          # probe bits of the untrained small CNN >= 1 (E4/E5 accessibility records: colour 2.57 of 3.00, position 3.12 of 3.17; class 0.20, size 0.17, background 0.00 at contrast 0.05)

WORLDS = {
    # eps = (shape, colour, pos, scale, bg)
    "e6_u": [0, 1, 1, 0.3, 0.3], "e6_s": [0, 0, 1, 0.3, 0.3],
    "p2_u": [0, 1, 0.2, 0.3, 0.3], "p2_s": [0, 0, 0.2, 0.3, 0.3],
    "p0_u": [0, 1, 0, 0.3, 0.3], "p0_s": [0, 0, 0, 0.3, 0.3],
    "wb_u": [0, 1, 1, 0, 0], "wb_s": [0, 0, 1, 0, 0],            # size and background copied without noise (barely readable at initialisation): information without accessibility
    "pos8_s": [0, 0, 0.8, 0.3, 0.3], "pos5_s": [0, 0, 0.5, 0.3, 0.3],                         # block E7 dose-response of the position's sharing
    "wst_s": [0, 0.15, 1, 0.3, 0.3],                             # the colour is shared but noisy: the class factor is strictly the better factor, the colour the more readable one
}


def noclass_best(eps, V, restarts):
    e_eff = T.effective_eps(eps)
    return T.best_code(SIZES[1:], e_eff[1:], V, restarts=restarts)[2]


def summary(eps):
    ci = S.cross_view_information(eps)
    n_states = 1
    for f, e in zip(S.FACTORS, S.eps_vector(eps)):
        if f != "shape" and e == 0.0:
            n_states *= S.SIZES[f]
    return {"I_tot": sum(ci.values()), "cross_view_information": ci, "N_states_plus_1": n_states + 1,
            "I_shared_vis": sum(v for f, v in ci.items() if f in UNTRAINED_READS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--vs", default="2,4,6,8,9,12,16,24,32,48,64,96,128,256,512")
    ap.add_argument("--restarts", type=int, default=20)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = {"vs": [int(v) for v in a.vs.split(",")], "worlds": {}}
    for w in a.worlds.split(","):
        eps = WORLDS[w]
        e_eff = T.effective_eps(eps)
        rec = dict(summary(eps), eps=eps, per_V={})
        for V in out["vs"]:
            i_opt = T.best_code(SIZES, e_eff, V, restarts=a.restarts)[2]
            i_nc = noclass_best(eps, V, a.restarts)
            rec["per_V"][str(V)] = {"I_opt": i_opt, "I_noclass": i_nc, "delta": i_opt - i_nc}
        d = rec["per_V"]
        rec["V_need"] = next((V for V in out["vs"] if d[str(V)]["delta"] >= 0.25), None)
        out["worlds"][w] = rec
        print("%-6s I_tot %.2f (2^I = %.0f)  N_states+1 %d  I_shared_vis %.2f  V_need %s | delta by V: %s" % (
            w, rec["I_tot"], 2 ** rec["I_tot"], rec["N_states_plus_1"], rec["I_shared_vis"], rec["V_need"], " ".join("%d:%.2f" % (V, d[str(V)]["delta"]) for V in out["vs"])), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
