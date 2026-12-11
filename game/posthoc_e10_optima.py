"""POST HOC (written 2026-11-27 after the E10b gate; checks the objective's optimum behind rho_obj and behind the reading of g):  python posthoc_e10_optima.py > runs_core/posthoc_e10_optima.txt

In both worlds some factors are copied exactly between the views (d4: class, colour, position, 432 states; d0: class and colour, 48 states) and the others carry less (scale and background are redrawn with
probability 0.3, d0's position always).  A code that is a function of the copied factors has I(M; b) = H(M), at most log2 V, and the largest H(M) of such a code is reached by every partition of the copied states
into V cells whose sizes differ by at most one, whichever factors it keeps.  For every vocabulary size of blocks E10 and E10b this script evaluates, with the exact finite-alphabet theory (synth_theory):
  (a) the competitor-keeping code that attains g (every competitor state gets floor(V/S_c) or one more symbols, its classes split as evenly as possible);
  (b) a most balanced partition of the copied states;
  (c) the Lloyd iteration started from (a) and from (b) over all 5,184 states (it never lowers I);
  and compares them with the stored I_opt (the best structured, separable or random-start code, a lower bound) and with the upper bound log2 V.  Then rho_obj of every E10/E10b cell is restated against the
  best lower bound found.  (d) For a code that depends only on the copied factors, the chain rule gives I(M; class) = H(M) - log2 S_c + H(competitors | M, class) >= H(M) - log2 S_c, and its largest I(M; b) = H(M)
  is H* of a most balanced partition; so every such optimal code carries a class share of at least floor(V) = max(0, H* - log2 S_c) / log2 6.  When 2 S_c <= V <= 6 S_c (or V = S_c) the competitor-keeping code
  of (a) is itself most balanced and meets this floor, so floor(V) = g(V) there.  The learned shares of both blocks are set beside floor(V) and g(V).  Nothing here changes a verdict (no rule uses I_opt).
"""
import glob
import json
import math
import os

import numpy as np
import torch

import synth_data as S
import synth_theory as T
from synth10b_predictions import ceiling_share

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD = {"d0": "w6_colour_shared", "d4": "w7_pos0_s"}
COPIED = {"d0": ("shape", "colour"), "d4": ("shape", "colour", "pos")}
SC = {"d0": 8, "d4": 72}
CELLS = {"d0": (8, 12, 16, 24, 32), "d4": (64, 72, 96, 128, 160, 192, 256)}


def factor_index():
    n = int(np.prod(S.SIZE_LIST))
    idx = np.arange(n)
    out, stride = {}, n
    for f, k in zip(S.FACTORS, S.SIZE_LIST):
        stride //= k
        out[f] = (idx // stride) % k
    return out


def joint_index(F, names):
    j = np.zeros_like(F["shape"])
    for f in names:
        j = j * S.SIZES[f] + F[f]
    return j


def balanced_code(F, w, V):
    sh = joint_index(F, COPIED[w])
    n_sh = int(sh.max()) + 1
    return (sh * V) // n_sh if V <= n_sh else None


def g_code(F, w, V):
    """competitor-keeping code attaining g(V): returns None for V < S_c"""
    Sc = SC[w]
    if V < Sc:
        return None
    comp = joint_index(F, tuple(f for f in COPIED[w] if f != "shape"))
    base, extra = divmod(V, Sc)
    n_c = np.array([base + (1 if c < extra else 0) for c in range(Sc)])
    off = np.concatenate([[0], np.cumsum(n_c)[:-1]])
    n = np.minimum(n_c, S.SIZES["shape"])[comp]
    grp = (F["shape"] * n) // S.SIZES["shape"]
    return off[comp] + grp


def class_share(code, F):
    c, y = code.astype(np.int64), F["shape"]
    j = np.zeros((c.max() + 1, S.SIZES["shape"]))
    np.add.at(j, (c, y), 1.0)
    j /= j.sum()
    pm, pf = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    nz = j > 0
    return float((j[nz] * np.log2(j[nz] / (pm @ pf)[nz])).sum() / math.log2(S.SIZES["shape"]))


def main():
    torch.set_num_threads(1)
    F = factor_index()
    stored = {}
    for f in ("synth_theory_predictions_w10.json", "synth_theory_predictions_w10b.json"):
        d = json.load(open(os.path.join(HERE, "runs_core", f)))["worlds"]
        for w, x in d.items():
            for V, row in x["per_V"].items():
                stored[(w, int(V))] = row["I_opt"]
    print("POST HOC (after block E10b): I(M; b) in bits; 'stored' = I_opt of the prediction files (a lower bound); 'g code' = the competitor-keeping code that attains g; 'balanced' = most balanced partition")
    print("of the copied states; 'Lloyd' = Lloyd iteration over all states started from the g code / from the balanced partition; upper bound log2 V.  Class share = exact I(M; class)/log2 6 of each code.\n")
    best = {}
    for w, vs in CELLS.items():
        eff = T.effective_eps(dict(S.CONDITIONS[WORLD[w]]))
        Q = T.q_matrices(S.SIZE_LIST, eff)
        rng = np.random.default_rng(0)
        for V in vs:
            vals = {}
            row = []
            for lab, code in (("g code", g_code(F, w, V)), ("balanced", balanced_code(F, w, V))):
                if code is None:
                    row.append("%s -" % lab)
                    continue
                a = torch.as_tensor(code, dtype=torch.long)
                i = T.evaluate_code(a, S.SIZE_LIST, Q, V)[1]
                al, _, il = T.lloyd(S.SIZE_LIST, Q, V, rng, init=a)
                vals[lab] = i
                vals[lab + " Lloyd"] = il
                row.append("%s %.4f (class %.3f) -> Lloyd %.4f (class %.3f)" % (lab, i, class_share(code, F), il, class_share(al.numpy(), F)))
            lb = max([stored.get((w, V), -1.0)] + list(vals.values()))
            best[(w, V)] = lb
            gc = vals.get("g code")
            print("  %s V=%-4d g=%.3f  stored %s  %s  upper %.4f  best lower bound %.4f%s" % (
                w, V, ceiling_share(V, SC[w]), "%.4f" % stored[(w, V)] if (w, V) in stored else "   -  ", "; ".join(row), math.log2(V), lb,
                "" if gc is None else "  g code short of it by %.4f" % (lb - gc)))
    print("\n  rho_obj of the cells, restated against the best lower bound (the gate's rho_obj used 'stored'):")
    for block, f in (("E10", "synth10_verdict.json"), ("E10b", "synth10b_verdict.json")):
        v = json.load(open(os.path.join(HERE, "runs_core", f)))
        d = v.get("E10-D", v.get("E10b-D", {}))
        for name, c in sorted(d.get("cells", {}).items()):
            parts = name.split("_")
            w, V = parts[0], int(parts[1][1:])
            if "rho_obj" in c and (w, V) in stored:
                print("    %-5s %-12s rho_obj %.3f -> %.3f" % (block, name, c["rho_obj"], c["rho_obj"] * stored[(w, V)] / best[(w, V)]))
    print("\n  (d) the floor of the optimal copied-factor codes, floor(V) = max(0, H* - log2 S_c)/log2 6 (H* = I of the most balanced partition), against g and the learned exact class share (mean over seeds)")
    for block, pat in (("E10", "syn10_*"), ("E10b", "syn10b_*")):
        cells = {}
        for p in sorted(glob.glob(os.path.join(HERE, "runs_synth", pat, "codes.npy"))):
            _, w, V, arm, _s = os.path.basename(os.path.dirname(p)).split("_")
            cells.setdefault((w, int(V[1:]), arm), []).append(class_share(np.load(p).astype(np.int64), F))
        for (w, V, arm), sh in sorted(cells.items()):
            bal = balanced_code(F, w, V)
            hstar = T.evaluate_code(torch.as_tensor(bal, dtype=torch.long), S.SIZE_LIST, T.q_matrices(S.SIZE_LIST, T.effective_eps(dict(S.CONDITIONS[WORLD[w]]))), V)[1]
            fl = max(0.0, hstar - math.log2(SC[w])) / math.log2(S.SIZES["shape"])
            g = ceiling_share(V, SC[w])
            print("    %-5s %s V=%-4d %s n=%d  share %.3f   floor %.3f [share - floor %+.3f]   g %.3f%s" % (block, w, V, arm, len(sh), np.mean(sh), fl, np.mean(sh) - fl, g,
                  "   (floor = g)" if abs(fl - g) < 5e-4 else ""))


if __name__ == "__main__":
    main()
