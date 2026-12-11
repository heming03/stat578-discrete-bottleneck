"""Post hoc, exploratory (2026-11-26): how much of the learned word's shortfall against the information-optimal code is the codebook that the word does not use?  Every number is computed from the stored runs
(runs_synth/<name>/{eval.json, codes.npy}) and the finite-alphabet theory (synth_theory.best_code); none is typed in.

    python posthoc_codebook.py [--cache FILE] > runs_core/posthoc_codebook.txt          (CPU only, one thread; no GPU, no network)

For every discrete synthetic run with V <= 64:  k = the number of distinct symbols that the final code uses on the 5,184 clean latent states;  I = I(M; b) of that code in the run's final world (as in the gates'
rho_obj);  I_V = the best I found for a V-symbol code;  I_k = the best I found for a k-symbol code in the same world (both by the same search, synth_theory.best_code: structured, separable and 40 random Lloyd starts;
a search result is a lower bound of the optimum, and where the learned code beats it the learned value is used).  Then rho_obj = I / I_V = (I_k / I_V) x (I / I_k):
  the ceiling I_k / I_V is what a code could reach with the k symbols that this word uses (the part of the shortfall that comes from the unused symbols);
  rho_used = I / I_k is how close the word is to the best code of the size it uses (the part that comes from the assignment of states to the symbols in use).
Nothing here says WHY symbols go unused, or that using them would raise the information in training: that is an intervention.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

import synth_data as S
import synth_theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = S.SIZE_LIST


def key_eps(eps):
    return tuple(round(float(eps[f]), 6) for f in S.FACTORS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "runs_core", "posthoc_codebook_opt.json"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    cache = {}
    if os.path.exists(a.cache):
        cache = json.load(open(a.cache))

    def best(eps_k, V):
        ck = json.dumps([eps_k, V])
        if ck not in cache:
            eps = dict(zip(S.FACTORS, eps_k))
            if V == 1:
                cache[ck] = 0.0
            else:
                cache[ck] = float(T.best_code(SIZES, T.effective_eps(eps), V, restarts=40, seed=0)[2])
        return cache[ck]

    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "runs_synth", "*", "eval.json"))):
        d = os.path.dirname(p)
        cp = os.path.join(d, "codes.npy")
        if not os.path.exists(cp):
            continue
        r = json.load(open(p))
        args = r.get("args", {})
        V = args.get("vocab")
        if args.get("mode") != "discrete" or V is None or V > 64:
            continue
        code = torch.as_tensor(np.load(cp).astype(np.int64))
        eps = r["eps"]
        ek = key_eps(eps)
        k = int(torch.unique(code).numel())
        Q = T.q_matrices(SIZES, T.effective_eps(eps))
        I = float(T.evaluate_code(code, SIZES, Q, V)[1])
        IV = max(best(ek, V), I)
        Ik = max(best(ek, k), I)
        rows.append(dict(name=os.path.basename(d), block=os.path.basename(d).split("_")[0], V=V, k=k, I=I, IV=IV, Ik=min(Ik, IV)))
    json.dump(cache, open(a.cache, "w"))

    def summ(sel):
        x = [r for r in rows if sel(r)]
        if not x:
            return None
        ro = np.array([r["I"] / r["IV"] for r in x])
        ceil = np.array([r["Ik"] / r["IV"] for r in x])
        ru = np.array([r["I"] / r["Ik"] for r in x])
        return dict(n=len(x), kV=np.mean([r["k"] / r["V"] for r in x]), rho=ro.mean(), ceil=ceil.mean(), rho_used=ru.mean(), dead_part=(1 - ceil).mean(), assign_part=(ceil * (1 - ru)).mean(),
                    frac_dead=float(((1 - ceil).mean()) / max(1e-12, (1 - ro).mean())), corr=float(np.corrcoef([r["k"] / r["V"] for r in x], ro)[0, 1]) if len(x) > 2 and np.std([r["k"] for r in x]) > 0 else float("nan"))

    def line(label, s):
        print("  %-34s n %4d   k/V %.2f   rho_obj %.3f = ceiling %.3f x rho_used %.3f   | shortfall %.3f = unused symbols %.3f + assignment %.3f  (unused: %2.0f%% of the shortfall)   corr(k/V, rho_obj) %+.2f" % (
            label, s["n"], s["kV"], s["rho"], s["ceil"], s["rho_used"], 1 - s["rho"], s["dead_part"], s["assign_part"], 100 * s["frac_dead"], s["corr"]))

    print("POST HOC, EXPLORATORY: the learned word's shortfall decomposed into the part from unused symbols and the part from the assignment among the symbols in use (discrete synthetic runs with V <= 64: %d)\n" % len(rows))
    print("A. By vocabulary size, all blocks pooled")
    for V in sorted({r["V"] for r in rows}):
        line("V = %d" % V, summ(lambda r: r["V"] == V))
    print("\nB. By block and vocabulary size")
    for b in sorted({r["block"] for r in rows}):
        for V in sorted({r["V"] for r in rows if r["block"] == b}):
            line("%s, V = %d" % (b, V), summ(lambda r: r["block"] == b and r["V"] == V))
    print("\nC. The random-initialisation cells that the report quotes for the shortfall (block E8, none; the gate's rho_obj for the same cells is repeated for comparison)")
    ver = None
    try:
        ver = json.load(open(os.path.join(HERE, "runs_core", "synth8_verdict.json")))
    except OSError:
        pass
    for w, V in (("s6", 8), ("s6", 16), ("s6", 64), ("st", 6), ("st", 16)):
        names = ["syn8_%s_V%d_none_s%d" % (w, V, s) for s in range(40, 45)]
        x = [r for r in rows if r["name"] in names]
        if len(x) == 5:
            line("E8 none, %s V = %d" % (w, V), summ(lambda r: r["name"] in names))
            print("      per run  k = %s   rho_used = %s" % (" ".join(str(r["k"]) for r in x), " ".join("%.2f" % (r["I"] / r["Ik"]) for r in x)))
    if ver:
        print("      (gate's EA4 rho_obj at V = 8, 16, 64: %s)" % " ".join("%.3f" % ver["EA4"]["by_V"][str(v)]["rho_obj"] for v in (8, 16, 64)))
    print("\nWhat this does not show: why symbols go unused, that a code using them would be learned, or anything about CIFAR-10 (whose runs record only the number of symbols used).")


if __name__ == "__main__":
    main()
