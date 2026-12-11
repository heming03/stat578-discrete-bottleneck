"""Post hoc description of block E10 (written 2026-11-26 while the block was running, before any of its results was read; nothing here is a registered rule).

    python posthoc_e10_cells.py [--root DIR] > runs_core/posthoc_e10_cells.txt          (CPU, a few minutes: the best k-symbol codes of section C; no GPU, no network)

A. every cell and arm, per seed: class bits B, symbols used k on the 5,184 clean states, H(M), I(M; b), H(M | b) = H(M) - I(M; b) (the part of the word that depends on what the other view does not share), rho_obj,
   the word's shares of class, colour and position, the game's test accuracy;
B. paired differences R - B and P - B (95% t intervals);
C. the decomposition of the shortfall, rho_obj = (I_k / I_V) x (I / I_k), with I_k the best k-symbol code (synth_theory.best_code, 10 random starts besides the structured and separable ones);
D. the dynamics: symbols used on 6,000 evaluation states, the class share of the word and the backbone's class bits along training (means over seeds);
E. the revival events: symbols revived per run, the last step at which one was, and whether the codebook of the last event survived to the end;
F. the same cells in block E7 (seeds 60-64), for comparison with arm B.
"""
import argparse
import json
import math
import os

import numpy as np
import torch

import synth_data as S
import synth_theory as T
import synth10_gate as G
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))


def entropy(codes):
    _, c = np.unique(codes, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def records(root, th):
    out = {}
    for w, V in G.CELLS:
        for arm in ("B", "R", "P"):
            if arm == "P" and (w, V) not in G.P_CELLS:
                continue
            c = G.cell(root, th, w, V, arm)
            if c is None:
                continue
            for s, m in zip(G.SEEDS, c):
                nm = G.name(w, V, arm, s)
                r = L.rec(root, nm)
                codes = np.load(os.path.join(root, "runs_synth", nm, "codes.npy"))
                m.update(H=entropy(codes), acc=r["game"]["acc"], eps=r["eps"], rec=r, name=nm)
                m["HgB"] = m["H"] - m["I"]
            out[(w, V, arm)] = c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--cache", default=os.path.join(HERE, "runs_core", "posthoc_e10_opt.json"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    th = G.theory(a.root)
    R = records(a.root, th)
    print("POST HOC description of block E10 (written before its results were read)\n")
    print("A. Every cell and arm (means over the five seeds; per seed B and k)")
    for (w, V, arm), c in R.items():
        f = lambda key: float(np.mean([x[key] for x in c]))
        print("  %-3s V=%-4d %s  B %5.2f [%s]  k %6.1f [%s]  H %5.2f  I %5.2f  H(M|b) %5.2f  rho %.3f  phi class %.2f colour %.2f pos %.2f  game acc %.4f" % (
            w, V, arm, f("B"), " ".join("%.2f" % x["B"] for x in c), f("k"), " ".join("%d" % x["k"] for x in c), f("H"), f("I"), f("HgB"), f("rho"),
            float(np.mean([x["phi"]["shape"] for x in c])), float(np.mean([x["phi"]["colour"] for x in c])), float(np.mean([x["phi"]["pos"] for x in c])), f("acc")))
    print("\nB. Paired differences against arm B (mean [95% t interval])")
    for w, V in G.CELLS:
        for arm in ("R", "P"):
            if (w, V, arm) not in R or (w, V, "B") not in R:
                continue
            parts = []
            for key in ("B", "k", "H", "I", "HgB", "rho", "acc"):
                m, lo, hi = L.ci([x[key] - y[key] for x, y in zip(R[(w, V, arm)], R[(w, V, "B")])])
                parts.append("%s %+.3f [%+.3f, %+.3f]" % (key, m, lo, hi))
            m, lo, hi = L.ci([x["phi"]["shape"] - y["phi"]["shape"] for x, y in zip(R[(w, V, arm)], R[(w, V, "B")])])
            parts.append("phi class %+.3f [%+.3f, %+.3f]" % (m, lo, hi))
            print("  %s V=%d %s-B: " % (w, V, arm) + "; ".join(parts))
    print("\nC. rho_obj = (I_k / I_V) x (I / I_k): the ceiling set by the number of symbols used and the assignment among them (means over seeds)")
    cache = json.load(open(a.cache)) if os.path.exists(a.cache) else {}

    def best(eps, V):
        key = json.dumps([[round(float(eps[f]), 6) for f in S.FACTORS], V])
        if key not in cache:
            cache[key] = float(T.best_code(S.SIZE_LIST, T.effective_eps(eps), V, restarts=10, seed=0)[2])
            json.dump(cache, open(a.cache, "w"))
        return cache[key]

    for (w, V, arm), c in R.items():
        IV = th["worlds"][w]["per_V"][str(V)]["I_opt"]
        ceil, used = [], []
        for x in c:
            Ik = min(max(best(x["eps"], x["k"]), x["I"]), max(IV, x["I"]))
            ceil.append(Ik / max(IV, x["I"]))
            used.append(x["I"] / Ik)
        print("  %-3s V=%-4d %s  rho %.3f = ceiling %.3f x rho_used %.3f" % (w, V, arm, float(np.mean([x["rho"] for x in c])), float(np.mean(ceil)), float(np.mean(used))))
    print("\nD. Along training (means over seeds): step: symbols used on 6,000 evaluation states / class share of the word / class bits of the backbone")
    for w, V in G.CELLS:
        for arm in ("B", "R"):
            if (w, V, arm) not in R:
                continue
            c = R[(w, V, arm)]
            steps = sorted({d["step"] for x in c for d in x["rec"]["dynamics"] if "word" in d})
            parts = []
            for st in steps:
                ds = [next((d for d in x["rec"]["dynamics"] if d["step"] == st and "word" in d), None) for x in c]
                if any(d is None for d in ds):
                    continue
                parts.append("%d: %.0f/%.2f/%.2f" % (st, np.mean([d["word"]["used"] for d in ds]), np.mean([d["word"]["mi_frac"]["shape"] for d in ds]), np.mean([d["sender"]["shape"] for d in ds])))
            print("  %-3s V=%-4d %s  " % (w, V, arm) + "  ".join(parts))
    print("\nE. Revival events (arm R): per seed: symbols revived in all, last step with a revival, symbols in use on the clean states just after the last event and at the end")
    for w, V in G.CELLS:
        if (w, V, "R") not in R:
            continue
        parts = []
        for x in R[(w, V, "R")]:
            ev = x["rec"]["revival"]["events"]
            last_rev = max([e["step"] for e in ev if e["revived"] > 0], default=0)
            last_clean = next((e.get("clean_used_after") for e in reversed(ev) if e.get("clean_used_after") is not None), None)
            parts.append("%d (last %d; clean %s -> %d)" % (x["rec"]["revival"]["revived_total"], last_rev, "-" if last_clean is None else "%d" % last_clean, x["k"]))
        print("  %-3s V=%-4d " % (w, V) + " | ".join(parts))
    print("\nF. The same cells in block E7 (seeds 60-64; the recipe of arm B)")
    for w, V in G.CELLS:
        vals = []
        for s in range(60, 65):
            nm = "syn7_%s_s_V%d_s%d" % (w, V, s)
            r = L.rec(a.root, nm)
            p = os.path.join(a.root, "runs_synth", nm, "codes.npy")
            if r is None or not os.path.exists(p):
                vals = None
                break
            vals.append((r["sender"]["shape"]["bits"], int(np.unique(np.load(p)).size)))
        if vals:
            print("  %-3s V=%-4d E7: B %.2f  k %.1f%s" % (w, V, np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals]),
                                                      "   | E10 arm B: B %.2f  k %.1f" % (np.mean([x["B"] for x in R[(w, V, "B")]]), np.mean([x["k"] for x in R[(w, V, "B")]])) if (w, V, "B") in R else ""))
        else:
            print("  %-3s V=%-4d E7: not run" % (w, V))


if __name__ == "__main__":
    main()
