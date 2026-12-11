"""POST HOC (written after the BM gate had been read; descriptive, changes no rule).      python posthoc_bm.py > runs_core/posthoc_bm.txt      (also runs_core/posthoc_bm.json)

Block BM asked whether the mean probability that the Sender gives to a symbol it does not send, at the epoch of a push of the balance weight, orders, ranks and predicts what the push reaches.  It ordered (BM1, BM4)
and did not rank (BM2) or explain the crop-and-flip cell (BM3), and one threshold did not transfer (BM5).  Here, for every run of the 28:
(1) the probability itself (median over the unused symbols of the mean probability, and the largest of them) in linear units, and the number of unused symbols;
(2) two other symbol-level scores for 'born' at the push, as AUCs per run: the largest probability that the symbol gets on any one image (log10_pmax) and the smallest gap between the top logit and the symbol's logit
    (margin_min, negated), next to the registered score (log10_pmean);
(3) the threshold on s that would reproduce each run's births (the largest c with at least as many symbols above it as births), by cell: whether a common threshold could exist;
(5) the correlation of BM4 split into the part between the six cells and the part within them;
(4) a back-of-envelope number, NOT a measurement of the optimiser: the first-order push of the balance loss on the bias of the median unused symbol at weight 0.3, w * V * sum_v f_v^2 * pbar, where f_v is the share
    of the test images that get symbol v, set beside Adam's epsilon (1e-8).  It is a hypothesis to be tested by an intervention, not a result.
"""
import json
import os

import numpy as np

import bm_gate as G

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-8
W, V = 0.3, 128


def birth_matching_threshold(s, births):
    """the largest grid threshold c with n(c) >= births (None when there are no births)"""
    if births == 0:
        return None
    ok = [c for c in G.GRID if G.n_above(s, c) >= births]
    return max(ok) if ok else None


def main():
    runs = G.load(HERE)
    st = np.load(os.path.join(HERE, "runs_core", "stability", "bm_stats.npz"), allow_pickle=False)
    z = {"bt": np.load(os.path.join(HERE, "runs_core", "stability", "bt_codes.npz"), allow_pickle=False), "bw": np.load(os.path.join(HERE, "runs_core", "stability", "bw_codes.npz"), allow_pickle=False)}
    out = {"runs": {}, "cells": {}}
    print("POST HOC, block BM (descriptive; the registered rules and their verdicts are in bm_report.txt)")
    print("(1)-(4) per run: births; unused symbols; median and largest mean probability of the unused symbols (linear); AUC of three scores for 'born'; the threshold that would reproduce the births; the push of the balance loss")
    cells = {}
    for r in runs:
        run, P = r["run"], str(r["P"])
        cp = z[r["src"]]["%s:%s" % (run, P)].astype(int)
        unused = np.setdiff1d(np.arange(128), cp)
        pmax = st["%s:%s:log10_pmax" % (run, P)][unused]
        marg = st["%s:%s:margin_min" % (run, P)][unused]
        cnt = st["%s:%s:count" % (run, P)].astype(float)
        share = float(((cnt / cnt.sum()) ** 2).sum())
        row = {"births": r["births"], "unused": int(len(unused)), "median_pbar": float(10 ** r["m"]), "largest_pbar": float(10 ** r["best"]), "auc_pmean": G.auc(r["s"], r["born"]), "auc_pmax": G.auc(pmax, r["born"]),
               "auc_neg_margin": G.auc(-marg, r["born"]), "reproducing_threshold": birth_matching_threshold(r["s"], r["births"]), "same_symbol_share": share,
               "push_over_epsilon": float(W * V * share * 10 ** r["m"] / EPS)}
        out["runs"][run] = row
        cells.setdefault((r["pol"], r["P"]), []).append(row)
        f = lambda x, fmt: "  -  " if x is None else fmt % x
        print("  %-22s births %3d of %3d  median pbar %.1e  largest %.1e  AUC mean/max/margin %s %s %s  c_repro %s  push/eps %.2g" % (run, row["births"], row["unused"], row["median_pbar"], row["largest_pbar"],
              f(row["auc_pmean"], "%.2f"), f(row["auc_pmax"], "%.2f"), f(row["auc_neg_margin"], "%.2f"), f(row["reproducing_threshold"], "%.2f"), row["push_over_epsilon"]))
    print("\ncell means (over the runs where defined)")
    print("  %-10s %7s %9s %9s %8s %8s %8s %12s %10s" % ("cell", "births", "median p", "largest p", "AUCmean", "AUCmax", "AUCmarg", "c_repro", "push/eps"))
    for (pol, p), rows in sorted(cells.items(), key=lambda kv: (kv[0][0] != "full", kv[0][1])):
        mean = lambda key: (None if all(x[key] is None for x in rows) else float(np.mean([x[key] for x in rows if x[key] is not None])))
        c = {k: mean(k) for k in ("births", "median_pbar", "largest_pbar", "auc_pmean", "auc_pmax", "auc_neg_margin", "reproducing_threshold", "push_over_epsilon")}
        out["cells"]["%s_p%d" % (pol, p)] = c
        g = lambda x, fmt: "   -   " if x is None else fmt % x
        print("  %-10s %7.1f %9.1e %9.1e %8s %8s %8s %12s %10.2g" % ("%s_p%d" % (pol, p), c["births"], c["median_pbar"], c["largest_pbar"], g(c["auc_pmean"], "%.2f"), g(c["auc_pmax"], "%.2f"), g(c["auc_neg_margin"], "%.2f"),
              g(c["reproducing_threshold"], "%.2f"), c["push_over_epsilon"]))
    # (5) the registered correlation of BM4 (28 runs) split into between cells and within cells
    by = {}
    for r in runs:
        by.setdefault((r["pol"], r["P"]), []).append(r)
    cm = [(np.mean([x["m"] for x in rs]), np.mean([x["births"] for x in rs])) for rs in by.values()]
    rm, rb = [], []
    for rs in by.values():
        m, b = np.array([x["m"] for x in rs]), np.array([x["births"] for x in rs], float)
        if b.std() > 0:
            rm += list(m - m.mean())
            rb += list(b - b.mean())
    out["decomposition"] = {"spearman_28_runs": G.spearman([r["births"] for r in runs], [r["m"] for r in runs]), "spearman_six_cell_means": G.spearman([c[1] for c in cm], [c[0] for c in cm]),
                            "within_cell_pearson_of_residuals": float(np.corrcoef(rm, rb)[0, 1]), "within_cell_n": len(rm)}
    d = out["decomposition"]
    print("\n(5) the registered correlation of births and m over the 28 runs (Spearman %.2f), split: the six cell means %.2f; within the cells (residuals from the cell means, the %d runs of the cells whose births vary, Pearson) %.2f" % (
        d["spearman_28_runs"], d["spearman_six_cell_means"], d["within_cell_n"], d["within_cell_pearson_of_residuals"]))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_bm.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
