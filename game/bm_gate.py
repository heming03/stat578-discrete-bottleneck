"""Block BM of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block BM"), applied mechanically.      python bm_gate.py [--root DIR] > runs_core/bm_report.txt     # also writes runs_core/bm_verdict.json

Does the probability that the Sender gives to the symbols it does not send, at the epoch of a push of the balance weight, tell how many of them the push brings into use?  Block BW found that a push of the balance
weight to 0.3 brings about 51 new symbols into use at epoch 5 (block BT's late pulse), 33 at epoch 10, 5 at epoch 25 and none at epoch 50 (full augmentation), and, post hoc, 27 at epoch 25 under crop-and-flip.  The
usage-balance loss V * sum_v f_v P_v has no gradient on the probability of a symbol that no image of the batch uses (f_v = 0) except through the softmax of the images that do, where the push on that symbol's logit
is proportional to its own probability.  Inputs: bm_stats.npz (bm_export.py: for the Sender after the epoch of the push of the 28 runs of block BW and of block BT's late pulse, on the 10,000 clean test images, the
mean softmax probability of each of the 128 symbols), the stored symbols of bw_codes.npz and bt_codes.npz.
Notation.  N(run) = the symbols that no test image gets after the epoch P of the push (stored symbols); s(u) = log10 of the mean over the 10,000 images of the softmax probability of u at that epoch; m(run) = the median
of s over N(run); births(run) = the symbols in use at the end that are in N(run).
  BM0  pipeline (needs all 28 snapshots): for every snapshot the symbol counts of the recomputed argmax differ from the stored symbols' by at most 20 images in all (L1) and the sets of symbols in use differ
       by at most one symbol.  A failure voids BM1-BM5.
  BM1  the probability of the unused symbols falls with the epoch of the push (full augmentation, pushes at epochs 5, 10, 25, 50): the cell means of m are strictly decreasing in P, the mean of m at epoch 5
       exceeds that at epoch 50 by at least 2.0 (two orders of magnitude), and every run of epoch 5 has a larger m than every run of epoch 50.
  BM2  within a run it ranks the symbols that a push brings into use: in the five full runs with the push at epoch 10, the area under the ROC curve of s for 'born' among N(run) has a mean >= 0.85 and a minimum >= 0.75.
  BM3  at the same epoch the crop-and-flip Sender's unused symbols are more probable than the full Sender's: at epoch 25, every one of the three crop runs has a larger m than every one of the five full runs.
  BM4  across the 28 runs the Spearman correlation of births and m is >= 0.80.
  BM5  a threshold fitted at one epoch predicts the others: c* = the threshold on s (grid -15.00 ... 0.00 in steps of 0.05; the lower median of the minimisers) that minimises sum |n(c) - births| over the five full
       runs with the push at epoch 10, n(c) = the number of symbols of N(run) with s > c; for each of the full cells of epochs 5, 25 and 50, |the mean of n(c*) - the mean of births| <= 10 symbols.
  BM-D descriptive: per cell m, the largest s, the smallest logit margin, the AUCs, n(c*) of every cell including crop-and-flip, and the correlation.
A missing snapshot makes every rule INCOMPLETE; the gate stops on a run whose stored arguments are not those of its cell, and refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import numpy as np

import bt_gate as B
import bw_gate as W
import cb_gate as CB
import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
V = 128
GRID = [k / 20.0 for k in range(-300, 1)]
PIPE_L1, PIPE_SETS, DROP, AUC_MEAN, AUC_MIN, RHO, HOLD = 20, 1, 2.0, 0.85, 0.75, 0.80, 10.0
RULES = ["BM0", "BM1", "BM2", "BM3", "BM4", "BM5"]
STATS = ("count", "log10_pmean", "log10_pmax", "margin_min")


def population():
    """the 28 runs: the late pulse of block BT (push at epoch 5, both policies, seeds 0-4) and the cells of block BW"""
    pop = []
    for pol in B.POLICIES:
        for s in B.SEEDS:
            pop.append(dict(run=B.name(pol, "lp", s), pol=pol, P=5, src="bt", want=dict(B.FIXED, balance=0.01, balance_to=0.3, seed=s)))
    for pol, p, seeds in W.CELLS:
        for s in seeds:
            pop.append(dict(run=W.name(pol, p, s), pol=pol, P=p, src="bw", want=dict(W.FIXED, balance=0.01, balance_to=0.3, balance_switch=p, seed=s)))
    return pop


def ranks(x):
    """average ranks, 1-based"""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        out[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return out


def auc(score, label):
    """P(a random born symbol has a larger score than a random one that stayed unused), ties 0.5; None if either group is empty"""
    label = np.asarray(label, bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = ranks(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def n_above(s, c):
    return int((np.asarray(s) > c).sum())


def fit_threshold(runs):
    errs = [sum(abs(n_above(r["s"], c) - r["births"]) for r in runs) for c in GRID]
    best = min(errs)
    idx = [i for i, e in enumerate(errs) if e == best]
    return GRID[idx[(len(idx) - 1) // 2]], float(best)


def load(root):
    st = os.path.join(root, "runs_core", "stability")
    z = {}
    for key, fn in (("bt", "bt_codes.npz"), ("bw", "bw_codes.npz"), ("stats", "bm_stats.npz")):
        z[key] = np.load(os.path.join(st, fn), allow_pickle=False) if os.path.exists(os.path.join(st, fn)) else None
    runs = []
    for r in population():
        CB.check_args(root, r["run"], r["want"], r["pol"])
        p = str(r["P"])
        zc, zs = z[r["src"]], z["stats"]
        codes = {e: (zc["%s:%s" % (r["run"], e)].astype(int) if zc is not None and "%s:%s" % (r["run"], e) in zc.files else None) for e in (p, "final")}
        stats = {k: (np.asarray(zs["%s:%s:%s" % (r["run"], p, k)], float) if zs is not None and "%s:%s:%s" % (r["run"], p, k) in zs.files else None) for k in STATS}
        r["ok"] = codes[p] is not None and codes["final"] is not None and all(x is not None for x in stats.values())
        if r["ok"]:
            used_push, used_end = set(np.unique(codes[p]).tolist()), set(np.unique(codes["final"]).tolist())
            unused = np.array(sorted(set(range(V)) - used_push), int)
            born = np.array([u in used_end for u in unused.tolist()], bool)
            s = stats["log10_pmean"][unused]
            r.update(s=s, born=born, births=int(born.sum()), m=float(np.median(s)), best=float(s.max()), margin=float(np.median(stats["margin_min"][unused])),
                     l1=float(np.abs(stats["count"] - np.bincount(codes[p], minlength=V)).sum()), symdiff=len(used_push ^ set(np.nonzero(stats["count"] > 0)[0].tolist())))
        runs.append(r)
    return runs


def decide(root):
    runs = load(root)
    by = {}
    for r in runs:
        by.setdefault((r["pol"], r["P"]), []).append(r)
    v = {}
    if not all(r["ok"] for r in runs):
        for k in RULES:
            v[k] = L.inc("%d of %d snapshots are complete" % (sum(r["ok"] for r in runs), len(runs)))
        v["BM-D"] = {"status": "DESCRIPTIVE", "cells": {}}
        v["may_claim"], v["never_claim"] = [], never()
        return v
    l1, sd = max(r["l1"] for r in runs), max(r["symdiff"] for r in runs)
    v["BM0"] = {"status": "SUPPORTED" if (l1 <= PIPE_L1 and sd <= PIPE_SETS) else "REFUTED", "largest_l1": l1, "largest_symbol_set_difference": sd, "thresholds": [PIPE_L1, PIPE_SETS]}

    def gated(fn):
        r = fn()
        return r if v["BM0"]["status"] == "SUPPORTED" else {"status": "VOID", "why": "the pipeline check BM0 failed", "would_be": r}

    cell = lambda pol, p: by[(pol, p)]
    m = {p: [r["m"] for r in cell("full", p)] for p in (5, 10, 25, 50)}
    means = {p: float(np.mean(x)) for p, x in m.items()}

    def order():
        ordered = means[5] > means[10] > means[25] > means[50]
        fall = means[5] - means[50]
        sep = min(m[5]) > max(m[50])
        return {"status": "SUPPORTED" if (ordered and fall >= DROP and sep) else "REFUTED", "cell_means": {str(p): means[p] for p in means}, "fall_5_to_50": fall, "strictly_decreasing": bool(ordered),
                "separated": bool(sep), "threshold": DROP, "per_run": {str(p): m[p] for p in m}}

    def ranking():
        a = [auc(r["s"], r["born"]) for r in cell("full", 10)]
        if any(x is None for x in a):
            return L.inc("a run with the push at epoch 10 has no born symbol or no symbol that stayed unused")
        return {"status": "SUPPORTED" if (np.mean(a) >= AUC_MEAN and min(a) >= AUC_MIN) else "REFUTED", "auc": a, "mean": float(np.mean(a)), "min": float(min(a)), "thresholds": [AUC_MEAN, AUC_MIN]}

    def crop_full():
        c, f = [r["m"] for r in cell("crop", 25)], [r["m"] for r in cell("full", 25)]
        return {"status": "SUPPORTED" if min(c) > max(f) else "REFUTED", "m_crop": c, "m_full": f}

    def pooled():
        rho = spearman([r["births"] for r in runs], [r["m"] for r in runs])
        if rho is None:
            return L.inc("births or m constant across the 28 runs")
        return {"status": "SUPPORTED" if rho >= RHO else "REFUTED", "spearman": rho, "threshold": RHO, "n": len(runs)}

    def threshold():
        c, err = fit_threshold(cell("full", 10))
        diffs = {}
        for p in (5, 25, 50):
            pred = [n_above(r["s"], c) for r in cell("full", p)]
            diffs[str(p)] = {"predicted": pred, "births": [r["births"] for r in cell("full", p)], "difference_of_means": float(np.mean(pred) - np.mean([r["births"] for r in cell("full", p)]))}
        return {"status": "SUPPORTED" if all(abs(d["difference_of_means"]) <= HOLD for d in diffs.values()) else "REFUTED", "c_star": c, "fit_error_epoch10": err, "cells": diffs, "tolerance": HOLD}

    v["BM1"], v["BM2"], v["BM3"], v["BM4"], v["BM5"] = gated(order), gated(ranking), gated(crop_full), gated(pooled), gated(threshold)
    c_star = fit_threshold(cell("full", 10))[0]
    desc = {"status": "DESCRIPTIVE", "c_star": c_star, "cells": {}}
    for (pol, p), rs in sorted(by.items(), key=lambda kv: (kv[0][0] != "full", kv[0][1])):
        desc["cells"]["%s_p%d" % (pol, p)] = {"m": [r["m"] for r in rs], "best_s": [r["best"] for r in rs], "median_margin": [r["margin"] for r in rs], "births": [r["births"] for r in rs],
                                              "unused": [len(r["s"]) for r in rs], "auc": [auc(r["s"], r["born"]) for r in rs], "n_at_c_star": [n_above(r["s"], c_star) for r in rs]}
    v["BM-D"] = desc
    v["may_claim"], v["never_claim"] = claims(v), never()
    return v


def never():
    return ["that the probability of the unused symbols causes the window to close: no run changed it (an intervention on the unused symbols' rows of the head would be the test)",
            "anything about the training views: the probabilities are measured on the 10,000 clean test images", "anything beyond these 28 Senders, CIFAR-10, V = 128 and a push to weight 0.3", "a mechanism"]


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["BM1"] == "SUPPORTED":
        out.append("the probability that the Sender gives to a symbol it does not send falls by at least two orders of magnitude between epochs 5 and 50, in step with the shrinking reach of a push")
    elif st["BM1"] == "REFUTED":
        out.append("the probability of the unused symbols is not shown to fall steadily with the epoch of the push")
    if st["BM2"] == "SUPPORTED":
        out.append("within a run, the symbols that a push at epoch 10 brings into use are the ones that already had the larger probability (ranking by the probability separates them well)")
    elif st["BM2"] == "REFUTED":
        out.append("the probability at the push does not rank well which unused symbols a push at epoch 10 brings into use")
    if st["BM3"] == "SUPPORTED":
        out.append("at the same epoch the crop-and-flip Sender's unused symbols are more probable than the full Sender's, as its reach is larger")
    elif st["BM3"] == "REFUTED":
        out.append("the larger reach of the push at epoch 25 under crop-and-flip does not go with a larger probability of its unused symbols in every run")
    if st["BM4"] == "SUPPORTED":
        out.append("across the 28 runs the number of births follows the median probability of the unused symbols")
    elif st["BM4"] == "REFUTED":
        out.append("across the 28 runs the number of births is not shown to follow the median probability of the unused symbols")
    if st["BM5"] == "SUPPORTED":
        out.append("one threshold on that probability, fitted to the pushes at epoch 10, predicts the births of the pushes at epochs 5, 25 and 50 within 10 symbols")
    elif st["BM5"] == "REFUTED":
        out.append("one threshold fitted to the pushes at epoch 10 does not predict the births of all of the pushes at epochs 5, 25 and 50 within 10 symbols")
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK BM OF THE PRE-REGISTRATION (the probability of the unused symbols at the push epoch), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    cells = v["BM-D"].get("cells") or {}
    if cells:
        out += ["", "BM-D, per cell (means over runs): m = median over the unused symbols of log10 of the mean probability; best = the largest such value; margin = median over the unused symbols of the smallest logit",
                "gap to the top logit; births; AUC (mean over the runs where defined); n(c*) = symbols above the threshold fitted to the full pushes at epoch 10 (c* = %.2f)" % v["BM-D"]["c_star"]]
        for key, c in cells.items():
            a = [x for x in c["auc"] if x is not None]
            out.append("  %-10s m %7.2f  best %7.2f  margin %6.2f  births %5.1f  AUC %s  n(c*) %5.1f   unused %5.1f" % (key, np.mean(c["m"]), np.mean(c["best_s"]), np.mean(c["median_margin"]), np.mean(c["births"]),
                       "%.3f" % np.mean(a) if a else "  -  ", np.mean(c["n_at_c_star"]), np.mean(c["unused"])))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "bm_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()
