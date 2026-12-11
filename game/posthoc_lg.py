"""POST HOC (after the LG gate had been read; descriptive).   python posthoc_lg.py > runs_core/posthoc_lg.txt       (also runs_core/posthoc_lg.json)

(1) The vocabulary in use: the sets of symbols the Sender uses on the 10,000 clean test images after epochs 4, 10 (lg_codes_early.npz, exported after the gate), 25, 26, 50 and at the end (lg_codes.npz), per run.
(2) How many images keep their symbol from epoch 25 to 26 and from 50 to the end.
(3) The agreement (ARI) of consecutive snapshots against the step size of the epoch between them (lg_pairs_*.json, metrics.csv).
(4) Images whose symbol changes between two memory layouts of the same weights (the audit's memory_format_flip).
(5) The probe, the word's class information and the symbols used after epoch 50 and at the end, by arm, and the untrained backbones' probe.
"""
import collections
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.join(HERE, "runs_core", "stability")
ARMS = collections.OrderedDict([("FFr", range(5, 10)), ("CCr", range(5, 10)), ("FCr", range(5, 10)), ("CFr", range(5, 10)), ("FF", range(3)), ("CC", range(3)), ("full_b0.3", range(3))])
SNAPS = ("4", "10", "25", "26", "50", "final")
PAIRS = {"25-26": 25, "49-50": 49, "50-51": 50, "51-52": 51, "75-76": 75, "98-99": 98, "99-final": 99}   # pair -> index of the epoch between them in metrics.csv


def run_name(arm, s):
    return "lg_V128_%s_s%d" % (arm, s)


def audit(arm, s):
    return json.load(open(os.path.join(ST, run_name(arm, s) + ".json")))


def main():
    late = np.load(os.path.join(ST, "lg_codes.npz"), allow_pickle=False)
    early = np.load(os.path.join(ST, "lg_codes_early.npz"), allow_pickle=False)
    codes = lambda run, e: (early if e in ("4", "10") else late)["%s:%s" % (run, e)]
    out = {"vocab": {}, "keep": {}, "pairs": [], "flip": {}, "cells": {}}
    print("POST HOC, block LG")
    print("(1) symbols in use per run after epochs %s; new = first used after epoch 4; gone = used at epoch 4, not at the end" % ", ".join(SNAPS))
    for arm, seeds in ARMS.items():
        rows = []
        for s in seeds:
            sets = {e: set(np.unique(codes(run_name(arm, s), e)).tolist()) for e in SNAPS}
            for e in SNAPS:
                assert len(sets[e]) == audit(arm, s)["per_checkpoint"][e]["used"], (arm, s, e)
            later = set().union(*(sets[e] for e in SNAPS[1:]))
            rows.append({"used": [len(sets[e]) for e in SNAPS], "new": len(later - sets["4"]), "gone": len(sets["4"] - sets["final"]),
                         "identical_all_six": all(sets[e] == sets["4"] for e in SNAPS), "gone_before_50": len(sets["4"] - sets["50"])})
        out["vocab"][arm] = rows
        print("  %-10s %s   new %s   gone %s   same set at all six: %d/%d" % (arm, " ".join("/".join(str(u) for u in r["used"]) for r in rows), " ".join(str(r["new"]) for r in rows),
                                                                       " ".join(str(r["gone"]) for r in rows), sum(r["identical_all_six"] for r in rows), len(rows)))
    plain = [r for a, rows in out["vocab"].items() if a != "full_b0.3" for r in rows]
    out["summary"] = {"runs_w001": len(plain), "runs_w001_with_new": sum(r["new"] > 0 for r in plain), "runs_w001_same_set": sum(r["identical_all_six"] for r in plain),
                      "cfr_gone_before_50": [r["gone_before_50"] for r in out["vocab"]["CFr"]]}
    print("  at weight 0.01: %d runs, %d with a symbol first used after epoch 4, %d with the same set at all six snapshots; CFr symbols gone by epoch 50: %s" % (
        out["summary"]["runs_w001"], out["summary"]["runs_w001_with_new"], out["summary"]["runs_w001_same_set"], out["summary"]["cfr_gone_before_50"]))
    print("(2) share of test images with the same symbol (percent), arm means: 25 -> 26 and 50 -> end")
    for arm, seeds in ARMS.items():
        a = [100 * float((codes(run_name(arm, s), "25") == codes(run_name(arm, s), "26")).mean()) for s in seeds]
        b = [100 * float((codes(run_name(arm, s), "50") == codes(run_name(arm, s), "final")).mean()) for s in seeds]
        out["keep"][arm] = {"25-26": float(np.mean(a)), "50-final": float(np.mean(b))}
        print("  %-10s %5.1f  %5.1f" % (arm, np.mean(a), np.mean(b)))
    print("  range over arms, 25 -> 26: %.1f to %.1f" % (min(v["25-26"] for v in out["keep"].values()), max(v["25-26"] for v in out["keep"].values())))
    print("(3) ARI of consecutive snapshots (arm means) and the step size of the epoch between them")
    for arm, seeds in ARMS.items():
        for pair, idx in PAIRS.items():
            ari = [json.load(open(os.path.join(ST, "lg_pairs_%s.json" % run_name(arm, s))))[pair]["ari"] for s in seeds]
            lr = [{int(r["epoch"]): float(r["lr"]) for r in csv.DictReader(open(os.path.join(HERE, "runs", run_name(arm, s), "metrics.csv")))}[idx] for s in seeds]
            out["pairs"].append({"arm": arm, "pair": pair, "ari": float(np.mean(ari)), "lr": float(np.mean(lr))})
    for lab, keep in (("step size >= 1.6e-4", lambda x: x >= 1.6e-4), ("step size <= 5e-6", lambda x: x <= 5e-6), ("between", lambda x: 5e-6 < x < 1.6e-4)):
        sel = [p for p in out["pairs"] if keep(p["lr"])]
        out.setdefault("lr_ranges", {})[lab] = {"n": len(sel), "min": min((p["ari"] for p in sel), default=None), "max": max((p["ari"] for p in sel), default=None)}
        print("  %-20s %3d pairs, ARI %s" % (lab, len(sel), "-" if not sel else "%.3f to %.3f" % (min(p["ari"] for p in sel), max(p["ari"] for p in sel))))
    for pair in ("49-50", "50-51"):
        sel = [p["ari"] for p in out["pairs"] if p["pair"] == pair and p["arm"] in ("FFr", "CCr", "FCr", "CFr")]
        print("  restart arms, %s: ARI %.3f to %.3f" % (pair, min(sel), max(sel)))
    flips = [audit(arm, s)["per_checkpoint"][e]["memory_format_flip"] for arm, seeds in ARMS.items() for s in seeds for e in ("25", "26", "49", "50", "51", "75", "99", "final")]
    out["flip"] = {"median_percent": 100 * float(np.median(flips)), "max_percent": 100 * float(np.max(flips)), "n": len(flips)}
    print("(4) same weights, two memory layouts: median %.3f%% of images change, at most %.3f%% (%d run-snapshots)" % (out["flip"]["median_percent"], out["flip"]["max_percent"], out["flip"]["n"]))
    floor = float(np.mean([json.load(open(os.path.join(HERE, "runs", "floor_s%d" % s, "readouts.json")))["sender"]["linear"]["acc"] for s in range(5)]))
    floor = floor * 100 if floor <= 1 else floor
    out["untrained_probe"] = floor
    print("(5) arm means after epoch 50 and at the end: probe (%%), the word's class information (bit), symbols used; untrained backbones' probe %.2f" % floor)
    for arm, seeds in ARMS.items():
        cell = {}
        for e in ("50", "final"):
            cs = [audit(arm, s)["per_checkpoint"][e] for s in seeds]
            cell[e] = {"probe": 100 * float(np.mean([c["probe"]["linear_acc"] for c in cs])), "class": float(np.mean([c["excess_mi_bits"]["class"] for c in cs])),
                       "saturation": float(np.mean([c["excess_mi_bits"]["saturation"] for c in cs])), "used": float(np.mean([c["used"] for c in cs]))}
        out["cells"][arm] = cell
        print("  %-10s probe %.2f -> %.2f   class %.3f -> %.3f   saturation %.3f -> %.3f   used %.1f -> %.1f" % (arm, cell["50"]["probe"], cell["final"]["probe"], cell["50"]["class"],
              cell["final"]["class"], cell["50"]["saturation"], cell["final"]["saturation"], cell["50"]["used"], cell["final"]["used"]))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_lg.json"), "w"), indent=1)
    paper_table(out)


def paper_table(out):
    """report/paper/tab_lg.tex: per arm, after epoch 50 and at the end, from the numbers above and the ARI of the codes after epochs 25 and 26"""
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    names = {"FFr": "full, restart", "CCr": "crop, restart", "FCr": r"full $\to$ crop", "CFr": r"crop $\to$ full", "FF": "full", "CC": "crop", "full_b0.3": "full, weight 0.3"}
    rows = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{symbols used} & \multicolumn{2}{c}{word: class (bit)} & \multicolumn{2}{c}{word: saturation (bit)} & \multicolumn{2}{c}{probe (\%)} \\",
            r"curriculum & ep.~50 & end & ep.~50 & end & ep.~50 & end & ep.~50 & end \\", r"\midrule"]
    for arm in ARMS:
        c = out["cells"][arm]
        rows.append("%s & %.1f & %.1f & %.2f & %.2f & %.2f & %.2f & %.1f & %.1f \\\\" % (names[arm], c["50"]["used"], c["final"]["used"], c["50"]["class"], c["final"]["class"],
                    c["50"]["saturation"], c["final"]["saturation"], c["50"]["probe"], c["final"]["probe"]))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_lg.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
