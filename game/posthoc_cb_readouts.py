"""POST HOC (written 2026-11-28 after the CB gate had been read; changes no rule): does the channel-by-augmentation interaction of block CB look the same on the other readouts?

    python posthoc_cb_readouts.py [--root DIR] [--tex ../report/paper/tab_cb_readouts.tex] > runs_core/posthoc_cb_readouts.txt

Cells: w = 0.01 (V128_s, crop_V128_s), w = 0.1 and 0.3 (cb_V128_{full,crop}_b{0.1,0.3}_s), continuous (cont_s, crop_cont_s); seeds 0-4; floor_s0-4 = untrained backbones.
For every readout m: I_m(w) = (full_w - crop_w) - (cont - crop_cont), seed by seed with a 95% t interval, and the change I_m(0.01) - I_m(0.3).  The registered measure of block CB is the Sender's
linear probe (rules CB1-CB4); everything else here is descriptive.  Readouts: Sender and Receiver linear, MLP and kNN class probes (percent); linear R^2 of the mean RGB (color_r2) from each backbone;
effective rank; the symbol's class information by a lookup table (nats, lower bound), the number of symbols used and their perplexity.  It also checks, run by run, the training trajectories in
metrics.csv: the symbols used and the game's test accuracy at epochs 4, 9, 19, 49 and 99, and any non-finite loss.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(5)
T975 = {4: 2.776445105, 2: 4.30265273}
CELLS = {("full", "0.01"): "V128_s%d", ("crop", "0.01"): "crop_V128_s%d", ("full", "0.1"): "cb_V128_full_b0.1_s%d", ("crop", "0.1"): "cb_V128_crop_b0.1_s%d",
         ("full", "0.3"): "cb_V128_full_b0.3_s%d", ("crop", "0.3"): "cb_V128_crop_b0.3_s%d", ("full", "cont"): "cont_s%d", ("crop", "cont"): "crop_cont_s%d"}
MEASURES = [("sender linear (registered)", lambda j: 100 * j["sender"]["linear"]["acc"]), ("sender MLP", lambda j: 100 * j["sender"]["mlp"]["acc"]), ("sender kNN", lambda j: 100 * j["sender"]["knn"]),
            ("receiver linear", lambda j: 100 * j["receiver"]["linear"]["acc"]), ("receiver MLP", lambda j: 100 * j["receiver"]["mlp"]["acc"]), ("receiver kNN", lambda j: 100 * j["receiver"]["knn"])]
EXTRA = [("sender color_r2", lambda j: j["sender"]["color_r2"]), ("receiver color_r2", lambda j: j["receiver"]["color_r2"]), ("sender eff_rank", lambda j: j["sender"]["eff_rank"]),
         ("symbol class nats", lambda j: j["symbol"]["nats"]), ("symbols used", lambda j: j["symbol"]["used"]), ("symbol perplexity", lambda j: j["symbol"]["exp_H"])]


def ci(x):
    x = np.asarray(x, float)
    h = T975[len(x) - 1] * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def read(root, run):
    return json.load(open(os.path.join(root, "runs", run, "readouts.json")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--tex", default=None, help="also write the LaTeX table of the readouts here")
    args = p.parse_args()
    root = args.root
    J = {k: [read(root, v % s) for s in SEEDS] for k, v in CELLS.items()}
    floors = [read(root, "floor_s%d" % s) for s in SEEDS]
    print("POST HOC readouts of block CB (descriptive; the registered measure is the Sender's linear probe)")
    print("\n(a) the interaction I(w) = (full_w - crop_w) - (cont - crop_cont), points, per readout [95% t over the five seeds]; last column I(0.01) - I(0.3)")
    for name, f in MEASURES:
        v = {k: np.array([f(j) for j in J[k]]) for k in J}
        inter = {w: v[("full", w)] - v[("crop", w)] - (v[("full", "cont")] - v[("crop", "cont")]) for w in ("0.01", "0.1", "0.3")}
        cells = "  ".join("I(%s) %+6.2f [%+.2f, %+.2f]" % ((w,) + ci(inter[w])) for w in inter)
        print("  %-27s %s  shrink %+6.2f [%+.2f, %+.2f]" % ((name, cells) + ci(inter["0.01"] - inter["0.3"])))
    print("\n(b) cell means (crop and full), with the untrained backbones")
    for name, f in MEASURES:
        fl = np.mean([f(j) for j in floors])
        print("  %-27s untrained %6.2f | " % (name, fl) + " | ".join("%s %s %6.2f" % (k[0], k[1], np.mean([f(j) for j in J[k]])) for k in CELLS))
    for name, f in EXTRA:
        has = {k: all("symbol" in j for j in J[k]) for k in CELLS} if name.startswith("symbol") else {k: True for k in CELLS}
        if name.startswith("symbol"):
            row = " | ".join("%s %s %6.3f" % (k[0], k[1], np.mean([f(j) for j in J[k]])) for k in CELLS if k[1] != "cont" and has[k])
            print("  %-27s %s" % (name, row))
        else:
            fl = np.mean([f(j) for j in floors])
            print("  %-27s untrained %6.3f | " % (name, fl) + " | ".join("%s %s %6.3f" % (k[0], k[1], np.mean([f(j) for j in J[k]])) for k in CELLS))
    print("\n(c) crop-only at w = 0.3 minus w = 0.01, paired: ", end="")
    for name, f in MEASURES[:1] + [MEASURES[3]] + EXTRA[:2] + EXTRA[3:4]:
        d = np.array([f(j) for j in J[("crop", "0.3")]]) - np.array([f(j) for j in J[("crop", "0.01")]])
        print("%s %+.3f [%+.3f, %+.3f]" % ((name,) + ci(d)), end="; ")
    print("\n    full at w = 0.3 minus w = 0.01, paired:      ", end="")
    for name, f in MEASURES[:1] + [MEASURES[3]] + EXTRA[:2] + EXTRA[3:4]:
        d = np.array([f(j) for j in J[("full", "0.3")]]) - np.array([f(j) for j in J[("full", "0.01")]])
        print("%s %+.3f [%+.3f, %+.3f]" % ((name,) + ci(d)), end="; ")
    print("\n\n(e) derived numbers for the report: share of I(0.01) that remains at w = 0.3 (percent, point estimates) per readout; the Sender linear gap full - crop at w = 0.3; clean-test game accuracy (percent) at w = 0.3")
    rem, tab = {}, []
    for name, f in MEASURES:
        v = {k: np.array([f(j) for j in J[k]]) for k in J}
        inter = {w: v[("full", w)] - v[("crop", w)] - (v[("full", "cont")] - v[("crop", "cont")]) for w in ("0.01", "0.1", "0.3")}
        rem[name] = 100 * inter["0.3"].mean() / inter["0.01"].mean()
        tab.append((name, [inter[w].mean() for w in ("0.01", "0.1", "0.3")], ci(inter["0.01"] - inter["0.3"])))
    print("  " + "  ".join("%s %.0f%%" % (k, x) for k, x in rem.items()) + "  | min %.0f%%" % min(rem.values()))
    gap = np.mean([MEASURES[0][1](x) for x in J[("full", "0.3")]]) - np.mean([MEASURES[0][1](x) for x in J[("crop", "0.3")]])
    game = {pol: 100 * np.mean([float(list(csv.DictReader(open(os.path.join(root, "runs", CELLS[(pol, "0.3")] % s, "metrics.csv"))))[-1]["test_acc"]) for s in SEEDS]) for pol in ("full", "crop")}
    print("  gap %.1f points; game full %.1f, crop %.1f" % (gap, game["full"], game["crop"]))
    if args.tex:
        rows = ["% written by game/posthoc_cb_readouts.py --tex (do not edit by hand)", "\\begin{tabular}{lrrrr}\\toprule", "readout & $w=0.01$ & $w=0.1$ & $w=0.3$ & fall $w\\!:0.01\\to0.3$ [95\\% CI]\\\\\\midrule"]
        names = {"sender linear (registered)": "Sender, linear (registered)", "sender MLP": "Sender, MLP", "sender kNN": "Sender, $k$-NN", "receiver linear": "Receiver, linear", "receiver MLP": "Receiver, MLP", "receiver kNN": "Receiver, $k$-NN"}
        for name, ms, (m, lo, hi) in tab:
            rows.append("%s & %.2f & %.2f & %.2f & $%+.2f$ [$%+.2f$, $%+.2f$]\\\\" % ((names[name],) + tuple(ms) + (m, lo, hi)))
        rows.append("\\bottomrule\\end{tabular}")
        open(args.tex, "w").write("\n".join(rows) + "\n")
    print("\n\n(d) trajectories: symbols used and game test accuracy at epochs 4, 9, 19, 49, 99 (0-based, where logged), and non-finite losses")
    for key in [("full", "0.01"), ("crop", "0.01"), ("full", "0.1"), ("crop", "0.1"), ("full", "0.3"), ("crop", "0.3")]:
        for s in SEEDS:
            run = CELLS[key] % s
            rows = list(csv.DictReader(open(os.path.join(root, "runs", run, "metrics.csv"))))
            bad = sum(1 for r in rows if r.get("loss") and not math.isfinite(float(r["loss"])))
            by = {int(r["epoch"]): r for r in rows}

            def at(e, col):
                r = by.get(e)
                if r is None or not r.get(col):
                    near = [k for k in sorted(by) if k <= e and by[k].get(col)]
                    r = by[near[-1]] if near else None
                return "-" if r is None else ("%d" % float(r[col]) if col == "used" else "%.3f" % float(r[col]))

            print("  %-22s rows %3d  non-finite %d  used %s  test_acc %s  final loss %.3f" % (
                run, len(rows), bad, " ".join("%4s" % at(e, "used") for e in (4, 9, 19, 49, 99)), " ".join(at(e, "test_acc") for e in (4, 9, 19, 49, 99)), float(rows[-1]["loss"])))


if __name__ == "__main__":
    main()
