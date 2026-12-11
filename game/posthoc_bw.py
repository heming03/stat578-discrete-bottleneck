"""POST HOC (written after the BW gate had been read; descriptive, changes no rule).      python posthoc_bw.py > runs_core/posthoc_bw.txt      (also runs_core/posthoc_bw.json and report/paper/tab_bw.tex)

(1) Every run of block BW, one line each: the symbols in use after P, P + 5, P + 10 epochs and at the end, births and deaths from epoch P, the Sender's linear probe and the game's test accuracy.
(2) The reach of the push as a function of the epoch of the push: BW (P = 10, 25, 50), BT's late pulse (P = 5), block CB's 0.3 throughout (P = 0) and the recipe (no push), full and crop-and-flip.
(3) The share of the births that had happened five epochs after the push (every cell of BW; block BT's late pulse).
(4) The Sender's probe by push epoch, and the interaction I = (full - crop) - (cont - crop_cont) of the one crop cell of BW (P = 25, seeds 0-2), with the same seeds of the other cells; pairing by seed is in the
    initialisation only, and with three seeds the t interval is wide.
"""
import json
import os

import numpy as np

import bt_gate as B
import bw_gate as W
import cb_gate as CB

HERE = os.path.dirname(os.path.abspath(__file__))


def load_bw():
    return W.load(HERE)


def mean_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    return B.interval(x)


def main():
    D = load_bw()
    BT = B.load(HERE)
    cells = {(pol, w): CB.cell(HERE, pol, w) for pol in B.POLICIES for w in ("0.01", "0.3", "cont")}
    out = {"runs": {}, "reach": {}, "share_after5": {}, "probe_by_push": {}, "crop_p25_interaction": {}}
    print("POST HOC, block BW (descriptive)")
    print("(1) every run: symbols in use after P / P+5 / P+10 epochs and at the end; births and deaths from epoch P; probe (percent); the game's test accuracy")
    for (pol, p, s), d in sorted(D.items(), key=lambda kv: (kv[0][0] != "full", kv[0][1], kv[0][2])):
        run = W.name(pol, p, s)
        u5 = B.used_at(HERE, run, p + 5)
        b = len(d["set_end"] - d["set_push"])
        dth = len(d["set_push"] - d["set_end"])
        out["runs"][run] = {"u_push": d["u_push"], "u_p5": u5, "u_after": d["u_after"], "u_end": d["u_end"], "births": b, "deaths": dth, "probe": d["probe"], "acc": d["acc"]}
        print("  %-22s %5.0f / %5.0f / %5.0f / %5.0f   births %3d  deaths %d   probe %6.2f   acc %.4f" % (run, d["u_push"], u5, d["u_after"], d["u_end"], b, dth, d["probe"], d["acc"]))
    print("(2) the reach of the push by its epoch: symbols in use at the push -> at the end, births (mean [95% t interval] over seeds; the crop cell has three seeds), probe, game accuracy")
    rows = {}
    for pol in B.POLICIES:
        rows[(pol, "none")] = {"u_push": None, "u_end": cells[(pol, "0.01")]["used"], "births": None, "probe": cells[(pol, "0.01")]["probe"], "acc": cells[(pol, "0.01")]["acc"]}
        rows[(pol, 0)] = {"u_push": None, "u_end": cells[(pol, "0.3")]["used"], "births": None, "probe": cells[(pol, "0.3")]["probe"], "acc": cells[(pol, "0.3")]["acc"]}
        lp = [BT[("lp", pol, s)] for s in B.SEEDS]
        rows[(pol, 5)] = {"u_push": [d["u5"] for d in lp], "u_end": [d["u100"] for d in lp], "births": [len(d["setfinal"] - d["set5"]) for d in lp], "probe": [d["probe"] for d in lp], "acc": [d["acc"] for d in lp]}
    for pol, p, seeds in W.CELLS:
        rs = [D[(pol, p, s)] for s in seeds]
        rows[(pol, p)] = {"u_push": [r["u_push"] for r in rs], "u_end": [r["u_end"] for r in rs], "births": [len(r["set_end"] - r["set_push"]) for r in rs], "probe": [r["probe"] for r in rs], "acc": [r["acc"] for r in rs]}
    order = ["none", 50, 25, 10, 5, 0]
    for pol in B.POLICIES:
        for k in order:
            r = rows.get((pol, k))
            if r is None:
                continue
            fm = lambda key, f="%.1f": "-" if r[key] is None else f % np.mean(r[key])
            bs = "-" if r["births"] is None else "%.1f [%.1f, %.1f] n=%d" % (mean_ci(r["births"]) + (len(r["births"]),))
            print("  %-5s push %-5s used %5s -> %5s   births %-30s probe %6s   acc %6s" % (pol, k, fm("u_push"), fm("u_end"), bs, fm("probe", "%.2f"), fm("acc", "%.4f")))
            out["reach"]["%s_%s" % (pol, k)] = {key: (None if r[key] is None else [float(x) for x in np.atleast_1d(r[key])]) for key in r}
    print("(3) births already there five epochs after the push (per run: (u(P+5) - u(P)) / (u(end) - u(P)), only where the end count exceeds the push count by at least 5)")
    for pol, p, seeds in W.CELLS:
        sh = []
        for s in seeds:
            d = D[(pol, p, s)]
            u5 = B.used_at(HERE, W.name(pol, p, s), p + 5)
            if d["u_end"] - d["u_push"] >= 5:
                sh.append((u5 - d["u_push"]) / (d["u_end"] - d["u_push"]))
        out["share_after5"]["%s_P%d" % (pol, p)] = [float(x) for x in sh]
        print("  %-5s P = %-3d %s" % (pol, p, "none with at least 5 births" if not sh else " ".join("%.2f" % x for x in sh) + "   (mean %.2f)" % np.mean(sh)))
    sh5 = []
    for pol in B.POLICIES:
        sh = []
        for s in B.SEEDS:
            d = BT[("lp", pol, s)]
            u10 = d["u10"]
            if d["u100"] - d["u5"] >= 5:
                sh.append((u10 - d["u5"]) / (d["u100"] - d["u5"]))
        out["share_after5"]["BT_LP_%s" % pol] = [float(x) for x in sh]
        print("  P = 5 (block BT's late pulse, %-4s) %s   (mean %.2f)" % (pol, " ".join("%.2f" % x for x in sh), np.mean(sh)))
    print("(4) the one crop cell of BW (P = 25, seeds 0-2) and the interaction I = (full - crop) - (cont - crop_cont), per seed with the same three seeds of the full runs (95% t interval, n = 3)")
    cr = [D[("crop", 25, s)]["probe"] for s in (0, 1, 2)]
    fu = [D[("full", 25, s)]["probe"] for s in (0, 1, 2)]
    I = [(fu[i] - cr[i]) - (cells[("full", "cont")]["probe"][i] - cells[("crop", "cont")]["probe"][i]) for i in range(3)]
    m, lo, hi = mean_ci(I)
    rec = [(cells[("full", "0.01")]["probe"][i] - cells[("crop", "0.01")]["probe"][i]) - (cells[("full", "cont")]["probe"][i] - cells[("crop", "cont")]["probe"][i]) for i in range(3)]
    out["crop_p25_interaction"] = {"per_seed": [float(x) for x in I], "mean": m, "ci95": [lo, hi], "recipe_per_seed": [float(x) for x in rec], "recipe_mean": float(np.mean(rec))}
    print("  I(P = 25) per seed %s   mean %+.2f [%+.2f, %+.2f]   (the recipe's I, the same three seeds: %s, mean %+.2f)" % (["%+.2f" % x for x in I], m, lo, hi, ["%+.2f" % x for x in rec], np.mean(rec)))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_bw.json"), "w"), indent=1)
    table(out)


def table(out):
    """report/paper/tab_bw.tex: the reach of the push by its epoch"""
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    R = out["reach"]

    def cell(key, pol):
        r = R.get("%s_%s" % (pol, key))
        if r is None:
            return "--"
        end = np.mean(r["u_end"])
        return "%.0f" % end if r["u_push"] is None else "%.0f $\\to$ %.0f" % (np.mean(r["u_push"]), end)

    def births(key, pol):
        r = R.get("%s_%s" % (pol, key))
        return "--" if r is None or r["births"] is None else "%.1f" % np.mean(r["births"])

    def probe(key, pol):
        r = R.get("%s_%s" % (pol, key))
        return "--" if r is None else "%.2f" % np.mean(r["probe"])

    labels = [("none", "0.01 throughout (recipe)"), (50, "0.3 from epoch 50"), (25, "0.3 from epoch 25"), (10, "0.3 from epoch 10"), (5, "0.3 from epoch 5"), (0, "0.3 throughout")]
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"balance weight & \multicolumn{2}{c}{symbols in use} & \multicolumn{2}{c}{births} & \multicolumn{2}{c}{probe (\%)} \\", r" & full & crop & full & crop & full & crop \\", r"\midrule"]
    for k, label in labels:
        rows.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (label, cell(k, "full"), cell(k, "crop"), births(k, "full"), births(k, "crop"), probe(k, "full"), probe(k, "crop")))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_bw.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
