"""POST HOC (written after the BT gate had been read; descriptive, changes no rule).      python posthoc_bt.py > runs_core/posthoc_bt.txt      (also runs_core/posthoc_bt.json and report/paper/tab_bt.tex)

(1) When the symbols arrive and whether any leave: the numbers in use after 5, 10, 25, 50 and 100 epochs per run, and births and deaths from epoch 10 to the end.
(2) The symbols in use, the probe and the interaction under the five weight histories of the full and the crop policy: 0.01 throughout (the recipe), 0.01 then 0.3 (LP), 0.1 throughout (CB), 0.3 then 0.01 (EP), 0.3
    throughout (CB).  Pairing by seed is in the initialisation only (the references used another number of data workers).
(3) Probe and game accuracy of EP and LP against the recipe and against 0.3 throughout, per policy, paired by seed with 95% t intervals.
"""
import json
import os

import numpy as np

import bt_gate as B
import cb_gate as CB

HERE = os.path.dirname(os.path.abspath(__file__))


def ci(x):
    x = np.asarray(x, float)
    m, lo, hi = B.interval(x)
    return m, lo, hi


def main():
    D = B.load(HERE)
    cells = {(pol, w): CB.cell(HERE, pol, w) for pol in B.POLICIES for w in ("0.01", "0.1", "0.3", "cont")}
    out = {"counts": {}, "turnover": {}, "history": {}, "contrasts": {}}
    print("POST HOC, block BT (descriptive)")
    print("(1) symbols in use after 5/10/25/50/100 epochs, means over the five seeds; births and deaths from epoch 10 to the end (per seed)")
    for arm in ("ep", "lp"):
        for pol in B.POLICIES:
            u = {e: [D[(arm, pol, s)]["u%d" % e] for s in B.SEEDS] for e in (5, 10, 25, 50, 100)}
            births = [len(D[(arm, pol, s)]["setfinal"] - D[(arm, pol, s)]["set10"]) for s in B.SEEDS]
            deaths = [len(D[(arm, pol, s)]["set10"] - D[(arm, pol, s)]["setfinal"]) for s in B.SEEDS]
            out["counts"]["%s_%s" % (arm, pol)] = {str(e): float(np.mean(v)) for e, v in u.items()}
            out["turnover"]["%s_%s" % (arm, pol)] = {"births_from_10": births, "deaths_from_10": deaths, "rise_5_to_10": float(np.mean(np.array(u[10]) - np.array(u[5]))),
                                                      "change_10_to_100": float(np.mean(np.array(u[100]) - np.array(u[10])))}
            print("  %s %-5s %s   rise 5->10 %+.1f, change 10->100 %+.2f   births from 10: %s  deaths from 10: %s" % (arm.upper(), pol, " / ".join("%.1f" % np.mean(u[e]) for e in (5, 10, 25, 50, 100)),
                  out["turnover"]["%s_%s" % (arm, pol)]["rise_5_to_10"], out["turnover"]["%s_%s" % (arm, pol)]["change_10_to_100"], births, deaths))
    print("(2) weight histories: symbols in use (full / crop), probe (full / crop), interaction")
    hist = [("0.01 throughout (recipe)", ("cell", "0.01")), ("0.01, then 0.3 from epoch 5 (LP)", ("bt", "lp")), ("0.1 throughout (CB)", ("cell", "0.1")),
            ("0.3, then 0.01 from epoch 5 (EP)", ("bt", "ep")), ("0.3 throughout (CB)", ("cell", "0.3"))]
    cont = {pol: cells[(pol, "cont")]["probe"] for pol in B.POLICIES}
    for label, (kind, key) in hist:
        row = {}
        for pol in B.POLICIES:
            if kind == "cell":
                c = cells[(pol, key)]
                row[pol] = {"used": float(np.mean(c["used"])), "probe": float(np.mean(c["probe"])), "acc": float(np.mean(c["acc"])), "probe_seeds": c["probe"]}
            else:
                row[pol] = {"used": float(np.mean([D[(key, pol, s)]["u100"] for s in B.SEEDS])), "probe": float(np.mean([D[(key, pol, s)]["probe"] for s in B.SEEDS])),
                            "acc": float(np.mean([D[(key, pol, s)]["acc"] for s in B.SEEDS])), "probe_seeds": [D[(key, pol, s)]["probe"] for s in B.SEEDS]}
        I = [(row["full"]["probe_seeds"][i] - row["crop"]["probe_seeds"][i]) - (cont["full"][i] - cont["crop"][i]) for i in range(5)]
        m, lo, hi = ci(I)
        out["history"][label] = {"full": {k: v for k, v in row["full"].items() if k != "probe_seeds"}, "crop": {k: v for k, v in row["crop"].items() if k != "probe_seeds"}, "interaction": {"mean": m, "ci95": [lo, hi]}}
        print("  %-36s used %5.1f / %5.1f   probe %5.2f / %5.2f   interaction %+.2f [%+.2f, %+.2f]   game acc %.3f / %.3f" % (label, row["full"]["used"], row["crop"]["used"], row["full"]["probe"], row["crop"]["probe"], m, lo, hi,
              row["full"]["acc"], row["crop"]["acc"]))
    print("(3) probe differences (points), paired by seed (initialisation only), mean [95% t interval]")
    for arm, name in (("ep", "EP"), ("lp", "LP")):
        for ref, refname in (("0.01", "recipe"), ("0.3", "0.3 throughout")):
            for pol in B.POLICIES:
                d = [D[(arm, pol, s)]["probe"] - cells[(pol, ref)]["probe"][s] for s in B.SEEDS]
                m, lo, hi = ci(d)
                out["contrasts"]["%s_vs_%s_%s" % (arm, ref, pol)] = {"mean": m, "ci95": [lo, hi], "per_seed": [float(x) for x in d]}
                print("  %s - %-15s %-5s %+.2f [%+.2f, %+.2f]" % (name, refname, pol, m, lo, hi))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_bt.json"), "w"), indent=1)
    table(out)


def table(out):
    """report/paper/tab_bt.tex: the five weight histories"""
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"balance weight & \multicolumn{2}{c}{symbols used} & \multicolumn{2}{c}{probe (\%)} & interaction \\", r" & full & crop & full & crop & \\", r"\midrule"]
    for label, h in out["history"].items():
        tex = label.replace("then", "then").replace("0.01, then 0.3 from epoch 5 (LP)", r"0.01, then 0.3 from epoch 5").replace("0.3, then 0.01 from epoch 5 (EP)", r"0.3, then 0.01 from epoch 5")
        tex = tex.replace(" (LP)", "").replace(" (EP)", "").replace(" (CB)", "").replace(" (recipe)", "")
        rows.append("%s & %.1f & %.1f & %.2f & %.2f & %+.2f [%+.2f, %+.2f] \\\\" % ((tex, h["full"]["used"], h["crop"]["used"], h["full"]["probe"], h["crop"]["probe"], h["interaction"]["mean"]) + tuple(h["interaction"]["ci95"])))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_bt.tex"), "w").write("\n".join(rows).replace("-0.", "$-$0.").replace("[$-$0.", "[$-$0.") + "\n")


if __name__ == "__main__":
    main()
