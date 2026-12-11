"""POST HOC (written after the BT gate had been read; descriptive, changes no rule): is the channel-by-augmentation interaction of the two timing arms of block BT the same on the other readouts?

    python posthoc_bt_readouts.py > runs_core/posthoc_bt_readouts.txt      (also runs_core/posthoc_bt_readouts.json)

Block CB found post hoc that on the Sender's kNN readout and on the Receiver's readouts the interaction fell by 3-4 of about 10 points at weight 0.3, which could not be told from an effect of the changed objective.  EP has the
recipe's objective for the last 95 epochs; LP has the strong weight after the warm-up.  For every readout m: I_m(arm) = (full - crop) - (cont - crop_cont), seed by seed with a 95% t interval, and the change
I_m(0.01) - I_m(arm); also the same for 0.3 throughout (CB).  Pairing by seed is in the initialisation only.
"""
import json
import math
import os

import numpy as np

import bt_gate as B
import posthoc_cb_readouts as P

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(5)


def ci(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = B.T975[len(x)] * float(x.std(ddof=1)) / math.sqrt(len(x))
    return m, m - h, m + h


def main():
    refs = {k: [P.read(HERE, v % s) for s in SEEDS] for k, v in P.CELLS.items()}
    arms = {(arm, pol): [P.read(HERE, B.name(pol, arm, s)) for s in SEEDS] for arm in ("ep", "lp") for pol in B.POLICIES}
    out = {}
    print("POST HOC readouts of block BT (descriptive; the registered measure is the Sender's linear probe)")
    print("\n(a) the interaction I = (full - crop) - (cont - crop_cont), points per readout [95%% t over the five seeds], and the change I(0.01) - I(history)")
    print("  %-27s %-26s %-26s %-26s %-26s" % ("readout", "0.01 throughout", "0.3 throughout (CB)", "0.3 then 0.01 (EP)", "0.01 then 0.3 (LP)"))
    for name, f in P.MEASURES:
        cont = np.array([f(j) for j in refs[("full", "cont")]]) - np.array([f(j) for j in refs[("crop", "cont")]])

        def inter(full, crop):
            return (np.array([f(j) for j in full]) - np.array([f(j) for j in crop])) - cont

        I = {"0.01": inter(refs[("full", "0.01")], refs[("crop", "0.01")]), "0.3": inter(refs[("full", "0.3")], refs[("crop", "0.3")]),
             "ep": inter(arms[("ep", "full")], arms[("ep", "crop")]), "lp": inter(arms[("lp", "full")], arms[("lp", "crop")])}
        out[name] = {k: {"mean": ci(v)[0], "ci95": list(ci(v)[1:]), "per_seed": [float(x) for x in v]} for k, v in I.items()}
        for k in ("0.3", "ep", "lp"):
            out[name]["shrink_" + k] = dict(zip(("mean", "lo", "hi"), ci(I["0.01"] - I[k])))
        print("  %-27s %s" % (name, "  ".join("%+6.2f [%+.2f, %+.2f]   " % ci(I[k]) for k in ("0.01", "0.3", "ep", "lp"))))
        print("  %-27s shrink %s" % ("", "  ".join("%s %+6.2f [%+.2f, %+.2f]" % ((k,) + ci(I["0.01"] - I[k])) for k in ("0.3", "ep", "lp"))))
    print("\n(b) cell means (percent): full / crop")
    for name, f in P.MEASURES:
        rows = [("0.01", refs[("full", "0.01")], refs[("crop", "0.01")]), ("0.3 (CB)", refs[("full", "0.3")], refs[("crop", "0.3")]), ("EP", arms[("ep", "full")], arms[("ep", "crop")]),
                ("LP", arms[("lp", "full")], arms[("lp", "crop")])]
        print("  %-27s %s" % (name, " | ".join("%s %5.2f / %5.2f" % (lab, np.mean([f(j) for j in a]), np.mean([f(j) for j in b])) for lab, a, b in rows)))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_bt_readouts.json"), "w"), indent=1)
    table(out)


def table(out):
    """report/paper/tab_bt_readouts.tex: the interaction on six readouts for the recipe, 0.3 throughout, the early pulse and the late pulse, and the fall for the two pulses"""
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    names = {"sender linear (registered)": "Sender, linear (registered)", "sender MLP": "Sender, MLP", "sender kNN": r"Sender, $k$-NN", "receiver linear": "Receiver, linear",
             "receiver MLP": "Receiver, MLP", "receiver kNN": r"Receiver, $k$-NN"}
    fmt = lambda x: ("$-$%.2f" % -x) if x < 0 else "%.2f" % x
    sg = lambda x: ("$-$%.2f" % -x) if x < 0 else ("$+$%.2f" % x)
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"readout & 0.01 & 0.3 & early & late & \multicolumn{2}{c}{fall from 0.01: early [95\% CI]; late} \\", r"\midrule"]
    for name, label in names.items():
        o = out[name]
        e, l = o["shrink_ep"], o["shrink_lp"]
        rows.append("%s & %s & %s & %s & %s & %s [%s, %s] & %s \\\\" % (label, fmt(o["0.01"]["mean"]), fmt(o["0.3"]["mean"]), fmt(o["ep"]["mean"]), fmt(o["lp"]["mean"]), sg(e["mean"]), sg(e["lo"]), sg(e["hi"]), sg(l["mean"])))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_bt_readouts.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
