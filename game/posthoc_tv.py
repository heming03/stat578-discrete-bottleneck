"""POST HOC (after the TV gate had been read; descriptive).   python posthoc_tv.py > runs_core/posthoc_tv.txt      (also runs_core/posthoc_tv.json)

(1) How much of the Sender's softmax (temperature of training) and how much of its winning symbol stay from one snapshot to the next, each placed between 'unrelated' (0) and 'unchanged' (1):
    soft = (mean_x sum_u p_a(u|x) p_b(u|x) - sum_u P_a(u) P_b(u)) / (self - sum_u P_a(u) P_b(u)), self = the two distributions' mean sum_u p(u|x)^2, P = the average softmax over images (tv_marginals.npz);
    hard = (share keeping the symbol - sum_u f_a(u) f_b(u)) / (1 - sum_u f_a(u) f_b(u)), f = the share of images won by u.
(2) The median gap between the two largest logits and the softmax's effective number of symbols, 1 / mean_x sum_u p(u|x)^2, at every exported snapshot.
(3) Synthetic base runs that gained a symbol after step 1,000 (block TV, V2), by cell.
"""
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.join(HERE, "runs_core", "stability")
ARMS = collections.OrderedDict([("FFr", range(5, 10)), ("CCr", range(5, 10)), ("FCr", range(5, 10)), ("CFr", range(5, 10)), ("FF", range(3)), ("CC", range(3)), ("full_b0.3", range(3))])
PAIRS = (("25", "26"), ("50", "51"), ("99", "final"))
EPOCHS = ("25", "26", "50", "51", "99", "final")


def main():
    z = np.load(os.path.join(ST, "tv_ties.npz"), allow_pickle=False)
    m = np.load(os.path.join(ST, "tv_marginals.npz"), allow_pickle=False)
    verdict = json.load(open(os.path.join(HERE, "runs_core", "tv_verdict.json")))
    out = {"stability": {}, "gaps": {}, "synth_new": {}}
    print("POST HOC, block TV")
    print("(1) arm means: soft overlap (cross, self, unrelated) and winner kept (share, unrelated), each normalised to 0 = unrelated, 1 = unchanged")
    print("  %-10s %-8s | %6s %6s %6s %7s | %6s %6s %7s" % ("arm", "pair", "cross", "self", "unrel", "SOFT", "kept", "unrel", "HARD"))
    for arm, seeds in ARMS.items():
        for a, b in PAIRS:
            rows = []
            for s in seeds:
                run = "lg_V128_%s_s%d" % (arm, s)
                key = "%s:%s-%s:" % (run, a, b)
                cross, selfm = float(z[key + "soft"].mean()), 0.5 * (float(z[key + "self_a"].mean()) + float(z[key + "self_b"].mean()))
                Pa, Pb = m["%s:%s" % (run, a)], m["%s:%s" % (run, b)]
                unrel = float(np.dot(Pa, Pb))
                ta, tb = z["%s:%s:top1" % (run, a)], z["%s:%s:top1" % (run, b)]
                fa, fb = np.bincount(ta, minlength=128) / len(ta), np.bincount(tb, minlength=128) / len(tb)
                hunrel, kept = float(np.dot(fa, fb)), float((ta == tb).mean())
                rows.append((cross, selfm, unrel, (cross - unrel) / (selfm - unrel), kept, hunrel, (kept - hunrel) / (1 - hunrel)))
            mean = [float(np.mean([r[i] for r in rows])) for i in range(7)]
            out["stability"]["%s:%s-%s" % (arm, a, b)] = dict(zip(("cross", "self", "unrelated", "soft_norm", "kept", "hard_unrelated", "hard_norm"), mean), per_run_soft_norm=[r[3] for r in rows],
                                                              per_run_hard_norm=[r[6] for r in rows])
            print("  %-10s %-8s | %6.3f %6.3f %6.3f %7.3f | %6.3f %6.3f %7.3f" % ((arm, "%s-%s" % (a, b)) + tuple(mean)))
    for a, b in PAIRS:
        soft = [out["stability"]["%s:%s-%s" % (arm, a, b)]["soft_norm"] for arm in ARMS]
        hard = [out["stability"]["%s:%s-%s" % (arm, a, b)]["hard_norm"] for arm in ARMS]
        print("  range over arms, %s-%s: soft %.2f to %.2f, hard %.2f to %.2f" % (a, b, min(soft), max(soft), min(hard), max(hard)))
        out.setdefault("ranges", {})["%s-%s" % (a, b)] = {"soft": [min(soft), max(soft)], "hard": [min(hard), max(hard)]}
    print("(2) arm means of the runs' median gap between the two largest logits, and of the softmax's effective number of symbols")
    print("  %-10s %s" % ("arm", "  ".join("%16s" % e for e in EPOCHS)))
    for arm, seeds in ARMS.items():
        g = [float(np.mean([np.median(z["lg_V128_%s_s%d:%s:gap" % (arm, s, e)].astype(np.float64)) for s in seeds])) for e in EPOCHS]
        eff = []
        for e in EPOCHS:
            vals = []
            for s in seeds:
                run = "lg_V128_%s_s%d" % (arm, s)
                pair = next(p for p in PAIRS if e in p)
                vals.append(1.0 / float(z["%s:%s-%s:self_%s" % (run, pair[0], pair[1], "a" if e == pair[0] else "b")].mean()))
            eff.append(float(np.mean(vals)))
        out["gaps"][arm] = {"epochs": list(EPOCHS), "median_gap": g, "effective_symbols": eff}
        print("  %-10s %s" % (arm, "  ".join("%9.2g /%5.1f" % (a_, b_) for a_, b_ in zip(g, eff))))
    plain = [a for a in ARMS if a != "full_b0.3"]
    for i, e in enumerate(EPOCHS):
        vals = [out["gaps"][a]["median_gap"][i] for a in ARMS]
        print("  epoch %-5s median gap over arms %.2g to %.2g (weight 0.01 arms %.2g to %.2g)" % (e, min(vals), max(vals), min(out["gaps"][a]["median_gap"][i] for a in plain), max(out["gaps"][a]["median_gap"][i] for a in plain)))
    base = verdict["TV-D"]["vocabulary"]["synth_base"]
    cells = collections.Counter()
    totals = collections.Counter()
    for name, steps in base.items():
        cell = name.rsplit("_s", 1)[0]
        totals[cell] += 1
        cells[cell] += steps["1000"]["new"] > 0
    out["synth_new"] = {c: [cells[c], totals[c]] for c in totals}
    print("(3) synthetic base runs with a symbol new after step 1,000, by cell: %s" % ", ".join("%s %d/%d" % (c, cells[c], totals[c]) for c in sorted(totals)))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_tv.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
