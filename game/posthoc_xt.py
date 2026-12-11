"""POST HOC (written after the XT gate had been read; descriptive, changes no rule).      python posthoc_xt.py > runs_core/posthoc_xt.txt      (also runs_core/posthoc_xt.json and report/paper/tab_xt.tex)

(1) Behind kappa_changed(25->26): the accuracies themselves on the images whose symbol changes and on those that keep it (listener 26, speakers 25 and 26), and a control in which the changed images' old words
    are shuffled among those images (random pairs of image and old word: the listener then gets a word that was the old speaker's, but not for this image; three fixed shuffles).
(2) Behind kappa_T(25->final): the share of images whose translated epoch-25 word is exactly the final word, and the intelligibility on the images where it is not, for the run's own epoch-25 speaker and for the
    strangers (the other seeds of its arm, translated into this run's final words); and, untranslated, the intelligibility of the strangers' epoch-25 symbols (the baseline for what a run keeps of its own symbols' names).
(3) Arm means of the registered quantities, as a table for the paper.
"""
import json
import os
import re

import numpy as np

import xt_gate as G

HERE = os.path.dirname(os.path.abspath(__file__))
SHUFFLES = 3


def main():
    z = np.load(os.path.join(HERE, "runs_core", "stability", "xt_raw.npz"), allow_pickle=False)
    perms = z["perms"].astype(np.int64)
    v = json.load(open(os.path.join(HERE, "runs_core", "xt_verdict.json")))
    per = {}
    for arm, seeds in G.ARMS.items():
        for s in seeds:
            run = G.run_name(arm, s)
            z26, E26 = G.load_listener(z, run, "26")
            zf, Ef = G.load_listener(z, run, "final")
            c25, c26, cf = G.codes(z, run, "25"), G.codes(z, run, "26"), G.codes(z, run, "final")
            changed = c25 != c26
            own = G.hits(E26[:, c26].T, z26, perms)
            old = G.hits(E26[:, c25].T, z26, perms)
            shuffled = []
            for k in range(SHUFFLES):
                rng = np.random.default_rng(1000 + k)
                w = c25.copy()
                idx = np.where(changed)[0]
                w[idx] = c25[rng.permutation(idx)]
                shuffled.append(G.rate(G.hits(E26[:, w].T, z26, perms), changed))
            d = {"acc_old_changed": G.rate(old, changed), "acc_own_changed": G.rate(own, changed), "acc_old_kept": G.rate(old, ~changed), "acc_own_kept": G.rate(own, ~changed),
                 "acc_shuffled_changed": float(np.mean(shuffled)), "share_changed": float(changed.mean())}
            W = G.rate(G.hits(Ef[:, cf].T, zf, perms))
            speakers = {"own": [run], "stranger": [G.run_name(arm, o) for o in seeds if o != s]}
            for who, runs in speakers.items():
                agree, k_dis, k_all, k_lit = [], [], [], []
                for r in runs:
                    theirs = G.codes(z, r, "25")
                    k_lit.append(G.kappa(G.rate(G.hits(Ef[:, theirs].T, zf, perms)), W))
                    words = G.translate(theirs, cf)[theirs]
                    h = G.hits(Ef[:, words].T, zf, perms)
                    same = words == cf
                    own_final = G.hits(Ef[:, cf].T, zf, perms)
                    agree.append(float(same.mean()))
                    k_dis.append(G.kappa(G.rate(h, ~same), G.rate(own_final, ~same)))
                    k_all.append(G.kappa(G.rate(h), W))
                d[who] = {"translation_agreement": float(np.mean(agree)), "kappa_where_translation_differs": float(np.mean(k_dis)), "kappa_T": float(np.mean(k_all)), "kappa_literal": float(np.mean(k_lit))}
            assert abs(d["own"]["kappa_literal"] - v["XT-D"]["runs"][run]["kappa_25-final"]) < 1e-9
            assert abs(d["own"]["kappa_T"] - v["XT-D"]["runs"][run]["kappa_T_25-final"]) < 1e-9
            assert abs(d["stranger"]["kappa_T"] - v["XT-D"]["runs"][run]["floor_25-final"]) < 1e-9
            per[run] = d
    arms = {}
    for arm, seeds in G.ARMS.items():
        runs = [G.run_name(arm, s) for s in seeds]
        arms[arm] = {k: float(np.mean([per[r][k] for r in runs])) for k in ("acc_old_changed", "acc_own_changed", "acc_old_kept", "acc_own_kept", "acc_shuffled_changed", "share_changed")}
        for who in ("own", "stranger"):
            for k in ("translation_agreement", "kappa_where_translation_differs", "kappa_T", "kappa_literal"):
                arms[arm]["%s_%s" % (who, k)] = float(np.mean([per[r][who][k] for r in runs]))
    json.dump({"runs": per, "arms": arms, "shuffles": SHUFFLES}, open(os.path.join(HERE, "runs_core", "posthoc_xt.json"), "w"), indent=1)
    print("POST HOC, block XT (descriptive)")
    print("(1) epoch 26's Receiver; accuracies (chance %.4f): images whose symbol changes from epoch 25 to 26 (old word / own word / old words shuffled among them) and images that keep it (old / own)" % G.CHANCE)
    print("  %-10s %7s | %7s %7s %9s | %7s %7s" % ("arm", "changed", "old", "own", "shuffled", "kept-old", "kept-own"))
    for arm, a in arms.items():
        print("  %-10s %7.3f | %7.4f %7.4f %9.4f | %7.4f %7.4f" % (arm, a["share_changed"], a["acc_old_changed"], a["acc_own_changed"], a["acc_shuffled_changed"], a["acc_old_kept"], a["acc_own_kept"]))
    print("(2) final Receiver, epoch-25 speaker translated into the run's final words: share of images given exactly the final word, intelligibility on the others, and overall (own run | strangers)")
    for arm, a in arms.items():
        print("  %-10s agreement %.3f | %.3f    kappa where it differs %.3f | %.3f    kappa_T %.3f | %.3f    untranslated %.3f | %.3f" % (arm, a["own_translation_agreement"], a["stranger_translation_agreement"],
              a["own_kappa_where_translation_differs"], a["stranger_kappa_where_translation_differs"], a["own_kappa_T"], a["stranger_kappa_T"], a["own_kappa_literal"], a["stranger_kappa_literal"]))
    table(v)


def table(v):
    """report/paper/tab_xt.tex: arm means of the registered quantities of block XT"""
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    names = {"FFr": "full, restart", "CCr": "crop, restart", "FCr": r"full $\to$ crop", "CFr": r"crop $\to$ full", "FF": "full", "CC": "crop", "full_b0.3": "full, weight 0.3"}
    A = v["XT-D"]["arms"]
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & $25\to26$ & last epoch & \multicolumn{3}{c}{epoch 25 $\to$ end} & $50\to$ end \\",
            r"curriculum & changed words & $99\to$ end & literal & translated & strangers & literal \\", r"\midrule"]
    for arm in names:
        a = A[arm]
        rows.append("%s & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f \\\\" % ((names[arm],) + tuple(a[k] + 0.0 for k in ("kappa_changed_25-26", "kappa_99-final", "kappa_25-final", "kappa_T_25-final", "floor_25-final", "kappa_50-final"))))
    rows += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(rows).replace("-0.00 ", "0.00 ") + "\n"
    text = re.sub(r"(?<=& )-(\d+\.\d{2})(?= )", r"$-$\1", text)          # a typeset minus sign in the table (final manuscript review, 2026-12-06)
    open(os.path.join(path, "tab_xt.tex"), "w").write(text)


if __name__ == "__main__":
    main()
