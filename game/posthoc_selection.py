"""POST HOC diagnostics of the selection test (HB), written AFTER the pre-registered gate had been applied (gate verdict: STOP).

    python posthoc_selection.py       # reads runs_core/*/attributes.json and runs_core/view_shared_info.json; writes runs_core/posthoc_selection.json

Nothing here changes the verdict of the gate.  The pre-registered statistic is Spearman(Delta S, Delta C) over the nine pixel attributes with
Delta C in bits; it is reproduced first.  The other rows only ask how much that one number can be trusted (an exact permutation p-value for
n = 9, a bootstrap over runs) and whether it is an artefact of the shrinking number of words in use (Delta C divided by H(word)).  All variants
that were looked at are reported, favourable or not.
"""
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "runs_core")
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def perm_p(rho_obs, n):
    """exact two-sided and one-sided permutation p-value of a Spearman correlation without ties (all n! rearrangements of the ranks)."""
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.int32)
    d2 = ((perms - np.arange(n, dtype=np.int32)) ** 2).sum(1)
    rho = 1 - 6 * d2 / (n * (n * n - 1))
    return float((np.abs(rho) >= abs(rho_obs) - 1e-12).mean()), float((rho >= rho_obs - 1e-12).mean())


def runs(base, aug, seeds):
    pre = "crop_" if aug == "crop" else ""
    out = []
    for s in seeds:
        path = os.path.join(CORE, "%s%s_s%d" % (pre, base, s), "attributes.json")
        if os.path.exists(path):
            a = json.load(open(path))
            if a.get("word_info"):
                out.append(a["word_info"])
    return out


def mean_info(rs):
    return {k: float(np.mean([r[k] for r in rs])) for k in ATTRS + ["class", "H_word"]}


def main():
    shared = json.load(open(os.path.join(CORE, "view_shared_info.json")))["policies"]
    dS = np.array([shared["crop"][a]["shared_bits"] - shared["full"][a]["shared_bits"] for a in ATTRS])
    rng = np.random.default_rng(0)
    out = {"note": "post hoc; the gate verdict (STOP) is unchanged", "delta_S": dict(zip(ATTRS, dS.tolist())), "channels": {}}
    print("POST HOC diagnostics of HB (the gate verdict stays STOP)\n")
    keep = [i for i, a in enumerate(ATTRS) if a != "saturation"]
    for label, base, seeds in (("one-hot V=4 (seeds 2-4)", "V4", [2, 3, 4]), ("one-hot V=128 (seeds 2-4)", "V128", [2, 3, 4]),
                               ("one-hot V=4 (all seeds)", "V4", range(5)), ("one-hot V=128 (all seeds)", "V128", range(5))):
        full, crop = runs(base, "full", seeds), runs(base, "crop", seeds)
        mf, mc = mean_info(full), mean_info(crop)
        dC = np.array([mc[a] - mf[a] for a in ATTRS])
        rho = spearman(dS, dC)
        p2, p1 = perm_p(rho, 9)
        res = {"n_runs": [len(full), len(crop)], "spearman_preregistered": rho, "perm_p_two_sided": p2, "perm_p_one_sided": p1}
        boot = []                      # resample the full runs and the crop runs with replacement; the nine attributes stay together
        for _ in range(2000):
            bf = [full[i] for i in rng.integers(0, len(full), len(full))]
            bc = [crop[i] for i in rng.integers(0, len(crop), len(crop))]
            f, c = mean_info(bf), mean_info(bc)
            d = np.array([c[a] - f[a] for a in ATTRS])
            if np.ptp(d) > 0:
                boot.append(spearman(dS, d))
        res["bootstrap_runs_95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        res["bootstrap_share_above_0.5"] = float(np.mean(np.array(boot) > 0.5))
        rel_f = np.array([mf[a] / mf["H_word"] for a in ATTRS])
        rel_c = np.array([mc[a] / mc["H_word"] for a in ATTRS])
        res["variant_relative_to_H(word)"] = spearman(dS, rel_c - rel_f)
        res["variant_pearson"] = float(np.corrcoef(dS, dC)[0, 1])
        res["variant_without_saturation_spearman"] = spearman(dS[keep], dC[keep])
        res["variant_without_saturation_perm_p_two_sided"] = perm_p(res["variant_without_saturation_spearman"], 8)[0]
        res["delta_C"] = dict(zip(ATTRS, dC.tolist()))
        res["attributes_whose_word_information_rises"] = [a for a, v in zip(ATTRS, dC) if v > 0]
        res["class_full"], res["class_crop"] = [r["class"] for r in full], [r["class"] for r in crop]
        res["H_word_full"], res["H_word_crop"] = [r["H_word"] for r in full], [r["H_word"] for r in crop]
        out["channels"][label] = res
        print("%s   (runs: %d full, %d crop)" % (label, len(full), len(crop)))
        print("  pre-registered Spearman(dS, dC)   %+.2f   exact permutation p: %.2f two-sided, %.2f one-sided (n = 9)" % (rho, p2, p1))
        print("  bootstrap over runs, 95%% interval [%+.2f, %+.2f];  share of draws above 0.5: %.2f" % (res["bootstrap_runs_95"][0], res["bootstrap_runs_95"][1], res["bootstrap_share_above_0.5"]))
        print("  variants: dC / H(word) %+.2f | Pearson %+.2f | without saturation (n = 8) %+.2f (exact p %.2f)" % (
            res["variant_relative_to_H(word)"], res["variant_pearson"], res["variant_without_saturation_spearman"], res["variant_without_saturation_perm_p_two_sided"]))
        print("  attributes whose word information rises under crop-only: %s" % (", ".join(res["attributes_whose_word_information_rises"]) or "none"))
        print("  class information of the word: full %s -> crop %s bits; H(word) full %s -> crop %s bits\n" % (
            " ".join("%.2f" % v for v in res["class_full"]), " ".join("%.2f" % v for v in res["class_crop"]),
            " ".join("%.2f" % v for v in res["H_word_full"]), " ".join("%.2f" % v for v in res["H_word_crop"])))
    json.dump(out, open(os.path.join(CORE, "posthoc_selection.json"), "w"), indent=1)
    print("wrote runs_core/posthoc_selection.json")


if __name__ == "__main__":
    main()
