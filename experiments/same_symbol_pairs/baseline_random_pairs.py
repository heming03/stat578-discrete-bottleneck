"""POST HOC baseline for the same-symbol assignment (written after the frozen protocol had been scored; descriptive; not part of PROTOCOL.md).

Question: the matched pairs share a symbol in both models. How much lower or higher is the assignment accuracy there than for random pairs of images with the same two classes?
For every matched pair (i, j) with labels (a, b) the script scores the same two frozen probes on random pairs instead:
  - class-mix baseline: the mean over the matched pairs of the accuracy of a random image of class a against a random image of class b (the one-versus-one AUC of the logit
    difference L[:, a] - L[:, b], a tie counts one half; this is the exact expectation over all such random pairs);
  - all-pairs baseline: the same accuracy averaged over the 45 class pairs with equal weight (the test set has 1,000 images per class).
Only the saved logits of the frozen linear probes are read (results/results/*.npz); nothing is retrained and no checkpoint is touched.

    python baseline_random_pairs.py [results_dir] [out_json] [out_tex]
    python baseline_random_pairs.py --check        # compares the rank-based accuracy with an explicit double loop on a few class pairs
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from pair_gate import assignment, match_pairs

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "report" / "paper"
SEEDS = range(5)
POLICIES = ("full", "crop")


def one_vs_one(d_a, d_b):
    """P(d_a > d_b) + 0.5 P(d_a = d_b) over all pairs (one value of each sample), exactly."""
    srt = np.sort(d_b)
    below = np.searchsorted(srt, d_a, side="left")
    equal = np.searchsorted(srt, d_a, side="right") - below
    return float((below.sum() + 0.5 * equal.sum()) / (len(d_a) * len(d_b)))


def class_pair_matrix(logits, labels):
    """accuracy of 'assign the larger summed logit' for a random image of class a against a random image of class b, for every class pair"""
    k = logits.shape[1]
    out = np.full((k, k), np.nan)
    for a, b in itertools.combinations(range(k), 2):
        diff = logits[:, a] - logits[:, b]
        out[a, b] = out[b, a] = one_vs_one(diff[labels == a], diff[labels == b])
    return out


def brute_force(logits, labels, a, b):
    ia, ib = np.where(labels == a)[0], np.where(labels == b)[0]
    wins = ties = 0
    for i in ia:
        lhs = logits[i, a] + logits[ib, b]
        rhs = logits[i, b] + logits[ib, a]
        wins += int(np.count_nonzero(lhs > rhs))
        ties += int(np.count_nonzero(lhs == rhs))
    return (wins + 0.5 * ties) / (len(ia) * len(ib))


def load(results, seed, policy):
    return np.load(results / ("cb_V128_%s_b0.3_s%d.npz" % (policy, seed)), allow_pickle=False)


def check(results):
    z = load(results, 0, "full")
    labels, logits = z["labels"], z["logits"].astype(np.float64)
    matrix = class_pair_matrix(logits, labels)
    for a, b in ((0, 1), (3, 5), (8, 9)):
        brute, fast = brute_force(logits, labels, a, b), matrix[a, b]
        assert abs(brute - fast) < 1e-12, (a, b, brute, fast)
        print("class pair (%d, %d): explicit loop %.6f, rank-based %.6f" % (a, b, brute, fast))
    print("check passed")


def main(results, out_json, out_tex):
    rows = []
    for seed in SEEDS:
        full, crop = load(results, seed, "full"), load(results, seed, "crop")
        labels = full["labels"]
        assert (labels == crop["labels"]).all()
        pairs, _ = match_pairs(labels, full["codes"], crop["codes"])
        row = {"seed": seed, "pairs": int(len(pairs))}
        for name, z in (("full", full), ("crop", crop)):
            logits = z["logits"].astype(np.float64)
            matrix = class_pair_matrix(logits, labels)
            a, b = pairs.T
            row[name] = {"within_collisions": assignment(labels, logits, pairs)["accuracy"],
                         "class_mix_random_pairs": float(np.mean(matrix[labels[a], labels[b]])),
                         "all_pairs": float(np.nanmean(matrix[np.triu_indices(matrix.shape[0], 1)]))}
        rows.append(row)
    mean = {name: {key: float(np.mean([r[name][key] for r in rows])) for key in rows[0][name]} for name in POLICIES}
    summary = {"rows": rows, "mean": mean,
               "gap_within_collisions_pp": 100 * (mean["full"]["within_collisions"] - mean["crop"]["within_collisions"]),
               "gap_class_mix_random_pairs_pp": 100 * (mean["full"]["class_mix_random_pairs"] - mean["crop"]["class_mix_random_pairs"]),
               "gap_all_pairs_pp": 100 * (mean["full"]["all_pairs"] - mean["crop"]["all_pairs"]),
               "drop_full_pp": 100 * (mean["full"]["class_mix_random_pairs"] - mean["full"]["within_collisions"]),
               "drop_crop_pp": 100 * (mean["crop"]["class_mix_random_pairs"] - mean["crop"]["within_collisions"]),
               "note": "post hoc; descriptive; mean over five seeds; accuracies are fractions, gaps and drops are percentage points"}
    Path(out_json).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    macros = {"NPairMixFull": 100 * mean["full"]["class_mix_random_pairs"], "NPairMixCrop": 100 * mean["crop"]["class_mix_random_pairs"],
              "NPairAllFull": 100 * mean["full"]["all_pairs"], "NPairAllCrop": 100 * mean["crop"]["all_pairs"],
              "NPairMixGap": summary["gap_class_mix_random_pairs_pp"], "NPairAllGap": summary["gap_all_pairs_pp"],
              "NPairDropFull": summary["drop_full_pp"], "NPairDropCrop": summary["drop_crop_pp"]}
    lines = ["% Generated by experiments/same_symbol_pairs/baseline_random_pairs.py (post hoc, descriptive; reads results/results/*.npz).  Percent or percentage points."]
    lines += ["\\newcommand{\\%s}{%.2f}" % (name, value) for name, value in macros.items()]
    Path(out_tex).write_text("\n".join(lines) + "\n")
    for name in POLICIES:
        print("%s: within collisions %.2f%%, random pairs with the same class mix %.2f%%, all class pairs %.2f%%" % (
            name, 100 * mean[name]["within_collisions"], 100 * mean[name]["class_mix_random_pairs"], 100 * mean[name]["all_pairs"]))
    print("gap full - crop: within collisions %.2f, class-mix random pairs %.2f, all pairs %.2f points" % (
        summary["gap_within_collisions_pp"], summary["gap_class_mix_random_pairs_pp"], summary["gap_all_pairs_pp"]))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--check"]
    results_dir = Path(args[0]) if args else HERE / "results" / "results"
    if "--check" in sys.argv:
        check(results_dir)
    else:
        main(results_dir, Path(args[1]) if len(args) > 1 else HERE / "results" / "posthoc_random_pair_baseline.json",
             Path(args[2]) if len(args) > 2 else PAPER / "numbers_pairs_posthoc.tex")
