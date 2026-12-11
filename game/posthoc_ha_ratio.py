"""POST HOC (written 2026-11-22 AFTER the five-seed table of block G existed; the registered HA' rule of the first gate used seeds 0-1 and is not changed by anything here).

    python posthoc_ha_ratio.py > runs_core/posthoc_ha_ratio.txt

The capacity-or-format question (HA'): is the channel-by-augmentation interaction of the 7-bit code about as large as that of a one-word channel of the same nominal capacity (V = 128)?  The ratio
I(7 bits) / I(V = 128) (raw scale, points) is read with the first gate's bands (>= 0.5 capacity-like, <= 0.33 format-like, else unresolved) for the seeds 0-1 of the first gate, for the confirmatory
seeds 2-4 and for all five seeds, each with a 95% bootstrap interval that resamples the seeds of the two cells independently (10,000 draws, fixed seed): the two cells are separate trainings, so there
is no seed pairing between them.  The same table is printed for 128 bits against V = 2048 (about the same interaction at two capacities, but different formats), a descriptive companion.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "runs_core")
BANDS = (0.33, 0.50)


def band(r):
    return "capacity-like" if r >= BANDS[1] else "format-like" if r <= BANDS[0] else "unresolved"


def ratio_ci(a, b, rng, n_boot=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    est = a.mean() / b.mean()
    draws = [rng.choice(a, len(a)).mean() / rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return est, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main():
    s = json.load(open(os.path.join(CORE, "core_summary.json")))
    per = {k: {int(sd): v for sd, v in s["interaction"][k]["per_seed"]["raw"].items()} for k in s["interaction"]}
    rng = np.random.default_rng(0)
    print("raw interaction per seed (points), from core_summary.json")
    for k in per:
        print("  %-16s %s" % (k, "  ".join("s%d %+.2f" % (sd, v) for sd, v in sorted(per[k].items()))))
    for num, den, note in (("7 bits", "one-hot V=128", "same nominal capacity (128 words / 7 bits), different format"), ("128 bits", "one-hot V=2048", "descriptive companion")):
        print("\nratio I(%s) / I(%s)  [%s]" % (num, den, note))
        for label, seeds in (("seeds 0-1 (the first gate's rule)", (0, 1)), ("seeds 2-4 (confirmatory)", (2, 3, 4)), ("all five seeds", (0, 1, 2, 3, 4))):
            a = [per[num][i] for i in seeds if i in per[num]]
            b = [per[den][i] for i in seeds if i in per[den]]
            if len(a) < 2 or len(b) < 2:
                print("  %-34s not enough seeds" % label)
                continue
            est, lo, hi = ratio_ci(a, b, rng)
            if min(len(a), len(b)) < 5:          # a percentile bootstrap of 2 or 3 seeds has too few distinct resamples to be an interval: show the ratio only
                print("  %-34s %.2f  [interval not shown, n < 5]  (n = %d, %d)  %s" % (label, est, len(a), len(b), band(est) if num == "7 bits" else ""))
            else:
                print("  %-34s %.2f  [%.2f, %.2f]  (n = %d, %d)  %s" % (label, est, lo, hi, len(a), len(b), band(est) if num == "7 bits" else ""))
    print("\nbands of the first gate: >= %.2f capacity-like, <= %.2f format-like, else unresolved" % (BANDS[1], BANDS[0]))


if __name__ == "__main__":
    main()
