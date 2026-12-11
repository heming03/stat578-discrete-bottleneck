"""Post hoc, exploratory (2026-11-26, written while block E10 was running and before any of its results was read): the number of symbols used by the word after the different STARTS of blocks E8 and E8b
(pretraining of the two backbones).  A check of the reverse reading of the E7 pattern ('a word that comes to read the class keeps more symbols alive'): if so, a class-readable start should leave more symbols in use.

    python posthoc_e8_usedk.py > runs_core/posthoc_e8_usedk.txt          (CPU, seconds; no GPU, no network)

Per world, V and start: symbols used on the 5,184 clean states (codes.npy), the Sender's class bits and the word's share of the class, per seed.  Paired differences cb - none (the class readable to both
agents against a random start; same seeds).
"""
import glob
import json
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rows = {}
    for p in sorted(glob.glob(os.path.join(HERE, "runs_synth", "syn8_*", "eval.json")) + glob.glob(os.path.join(HERE, "runs_synth", "syn8b_*", "eval.json"))):
        d = os.path.dirname(p)
        cp = os.path.join(d, "codes.npy")
        if not os.path.exists(cp):
            continue
        parts = os.path.basename(d).split("_")
        blk, world, V, init, seed = parts[0], parts[1], int(parts[2][1:]), "_".join(parts[3:-1]), int(parts[-1][1:])
        r = json.load(open(p))
        rows.setdefault((world, V, init), {})[seed] = (int(np.unique(np.load(cp)).size), r["sender"]["shape"]["bits"], r["word"]["mi_frac"]["shape"], blk)
    print("POST HOC, EXPLORATORY: symbols used after the starts of E8 and E8b (%d cells)\n" % len(rows))
    for key in sorted(rows):
        v = rows[key]
        ss = sorted(v)
        print("  %-4s V=%-3d start %-5s (%s, n=%d)  k %5.1f [%s]   class bits %.2f   word's class share %.2f" % (key[0], key[1], key[2], v[ss[0]][3], len(ss), np.mean([v[s][0] for s in ss]),
              " ".join("%d" % v[s][0] for s in ss), np.mean([v[s][1] for s in ss]), np.mean([v[s][2] for s in ss])))
    print("\nPaired, class readable to both (cb) minus random start (none), same seeds: change of the symbols used [95% t interval] and of the word's class share")
    for (world, V, init) in sorted(rows):
        if init != "cb" or (world, V, "none") not in rows:
            continue
        a, b = rows[(world, V, "cb")], rows[(world, V, "none")]
        ss = sorted(set(a) & set(b))
        m, lo, hi = L.ci([a[s][0] - b[s][0] for s in ss])
        mp, lop, hip = L.ci([a[s][2] - b[s][2] for s in ss])
        print("  %-4s V=%-3d  k %+5.1f [%+.1f, %+.1f]   class share %+.2f [%+.2f, %+.2f]" % (world, V, m, lo, hi, mp, lop, hip))
    print("\nNot shown: what happens when the class is learned DURING the game (E7, E10), rather than given before it.")


if __name__ == "__main__":
    main()
