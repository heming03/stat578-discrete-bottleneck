"""Tests of the estimators of audit_dissociation.py (CPU, a few seconds):  python audit/tests_audit_dissociation.py
(1) the adjusted Rand index against a brute-force pair count; (2) the cross-entropy and accuracy of the game against a plain loop; (3) kappa on a planted world; (4) the t interval against scipy's;
(5) on the real data: the accuracy that this independent implementation gets for the end models of the 20 runs of block BT is within 0.005 of the trainer's (the pipeline rule of block XU), and its
InfoNCE bound is below log2 128."""
import itertools
import math
import os
import sys

import numpy as np
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit_dissociation as A          # noqa: E402


def main():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 4, 40), rng.integers(0, 5, 40)
    n = len(a)
    same_a = np.array([a[i] == a[j] for i, j in itertools.combinations(range(n), 2)])
    same_b = np.array([b[i] == b[j] for i, j in itertools.combinations(range(n), 2)])
    ri_num = ((same_a & same_b).sum() + (~same_a & ~same_b).sum()) / len(same_a)
    # brute-force adjusted Rand index from the pair counts: (sum_ij C(n_ij,2) - e) / (0.5 (sum_a + sum_b) - e)
    both, sa, sb, tot = (same_a & same_b).sum(), same_a.sum(), same_b.sum(), len(same_a)
    e = sa * sb / tot
    brute = (both - e) / (0.5 * (sa + sb) - e)
    assert abs(A.ari(a, b) - brute) < 1e-12, (A.ari(a, b), brute)
    assert abs(A.ari(a, a) - 1.0) < 1e-12 and abs(A.ari(a, (a + 1) % 4)) < 1.0 + 1e-12
    print("ari: agrees with the brute-force pair count (%.4f); identical labelings 1.0" % brute)
    # (2) the game against a loop written differently (scores per image)
    d, nn = 16, 600
    rep, emb = A.unit(rng.normal(size=(nn, d))), A.unit(rng.normal(size=(V := 128, d))).T
    words = rng.integers(0, 128, nn)
    perms = np.stack([rng.permutation(nn)[:4 * 128] for _ in range(3)]).astype(np.int64)
    ce, acc = A.game_ce_acc(words, rep, emb, perms, 0.1)
    tot_ce, hits, cnt = 0.0, 0, 0
    for p in perms:
        for i in range(0, len(p), 128):
            idx = p[i:i + 128]
            for r in range(128):
                s = np.array([emb[:, words[idx[r]]] @ rep[idx[c]] for c in range(128)]) / 0.1
                tot_ce += -(s[r] - np.log(np.exp(s - s.max()).sum()) - s.max())
                hits += int(s.argmax() == r)
                cnt += 1
    assert abs(ce - tot_ce / cnt) < 1e-9 and abs(acc - hits / cnt) < 1e-12, (ce, tot_ce / cnt, acc, hits / cnt)
    print("game_ce_acc: agrees with a per-image loop (CE %.4f, accuracy %.4f)" % (ce, acc))
    # (3) kappa on a planted world: end symbols are the images' own codes (accuracy 1 up to ties); snapshot-25 symbols are the same codes (kappa 1) or a random relabelling (kappa about 0)
    nn = 2048
    emb = np.eye(128)
    codes = rng.integers(0, 128, nn)
    rep = emb[:, codes].T
    perms = np.stack([rng.permutation(nn)[:15 * 128] for _ in range(3)]).astype(np.int64)
    k_same = A.kappa(codes, codes, rep, emb, perms)
    k_rand = A.kappa(rng.permutation(128)[codes], codes, rep, emb, perms)
    assert k_same > 0.99 and abs(k_rand) < 0.5, (k_same, k_rand)
    print("kappa: planted world kappa(same codes) %.3f, (random renaming) %.3f" % (k_same, k_rand))
    # (4) the t interval
    x = rng.normal(size=5)
    m, lo, hi = A.tci(x)
    h = student_t.ppf(0.975, 4) * x.std(ddof=1) / math.sqrt(5)
    assert abs(lo - (x.mean() - h)) < 1e-12 and abs(hi - (x.mean() + h)) < 1e-12
    print("tci: agrees with scipy's t quantile")
    # (4b) the within-condition correlation: a planted world in which the conditions differ a lot in both variables (strong correlation between the condition means, as in T4) while the runs inside a
    # condition are independent (within-condition correlation 0), and one in which the within-condition correlation is 0.6 on top of the condition offsets
    rng = np.random.default_rng(7)
    k, n = 12, 400
    off = np.linspace(0, 20, k)
    xs0 = [off[i] + rng.normal(size=n) for i in range(k)]
    ys0 = [off[i] + rng.normal(size=n) for i in range(k)]
    pooled_raw = float(np.corrcoef(np.concatenate(xs0), np.concatenate(ys0))[0, 1])
    assert pooled_raw > 0.95, pooled_raw
    assert abs(A.within_pearson(xs0, ys0)) < 0.06, A.within_pearson(xs0, ys0)
    z = [rng.normal(size=n) for _ in range(k)]
    xs1 = [off[i] + z[i] for i in range(k)]
    ys1 = [off[i] + 0.6 * z[i] + 0.8 * rng.normal(size=n) for i in range(k)]
    assert abs(A.within_pearson(xs1, ys1) - 0.6) < 0.05, A.within_pearson(xs1, ys1)
    # a group of identical values contributes nothing and does not break the estimator
    assert abs(A.within_pearson(xs1 + [np.ones(5)], ys1 + [np.ones(5)]) - A.within_pearson(xs1, ys1)) < 1e-12
    print("within_pearson: condition offsets (pooled r %.3f) do not leak into the within-condition r (%.3f); a planted 0.6 is recovered (%.3f)" % (pooled_raw, A.within_pearson(xs0, ys0), A.within_pearson(xs1, ys1)))
    # (4c) the paired difference: pairing is by seed and not by position (the lists come in different orders), unmatched seeds are dropped, and a planted offset of +3 with a per-seed shared component is
    # recovered with the width of the paired (not the unpaired) interval
    seeds = [0, 1, 2, 3, 4, 5]
    shared = rng.normal(scale=10.0, size=len(seeds))                       # a large seed effect that both lists carry
    noise = rng.normal(scale=0.3, size=len(seeds))
    runs_a = ["fullrun_s%d" % s for s in seeds]
    rows_a = [{"v": 50 + shared[i] + 3.0 + noise[i]} for i in range(len(seeds))]
    order = [3, 0, 5, 1, 2, 4]                                              # list b in another order, with seed 5 left out
    runs_b = ["croprun_s%d" % seeds[i] for i in order if seeds[i] != 5]
    rows_b = [{"v": 50 + shared[i]} for i in order if seeds[i] != 5]
    m, lo, hi, nb = A.paired_by_seed(runs_a, rows_a, runs_b, rows_b, "v")
    keep = [i for i in range(len(seeds)) if seeds[i] != 5]
    diffs = np.array([rows_a[i]["v"] - (50 + shared[i]) for i in keep])
    h = student_t.ppf(0.975, len(keep) - 1) * diffs.std(ddof=1) / math.sqrt(len(keep))
    assert nb == 5 and abs(m - diffs.mean()) < 1e-12 and abs(lo - (diffs.mean() - h)) < 1e-12 and abs(hi - (diffs.mean() + h)) < 1e-12, (m, lo, hi, nb)
    assert abs(m - 3.0) < 0.5 and (hi - lo) < 1.5, (m, lo, hi)             # the unpaired interval would be about 20 points wide
    assert A.paired_by_seed(runs_b, rows_b, runs_a, rows_a, "v")[0] == -m   # a - b changes sign with the order of the arguments
    print("paired_by_seed: pairs by seed (lists in different orders, one seed unmatched), mean %.3f [%.3f, %.3f] over %d seeds; sign flips with the arguments" % (m, lo, hi, nb))
    # (5) real data: the pipeline rule of block XU for this implementation
    d = A.Data()
    worst = 0.0
    for arm, pol in (("ep", "full"), ("ep", "crop"), ("lp", "full"), ("lp", "crop")):
        for s in range(5):
            run = "bt_V128_%s_%s_s%d" % (pol, arm, s)
            rep, emb, end = d.end_listener(run, "bt")
            acc = A.accuracy_with(end, A.unit(rep), emb, d.perms)
            worst = max(worst, abs(acc - float(d.z["bt"]["%s:metrics_acc:final" % run])))
            bits = A.nce_bits(A.game_ce_acc(end, A.unit(rep), emb, d.perms, 0.1)[0])
            assert 0 < bits < math.log2(128), (run, bits)
    assert worst <= 0.005, worst
    print("real data: this implementation's end accuracy is within %.5f of the trainer's for the 20 runs of block BT (rule: 0.005)" % worst)
    print("all audit_dissociation tests passed")


if __name__ == "__main__":
    main()
