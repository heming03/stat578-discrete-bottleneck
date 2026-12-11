"""Tests of stability_lib.py on constructed inputs (CPU, seconds):  python tests_stability_lib.py"""
import itertools

import numpy as np
import torch

import stability_lib as L


def run():
    rng = np.random.default_rng(0)
    # Hungarian against brute force (small) and scipy (larger, when available)
    for n, m in ((3, 3), (4, 6), (5, 5)):
        for _ in range(30):
            C = rng.integers(0, 20, (n, m)).astype(float)
            col = L.hungarian_min(C)
            assert len(set(col.tolist())) == n
            best = min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
            assert abs(C[np.arange(n), col].sum() - best) < 1e-9, (n, m, C, col)
    try:
        from scipy.optimize import linear_sum_assignment
        for n, m in ((40, 40), (60, 128), (128, 128)):
            for _ in range(5):
                C = rng.random((n, m))
                r, c = linear_sum_assignment(C)
                col = L.hungarian_min(C)
                assert abs(C[np.arange(n), col].sum() - C[r, c].sum()) < 1e-9
        print("hungarian: equals brute force and scipy")
    except ImportError:
        print("hungarian: equals brute force (scipy not here)")
    # partitions
    a = rng.integers(0, 8, 5000)
    perm = rng.permutation(8)
    b = perm[a]
    assert abs(L.ari(a, b) - 1) < 1e-12 and L.vi_bits(a, b) < 1e-9 and abs(L.matched_agreement(a, b) - 1) < 1e-12
    assert L.literal_agreement(a, b) < 0.5
    c = rng.integers(0, 8, 5000)
    assert abs(L.ari(a, c)) < 0.01 and L.vi_bits(a, c) > 5.9 and L.matched_agreement(a, c) < 0.17
    fine = a * 2 + rng.integers(0, 2, 5000)                       # a refinement into twice the symbols
    assert abs(L.vi_bits(a, fine) - L.entropy_bits(fine) + L.entropy_bits(a)) < 1e-9
    assert abs(L.matched_agreement(fine, a) - L.matched_agreement(a, fine)) < 1e-12
    assert abs(L.entropy_bits(np.arange(16)) - 4) < 1e-12 and abs(L.effective_vocabulary(np.repeat(np.arange(4), 10)) - 4) < 1e-9
    S = np.stack([a, a, c], 1)
    assert abs(L.pair_agreement(S) - (1 + 2 * np.mean(a == c)) / 3) < 1e-12
    # neighbours and k-means on separated clusters
    centers = torch.randn(5, 32, generator=torch.Generator().manual_seed(1)) * 8
    lab = torch.arange(600) % 5
    X = centers[lab] + torch.randn(600, 32, generator=torch.Generator().manual_seed(2))
    km = L.kmeans(X, 5, seed=0)
    assert L.ari(km, lab.numpy()) > 0.99, L.ari(km, lab.numpy())
    assert np.array_equal(L.kmeans(X, 5, seed=0), km), "k-means with a fixed seed must repeat"
    nn1 = L.knn_indices(X, k=10, chunk=128)
    assert L.knn_overlap(nn1, nn1) == 1.0 and nn1.shape == (600, 10)
    assert all(i not in nn1[i].tolist() for i in range(0, 600, 37))
    Y = torch.randn(600, 32, generator=torch.Generator().manual_seed(3))
    assert L.knn_overlap(nn1, L.knn_indices(Y)) < 0.1
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(4)))
    assert abs(L.linear_cka(X, X @ Q) - 1) < 1e-6 and L.linear_cka(X, Y) < 0.2
    # per-symbol class information adds up to I(M; class)
    y = rng.integers(0, 10, 4000)
    m = np.where(rng.random(4000) < 0.7, y % 4, rng.integers(0, 4, 4000))
    rows = L.per_symbol_class(m, y, 10)
    mi = L.entropy_bits(m) + L.entropy_bits(y) - L.joint_entropy_bits(m, y)
    assert abs(sum(r["mi_contrib"] for r in rows) - mi) < 1e-9
    assert abs(sum(r["use"] for r in rows) - 1) < 1e-12
    print("all stability-lib tests passed")


if __name__ == "__main__":
    run()
