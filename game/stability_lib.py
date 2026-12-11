"""Metrics of block ST (protocol stability across checkpoints; analysis plan in report/REPORT_NOTES.md).  Pure functions on numpy arrays or torch tensors; no data set is imported here, so the tests run on any
machine (tests_stability_lib.py).  ARI and linear CKA are those of attr_lib (the project's earlier definitions)."""
import math

import numpy as np
import torch

import attr_lib as A


def relabel(x):
    """integer labels 0..k-1 in the order of first appearance of the sorted values; returns (labels, k)"""
    u, inv = np.unique(np.asarray(x), return_inverse=True)
    return inv.astype(np.int64), int(u.size)


def entropy_bits(x):
    _, c = np.unique(np.asarray(x), return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def joint_entropy_bits(a, b):
    a, na = relabel(a)
    b, nb = relabel(b)
    return entropy_bits(a * nb + b)


def vi_bits(a, b):
    """variation of information H(a|b) + H(b|a) in bits (0 = the same partition)"""
    return max(0.0, 2 * joint_entropy_bits(a, b) - entropy_bits(a) - entropy_bits(b))


def ari(a, b):
    a, na = relabel(a)
    b, nb = relabel(b)
    return float(A.ari(torch.as_tensor(a), torch.as_tensor(b), na, nb))


def hungarian_min(cost):
    """minimum-cost assignment of the rows of an n x m cost matrix (n <= m) to distinct columns; returns the column of every row.  The O(n^2 m) shortest augmenting path method with potentials."""
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    assert n <= m, "rows must not outnumber columns"
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)                 # p[j]: row (1-based) assigned to column j
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used
            free[0] = False
            cur = cost[i0 - 1] - u[i0] - v[1:]
            better = free[1:] & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv, np.inf)
            j1 = int(np.argmin(cand))
            delta = cand[j1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col = np.full(n, -1)
    for j in range(1, m + 1):
        if p[j] > 0:
            col[p[j] - 1] = j - 1
    return col


def matched_agreement(a, b):
    """share of items that agree after the best one-to-one relabelling of a's symbols onto b's (symbols without a partner count as disagreements)"""
    a, na = relabel(a)
    b, nb = relabel(b)
    cont = np.zeros((na, nb))
    np.add.at(cont, (a, b), 1)
    if na > nb:
        cont = cont.T
    col = hungarian_min(-cont)
    return float(cont[np.arange(cont.shape[0]), col].sum() / a.size)


def literal_agreement(a, b):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def pair_agreement(S):
    """S: (items, K views).  Mean over the K(K-1)/2 view pairs of the share of items with the same symbol: an unbiased estimate of E_x sum_m P(m | x)^2"""
    S = np.asarray(S)
    K = S.shape[1]
    vals = [np.mean(S[:, i] == S[:, j]) for i in range(K) for j in range(i + 1, K)]
    return float(np.mean(vals))


def knn_indices(X, k=10, chunk=2000):
    """cosine k nearest neighbours of every row (itself excluded)"""
    Z = torch.nn.functional.normalize(X.float(), dim=1)
    out = []
    for i in range(0, Z.size(0), chunk):
        s = Z[i:i + chunk] @ Z.T
        rows = torch.arange(s.size(0), device=Z.device)
        s[rows, rows + i] = -float("inf")
        out.append(s.topk(k, dim=1).indices)
    return torch.cat(out)


def knn_overlap(na, nb):
    """mean share of common neighbours of two neighbour tables (items, k)"""
    na, nb = na.cpu(), nb.cpu()
    return float((na.unsqueeze(2) == nb.unsqueeze(1)).any(2).float().mean())


def kmeans(X, k, seed, n_init=4, iters=100):
    """k-means (k-means++ start drawn from a CPU generator) on the rows of X, L2-normalised first; the best of n_init starts by inertia.  Centroid sums use a matrix product (deterministic on a GPU,
    unlike scatter_add)."""
    Z = torch.nn.functional.normalize(X.float(), dim=1)
    n = Z.size(0)
    g = torch.Generator().manual_seed(seed)
    best = None
    for _ in range(n_init):
        first = int(torch.randint(0, n, (1,), generator=g))
        C = Z[first:first + 1].clone()
        d2 = ((Z - C[0]) ** 2).sum(1)
        for _j in range(1, k):
            p = (d2 / d2.sum()).clamp_min(0).cpu()
            if not float(p.sum()) > 0:
                p = torch.ones(n) / n
            idx = int(torch.multinomial(p, 1, generator=g))
            C = torch.cat([C, Z[idx:idx + 1]])
            d2 = torch.minimum(d2, ((Z - Z[idx]) ** 2).sum(1))
        lab = None
        for _it in range(iters):
            dist = torch.cdist(Z, C)
            new = dist.argmin(1)
            if lab is not None and torch.equal(new, lab):
                break
            lab = new
            onehot = torch.nn.functional.one_hot(lab, k).to(Z.dtype)
            counts = onehot.sum(0)
            sums = onehot.T @ Z
            keep = counts > 0
            C[keep] = sums[keep] / counts[keep].unsqueeze(1)
        inertia = float(torch.cdist(Z, C).gather(1, lab.unsqueeze(1)).pow(2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab.cpu().numpy())
    return best[1]


def linear_cka(x, y):
    return A.linear_cka(x, y)


def per_symbol_class(sym, y, classes):
    """per symbol in use: share of use, majority class, majority share, contribution to I(M; class) in bits (p_m KL(P(c|m) || P(c)))"""
    sym = np.asarray(sym)
    y = np.asarray(y)
    n = sym.size
    pc = np.bincount(y, minlength=classes) / n
    out = []
    for m in np.unique(sym):
        sel = sym == m
        pm = sel.mean()
        q = np.bincount(y[sel], minlength=classes) / sel.sum()
        nz = q > 0
        out.append(dict(symbol=int(m), use=float(pm), top_class=int(q.argmax()), purity=float(q.max()), mi_contrib=float(pm * (q[nz] * np.log2(q[nz] / pc[nz])).sum())))
    return out


def effective_vocabulary(sym):
    return float(2 ** entropy_bits(sym))


def total_variance(X):
    X = X.double()
    return float(((X - X.mean(0)) ** 2).sum(1).mean())
