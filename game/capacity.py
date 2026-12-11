"""Channel capacities of a V-symbol message (proposal, Section 3).

collision_bound(p, N)  A(p, N) = (1/N) * sum_v [1 - (1 - p_v)^N]
    Best accuracy of ANY Sender/Receiver pair whose symbols follow the marginal p, when the Sender sees only
    the target and the N candidates are i.i.d.  Give the Receiver the Sender's noise: the candidates' symbols
    are then i.i.d. with marginal p, and a Bayes Receiver picks uniformly among the candidates that carry
    the message, so Acc = E[number of distinct symbols among the candidates] / N.
uniform_bound(V, N)    A(V, N): the maximum over p.  The sum is concave in p and symmetric, so the uniform
    distribution is optimal.
label_cap(V, C)        min(log V, log C): the most class information (nats) one symbol can carry.
"""
import math

import numpy as np


def collision_bound(p, n):
    p = np.asarray(p, dtype=np.float64)
    return float(np.sum(1.0 - (1.0 - p) ** n) / n)


def uniform_bound(vocab, n):
    """A(V, N) = V/N (1 - (1 - 1/V)^N); written with log1p/expm1 so that it is also right for V = 2^128 (a k-bit message)."""
    return -vocab / n * math.expm1(n * math.log1p(-1.0 / vocab))


def label_cap(vocab, classes=10):
    return min(math.log(vocab), math.log(classes))


def usage(counts):
    """Symbol counts -> (empirical distribution, entropy in nats, exp(entropy), number of symbols used)."""
    counts = np.asarray(counts, dtype=np.float64)
    p = counts / counts.sum()
    nz = p[p > 0]
    h = float(-(nz * np.log(nz)).sum())
    return p, h, math.exp(h), int((counts > 0).sum())
