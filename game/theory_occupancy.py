"""Check of the occupancy proposition (paper, Proposition on occupancy; THEORY_NOTES 8).   python theory_occupancy.py > runs_core/theory_occupancy.txt

(1) Eight symbols used equally often and six equally likely classes: every integer coupling in units of 1/24 (each symbol holds 3 units, each class 4) is covered by dynamic programming over the multiset of the
units each class still needs (the objective H(class | M) = mean over symbols of the entropy of the symbol's row does not change when classes are renamed), giving the smallest H(class | M) exactly.
(2) Frequencies 1/6 (four symbols) and 1/12 (four): the coupling with four classes on one symbol each and two classes split over two symbols; its H(class | M) and the message entropy.
(3) The uniform marginal of eight symbols has message entropy 3 bit.
"""
import itertools
import math
from functools import lru_cache


def row_entropy(row, total):
    return -sum(c / total * math.log2(c / total) for c in row if c)


@lru_cache(maxsize=None)
def best(rows_left, need):
    """smallest sum over the remaining rows of the row entropy; need = sorted tuple of units each class still needs"""
    if rows_left == 0:
        return 0.0 if not any(need) else float("inf")
    out = float("inf")
    seen = set()
    for combo in itertools.product(*(range(min(3, n) + 1) for n in need)):
        if sum(combo) != 3:
            continue
        left = tuple(sorted(n - c for n, c in zip(need, combo)))
        key = (left, tuple(sorted(combo)))
        if key in seen:
            continue
        seen.add(key)
        out = min(out, row_entropy(combo, 3) + best(rows_left - 1, left))
    return out


def main():
    h_star = best(8, (4,) * 6) / 8
    print("(1) eight equally used symbols, six classes: smallest H(class | M) over all integer couplings = %.6f bit; (1/4) log2 3 = %.6f" % (h_star, 0.25 * math.log2(3)))
    assert abs(h_star - 0.25 * math.log2(3)) < 1e-12
    print("    most class information: log2 6 - h* = %.3f bit of %.3f" % (math.log2(6) - h_star, math.log2(6)))
    freq = [4] * 4 + [2] * 4                                          # in 24ths
    coupling = [[4 if k == m else 0 for k in range(6)] for m in range(4)] + [[2 if k == 4 + m // 2 else 0 for k in range(6)] for m in range(4)]
    assert [sum(r) for r in coupling] == freq and [sum(r[k] for r in coupling) for k in range(6)] == [4] * 6
    h2 = sum(sum(r) / 24 * row_entropy(r, sum(r)) for r in coupling)
    hm = -sum(f / 24 * math.log2(f / 24) for f in freq)
    print("(2) frequencies 4 x 1/6 and 4 x 1/12: H(class | M) of the coupling = %.6f, so I(M; class) = %.3f bit; message entropy H(M) = %.3f bit (perplexity %.2f)" % (h2, math.log2(6) - h2, hm, 2 ** hm))
    assert h2 == 0.0
    print("(3) eight equally used symbols: H(M) = %.3f bit" % math.log2(8))


if __name__ == "__main__":
    main()
