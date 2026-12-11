"""Tests of synth_theory.py.   python tests_synth_theory.py     (CPU, about a minute)"""
import math

import numpy as np
import torch

import synth_data as S
import synth_theory as T

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def test_closed_form():
    ok, worst = True, 0.0
    for k, vs in ((8, (2, 4, 8)), (6, (2, 3, 6)), (9, (3, 9))):
        for e in (0.0, 0.2, 0.5, 0.9):
            curve = T.single_factor_curve(k, e)
            for v in vs:
                d = abs(curve[v] - T.closed_form(v, e))
                worst = max(worst, d)
                ok &= d < 1e-9
    check("the best V-block partition of one factor equals the closed form C_V(e) when V divides K (largest gap %.1e)" % worst, ok)
    # unequal blocks (V does not divide K) are never better than the best of the neighbouring equal-block values
    c = T.single_factor_curve(8, 0.5)
    check("exhaustive optimum is increasing in the number of blocks", all(c[v + 1] >= c[v] - 1e-12 for v in range(1, 8)))
    check("with e = 0 the optimum is log2 of the number of blocks for equal blocks", abs(T.single_factor_curve(8, 0.0)[4] - 2.0) < 1e-9)


def test_convexity():
    worst = 0.0
    for e in np.linspace(0.02, 0.98, 25):
        c = [T.closed_form(2 ** b, float(e)) for b in range(0, 12)]
        d2 = [c[b + 1] - 2 * c[b] + c[b - 1] for b in range(1, 11)]
        worst = min(worst, min(d2))
    check("C_V(e) is convex in log2 V on a grid of 25 noise levels and b = 0..11 (smallest second difference %.2e)" % worst, worst > -1e-12)
    # the slope tends to 1 - e
    e = 0.4
    slope = T.closed_form(2 ** 20, e) - T.closed_form(2 ** 19, e)
    check("the marginal value of a bit tends to 1 - e (%.4f vs %.4f)" % (slope, 1 - e), abs(slope - (1 - e)) < 1e-4)


def test_convexity_proof():
    """Proposition 3b of THEORY_DERIVATIONS.md: dC/dt = (1 - e) - e ln(1 + aV)/V and d2C/dt2 = (e/V)[ln(1 + z) - z/(1 + z)] >= 0, t = ln V, a = (1 - e)/e, z = aV (nats)."""
    def c_nats(t, e):
        V = math.exp(t)
        p, q = 1 - e + e / V, e / V
        return t + p * math.log(p) + (V - 1) * q * math.log(q)
    worst, nonneg = 0.0, True
    h = 1e-3
    for e in (0.05, 0.2, 0.5, 0.8, 0.95):
        a = (1 - e) / e
        for t in np.linspace(0.1, 8, 30):
            V = math.exp(t)
            z = a * V
            d1 = (c_nats(t + h, e) - c_nats(t - h, e)) / (2 * h)
            d2 = (c_nats(t + h, e) - 2 * c_nats(t, e) + c_nats(t - h, e)) / h ** 2
            f1 = (1 - e) - e * math.log1p(z) / V
            f2 = (e / V) * (math.log1p(z) - z / (1 + z))
            worst = max(worst, abs(d1 - f1), abs(d2 - f2))
            nonneg &= f2 >= 0
    check("the derivative formulas of the convexity proof agree with finite differences of the closed form (largest gap %.1e) and the second derivative is non-negative" % worst, worst < 1e-5 and nonneg)


def test_dib_matches_exhaustive():
    rng_cases = [((2, 2, 2), (0.0, 0.5, 0.8), 3), ((2, 2, 2), (0.3, 0.3, 0.3), 4), ((2, 3, 2), (0.0, 0.4, 0.7), 2), ((2, 2, 2), (0.0, 0.0, 0.6), 2)]
    ok = True
    for sizes, eps, V in rng_cases:
        e_eff = [e * (2 - e) for e in eps]
        best = T.exhaustive_best(list(sizes), e_eff, V)
        _, _, got = T.best_code(list(sizes), e_eff, V, restarts=60, seed=3)
        gap = best - got
        print("   sizes %s eps %s V=%d: exhaustive %.6f, Lloyd %.6f (gap %.1e)" % (sizes, eps, V, best, got, gap))
        ok &= gap < 1e-9
    check("the Lloyd iteration with restarts finds the exhaustive optimum on tiny worlds", ok)


def test_corner_cases():
    sizes = S.SIZE_LIST
    e0 = [0.0] * 5
    _, h, i = T.best_code(sizes, [0.0, 0.0, 0.5, 0.5, 0.5], 8, restarts=10, seed=1)
    check("a factor shared exactly with K = V = 8 values is fully encoded: I = 3 bits (got %.4f)" % i, abs(i - 3.0) < 1e-6)
    a, _, i2 = T.best_code(sizes, [1.0 - 0.0] * 5, 8, restarts=3, seed=1)
    check("with every effective noise 1 no code carries information (got %.2e)" % i2, abs(i2) < 1e-9)
    # a random code is worse than the optimum
    _, _, ibest = T.best_code(sizes, T.effective_eps(S.CONDITIONS["colour_shared"]), 16, restarts=10, seed=2)
    irand = T.random_code_information(sizes, T.effective_eps(S.CONDITIONS["colour_shared"]), 16)
    check("the optimal code beats a random code (%.3f vs %.3f bits)" % (ibest, irand), ibest > irand + 0.1)
    # information bounds: I(M;b) <= H(M) <= log2 V and I(M;b) <= I(a;b) = sum of the cross-view information of all factors
    cv = sum(S.cross_view_information(S.CONDITIONS["colour_shared"]).values())
    ok = True
    for V in (4, 16, 64):
        _, h, i = T.best_code(sizes, T.effective_eps(S.CONDITIONS["colour_shared"]), V, restarts=6, seed=4)
        ok &= i <= h + 1e-9 and h <= math.log2(V) + 1e-9 and i <= cv + 1e-9
    check("I(M; b) <= H(M) <= log2 V and I(M; b) <= I(a; b) (data processing)", ok)


def test_separable_codes_are_a_certificate():
    """A numerical optimum below the best separable code is a local optimum, not an optimum: the search must never end below it (the first version of the search did, at V >= 16)."""
    ok, worst = True, 0.0
    for cond, V in (("colour_shared", 16), ("colour_shared", 64), ("colour_unshared", 16), ("colour_unshared", 128)):
        e_eff = T.effective_eps(S.CONDITIONS[cond])
        sep = T.separable_codes(S.SIZE_LIST, e_eff, V)
        _, _, got = T.best_code(S.SIZE_LIST, e_eff, V, restarts=4, seed=1)
        gap = sep[0][0] - got
        worst = max(worst, gap)
        ok &= gap < 1e-9
    check("the search ends at or above the best separable code (largest shortfall %.1e)" % worst, ok)
    # the per-factor partitions reproduce the closed form
    best = T.single_factor_best_partitions(8, 0.5)
    check("single_factor_best_partitions matches the closed form for V | K", all(abs(best[v][0] - T.closed_form(v, 0.5)) < 1e-9 for v in (1, 2, 4, 8)))


def test_bayes_accuracy():
    sizes = S.SIZE_LIST
    n = int(np.prod(sizes))
    ident = torch.arange(n)
    acc = T.bayes_game_accuracy(ident, sizes, [0.0] * 5, n, trials=300)
    check("with eps = 0 and one symbol per state the Bayes receiver is always right (got %.3f)" % acc, acc > 0.999)
    const = torch.zeros(n, dtype=torch.long)
    acc = T.bayes_game_accuracy(const, sizes, [0.0] * 5, 1, trials=600)
    check("a constant message gives chance 1/128 (got %.4f)" % acc, abs(acc - 1 / 128) < 0.008)
    # exact copy, equal cells, uniform symbols: the collision bound A(V, N) = V/N (1 - (1 - 1/V)^N) is attained
    rng = np.random.default_rng(0)
    for V in (8, 32):
        g = torch.as_tensor(rng.permutation(np.arange(n) % V), dtype=torch.long)
        acc = T.bayes_game_accuracy(g, sizes, [0.0] * 5, V, trials=3000, seed=V)
        bound = V / 128 * (1 - (1 - 1 / V) ** 128)
        check("eps = 0, V = %d: Bayes accuracy %.4f attains the collision bound A(V, N) = %.4f" % (V, acc, bound), abs(acc - bound) < 0.01)
    # with noise it can only get worse
    acc_noisy = T.bayes_game_accuracy(g, sizes, [0.3] * 5, 32, trials=1500, seed=5)
    check("noise lowers the Bayes accuracy (%.4f < %.4f)" % (acc_noisy, bound), acc_noisy < bound)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all synth_theory tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
