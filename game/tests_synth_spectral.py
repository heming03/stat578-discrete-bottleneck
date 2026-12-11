"""Tests of synth_spectral.py (the spectral reading of the factorised world).   OMP_NUM_THREADS=1 python tests_synth_spectral.py     (numpy, a few seconds)"""
import itertools
import math

import numpy as np

import synth_data as S
import synth_spectral as P

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def test_spectrum_against_eigendecomposition():
    sizes, e = [3, 4, 2], [0.0, 0.51, 0.75]
    q = P.full_operator(sizes, e)
    ev = np.sort(np.linalg.eigvalsh(q))[::-1]
    formula = sorted([lam for _, lam, mult in P.spectrum(sizes, e) for _ in range(mult)], reverse=True)
    check("the 24 eigenvalues of the Kronecker product equal the formula prod_{j in S}(1 - e_j) with multiplicity prod (K_j - 1) (largest gap %.1e)" % float(np.abs(ev - np.array(formula)).max()),
          len(formula) == 24 and float(np.abs(ev - np.array(formula)).max()) < 1e-12)
    check("the multiplicities add up to the number of states", sum(m for _, _, m in P.spectrum(S.SIZE_LIST, [0.1] * 5)) == S.N_STATES)
    check("the constant function has eigenvalue 1 and the operator is symmetric and stochastic", abs(ev[0] - 1) < 1e-12 and np.allclose(q, q.T) and np.allclose(q.sum(1), 1))


def test_block_energy_against_explicit_cell_operator():
    worst = 0.0
    sizes, e = [6, 4, 3], [0.0, 0.51, 1.0]
    for blocks in [(6, 1, 1), (3, 2, 1), (2, 4, 3), (1, 1, 3), (6, 4, 3), (2, 2, 1), (1, 1, 1)]:
        m = P.cell_operator(sizes, blocks, e)
        ev = np.sort(np.linalg.eigvalsh((m + m.T) / 2))[::-1]
        symmetric = bool(np.allclose(m, m.T))
        energy_matrix = float((m ** 2).sum())
        # eigenvalues of the cell operator: lambda_S with multiplicity prod_{j in S} (V_j - 1)
        formula = sorted([math.prod(1 - e[j] for j in sub) for r in range(4) for sub in itertools.combinations(range(3), r) for _ in range(math.prod(blocks[j] - 1 for j in sub))], reverse=True)
        worst = max(worst, abs(energy_matrix - P.block_energy(blocks, e)), float(np.abs(ev - np.array(formula)).max()))
        check("blocks %s: the cell operator is symmetric" % (blocks,), symmetric)
    check("block energy = squared Frobenius norm of the cell operator = sum of squared eigenvalues, and the cell eigenvalues follow the formula (largest gap %.1e)" % worst, worst < 1e-10)


def test_values_are_convex_in_bits():
    ok_s, ok_i = True, True
    for e in np.linspace(0.0, 1.0, 21):
        b = np.linspace(0.0, 10.0, 201)
        gs = np.array([math.log(1 + (2 ** x - 1) * (1 - e) ** 2) for x in b])
        ok_s &= bool((np.diff(gs, 2) > -1e-10).all())
        if e < 1.0:
            gi = np.array([P.info_value(2.0 ** x, e) if 2.0 ** x >= 1 else 0.0 for x in b])
            ok_i &= bool((np.diff(gi, 2) > -1e-9).all())
    check("the spectral value ln(1 + (2^b - 1) c), c = (1 - e)^2, is convex in b = log2 V on a grid of 21 noise levels (derivative u/(1 - c + u) is increasing in u = c 2^b)", ok_s)
    check("the information value C_V(e) is convex in b on the same grid (Proposition 3b)", ok_i)


ORIGINAL_CONDITIONS = ("colour_shared", "colour_unshared", "w2_colour_shared", "w2_colour_unshared", "w3_class_shared", "w5_class_only")     # the worlds of the first grid (36 cells, 2026-11-22)


def test_knapsacks_agree_almost_everywhere():
    n_same, n_all, differing = 0, 0, []                 # the original grid
    e_same, e_all, e_differing = 0, 0, []               # every condition of synth_data.CONDITIONS today (the worlds of blocks E6 to E8 came later)
    for name, eps in S.CONDITIONS.items():
        if name == "all_shared":
            continue
        for v, r in P.compare_knapsacks(eps).items():
            e_all += 1
            e_same += int(r["same"])
            if not r["same"]:
                e_differing.append((name, v))
            if name in ORIGINAL_CONDITIONS:
                n_all += 1
                n_same += int(r["same"])
                if not r["same"]:
                    differing.append((name, v))
            check("%s V=%d: the partition tax is non-negative (Ky Fan: %.3f)" % (name, v, r["partition_tax_energy"]), r["partition_tax_energy"] > -1e-9)
    check("information and spectral knapsacks give the same best product code in %d of %d (condition, V) cells of the original grid" % (n_same, n_all), (n_same, n_all) == (34, 36))
    check("the two cells of the original grid that differ are colour_shared V=64 and colour_unshared V=8 (%s)" % (differing,), sorted(differing) == [("colour_shared", 64), ("colour_unshared", 8)])
    check("over every condition of today (the later worlds included) they agree in %d of %d cells; the five cells that differ are the two above, w7_pos2_u V=32 and w8_strict V=4 and V=16 (%s)" % (e_same, e_all, e_differing),
          (e_same, e_all) == (103, 108) and sorted(e_differing) == [("colour_shared", 64), ("colour_unshared", 8), ("w7_pos2_u", 32), ("w8_strict", 4), ("w8_strict", 16)])


def test_reported_examples():
    sizes, e = S.SIZE_LIST, P.effective_eps(S.CONDITIONS["colour_shared"])
    r = P.compare_knapsacks(S.CONDITIONS["colour_shared"], vs=(32,))[32]
    check("colour shared, V = 32: the best product code is colour x background(4 blocks), and it loses nothing to the 32 largest eigenvalues (tax %.1e): a clean factor makes every interaction mode as good as the noisy factor's own" % r["partition_tax_energy"],
          r["spectral"] == [(1, 8, 1, 1, 4)] and abs(r["partition_tax_energy"]) < 1e-9)
    e_cu = P.effective_eps(S.CONDITIONS["colour_unshared"])
    r = P.compare_knapsacks(S.CONDITIONS["colour_unshared"], vs=(32,))[32]
    check("colour unshared, V = 32: the best product code spends 27 cells on a 3-block noisy factor (shape or size: a tie) x position(9) and loses %.2f of an energy of %.2f against the 32 largest eigenvalues"
          % (r["partition_tax_energy"], r["energy_top_v"]), sorted(r["spectral"]) == [(1, 1, 9, 3, 1), (3, 1, 9, 1, 1)] and r["partition_tax_energy"] > 1.0)
    top = P.spectrum(sizes, e)[:3]
    check("colour shared: the eigenvalue-1 space is the colour factor alone (7 non-constant modes), the next eigenvalue 0.49 has 18 singleton modes plus 126 colour-by-factor modes",
          top[0][1] == 1.0 and top[1][0] == (1,) and top[1][2] == 7 and abs(sum(m for s, lam, m in P.spectrum(sizes, e) if abs(lam - 0.49) < 1e-9) - 144) == 0)
    del e_cu


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all synth_spectral tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
