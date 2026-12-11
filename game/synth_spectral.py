"""Spectral reading of the synthetic factorised world (THEORY_DERIVATIONS.md section 3.6).   numpy only; exact algebra, nothing fitted.

Two views of one latent state a, b (synth_data.py): every factor j is kept with probability 1 - eps_j and otherwise redrawn uniformly, independently in the two views, so that
        P(b | a) = prod_j Q_j(b_j | a_j),     Q_j = (1 - e_j) I + (e_j / K_j) 1 1^T,     e_j = eps_j (2 - eps_j)        (THEORY_DERIVATIONS.md section 3.1).
Q = Q_1 x ... x Q_J is the augmentation-averaged transition operator of the population augmentation graph (HaoChen et al. 2021, Eq. 2-3: w_{xx'} = E_x[A(x|x_bar) A(x'|x_bar)], normalised adjacency
D^{-1/2} A D^{-1/2}; with uniform marginals it has the same spectrum as Q).

  spectrum        Q is self-adjoint with eigenvalue lambda_S = prod_{j in S} (1 - e_j) on the space of functions that depend on the factors of S only through mean-zero functions (the
                  'ANOVA' component S), of dimension prod_{j in S} (K_j - 1); S = {} is the constant, eigenvalue 1.
  block energy    for a code that cuts factor j into V_j equal blocks (V_j divides K_j) the cell-to-cell operator has the same eigenvalues with multiplicity prod_{j in S} (V_j - 1), and its squared
                  Frobenius norm (the 'energy' that a spectral factorisation can capture, HaoChen et al. Eq. 4) is  E = prod_j [1 + (V_j - 1)(1 - e_j)^2].
  two knapsacks   spectral value  sum_j ln[1 + (V_j - 1)(1 - e_j)^2]   and information value  sum_j C_{V_j}(e_j)  (C = log2 V - H_V(e), Proposition 3 of the derivations), both maximised over the
                  allocations V_j | K_j with prod V_j <= V.  Both are convex in log V_j, so both have corner solutions; best_allocations() finds them by enumeration.
  partition tax   the cell operator of ANY code with V cells has at most the energy of the V largest eigenvalues of Q (Ky Fan); top_energy() gives that bound, and the difference to the best product code
                  is what a hard word of V cells loses against a continuous representation of rank V - 1 in this sense.
"""
import itertools
import math

import numpy as np

import synth_data as S


def effective_eps(eps):
    return [x * (2 - x) for x in S.eps_vector(eps)]


# ----------------------------------------------------------------------------------------------------------------------------------------------
# the operator and its spectrum
# ----------------------------------------------------------------------------------------------------------------------------------------------
def q_matrix(k, e):
    return (1 - e) * np.eye(k) + e / k * np.ones((k, k))


def full_operator(sizes, e):
    """Kronecker product of the factor operators (first factor slowest): only for small worlds (the check against the formula)."""
    q = np.ones((1, 1))
    for k, ej in zip(sizes, e):
        q = np.kron(q, q_matrix(k, ej))
    return q


def spectrum(sizes, e):
    """[(S, lambda_S, multiplicity)] for every subset S of the factors, sorted by decreasing eigenvalue (ties: smaller subsets first)."""
    out = []
    for r in range(len(sizes) + 1):
        for sub in itertools.combinations(range(len(sizes)), r):
            out.append((sub, math.prod(1 - e[j] for j in sub), math.prod(sizes[j] - 1 for j in sub)))
    return sorted(out, key=lambda t: (-t[1], len(t[0])))


def top_energy(sizes, e, r):
    """Sum of the squares of the r largest eigenvalues of Q (counted with multiplicity, the constant included)."""
    left, total = r, 0.0
    for _, lam, mult in spectrum(sizes, e):
        take = min(left, mult)
        total += take * lam * lam
        left -= take
        if left == 0:
            break
    return total


# ----------------------------------------------------------------------------------------------------------------------------------------------
# block codes
# ----------------------------------------------------------------------------------------------------------------------------------------------
def block_energy(blocks, e):
    """Squared Frobenius norm of the cell-to-cell operator of the product of equal-block quantisers (V_j divides K_j)."""
    return math.prod(1 + (v - 1) * (1 - ej) ** 2 for v, ej in zip(blocks, e))


def cell_operator(sizes, blocks, e):
    """The cell-to-cell transition matrix of the product of equal-block quantisers, built from the full operator (only for small worlds)."""
    q = full_operator(sizes, e)
    idx = np.array(list(itertools.product(*[range(k) for k in sizes])))
    cell = np.zeros(len(idx), dtype=int)
    for j, (k, v) in enumerate(zip(sizes, blocks)):
        cell = cell * v + idx[:, j] // (k // v)
    n_cells = math.prod(blocks)
    onehot = np.zeros((len(idx), n_cells))
    onehot[np.arange(len(idx)), cell] = 1.0
    size = onehot.sum(0)
    return (onehot.T @ q @ onehot) / size[:, None]


def info_value(v, e):
    """C_V(e) in bits (Proposition 3 of THEORY_DERIVATIONS.md): the information of the V-block indicator about the other view's factor value."""
    if v == 1:
        return 0.0
    p, q = 1 - e + e / v, e / v
    h = -p * math.log2(p) - ((v - 1) * q * math.log2(q) if q > 0 else 0.0)
    return math.log2(v) - h


def spectral_value(v, e):
    return math.log(1 + (v - 1) * (1 - e) ** 2)


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def best_allocations(sizes, e, v_max, value, tol=1e-9):
    """All allocations (V_1, ..., V_J) with V_j | K_j and prod V_j <= v_max that maximise sum_j value(V_j, e_j); ties within tol are all returned."""
    scored = []
    for alloc in itertools.product(*[divisors(k) for k in sizes]):
        if math.prod(alloc) <= v_max:
            scored.append((sum(value(v, ej) for v, ej in zip(alloc, e)), alloc))
    top = max(s for s, _ in scored)
    return sorted(a for s, a in scored if s > top - tol), top


def compare_knapsacks(eps, vs=(4, 8, 16, 32, 64, 128)):
    """For one sharing structure: the best allocations under the information value and under the spectral value, for every vocabulary size."""
    sizes, e = S.SIZE_LIST, effective_eps(eps)
    out = {}
    for v in vs:
        bi, _ = best_allocations(sizes, e, v, info_value)
        bs, _ = best_allocations(sizes, e, v, spectral_value)
        tax = top_energy(sizes, e, v) - max(block_energy(a, e) for a in bs)
        out[v] = {"info": bi, "spectral": bs, "same": bi == bs, "partition_tax_energy": tax,
                  "energy_best_spectral_code": max(block_energy(a, e) for a in bs), "energy_top_v": top_energy(sizes, e, v)}
    return out


def main():
    print("effective noise e = eps (2 - eps); alloc order: shape, colour, pos, scale, bg; 'tax' = energy of the V largest eigenvalues minus the energy of the best product code")
    for name, eps in S.CONDITIONS.items():
        if name == "all_shared":
            continue
        print("\n%s  e = %s" % (name, ["%.2f" % x for x in effective_eps(eps)]))
        for v, r in compare_knapsacks(eps).items():
            print("  V=%3d  information %-22s spectral %-22s %s   tax %.3f (top-V energy %.3f)" % (v, r["info"][0], r["spectral"][0], "same" if r["same"] else "DIFFER", r["partition_tax_energy"], r["energy_top_v"]))


if __name__ == "__main__":
    main()
