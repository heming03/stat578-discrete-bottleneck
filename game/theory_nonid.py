"""Which shared factor a discrete word keeps is not identified by the referential game (2026-11-27):  python theory_nonid.py > runs_core/theory_nonid.txt

Setting (the synthetic world's factor model).  Independent uniform latent factors; each view is an independent noisy copy (factor j redrawn with probability eps_j); the pair channel between the two views
is Q = prod_j [(1 - e_j) I + e_j/K_j 11'] with e_j = eps_j (2 - eps_j).  The Sender sees view a and sends m = f(a) (deterministic, V symbols); the Receiver sees the other view b_T of the target among N
candidates, the other N - 1 being views of independent states.  Bayes posterior over candidates: proportional to P(m | b_c).  CE = E[-log posterior of the target] (the InfoNCE loss of the Bayes critic).

T1 (invariance).  For every permutation s of the states with Q(s b | s a) = Q(b | a) (s preserves the uniform prior), the joint law of (m, {P(m | b_c)}_c, T) is the same under f and f o s: change variables
    a' = s a, b'_c = s b_c, which has the law of (a, b), and P_{f o s}(m | b) = P_f(m | s b).  So CE and accuracy are equal for every N; the same holds for the minimum over receivers of the learned game for
    any critic score(m, r(b)) whose receiver class is closed under r -> r o s, and for the usage-balance term (it sees symbol frequencies only).  When the factors in a block B are copied exactly (e_j = 0),
    every permutation of the joint states of B is such an s: any two codes of B with the same multiset of cell sizes are exactly tied, whichever factors their cells follow.
T2 (profile).  For a code of exactly copied factors, P(m | b_c) = 1[f(b_c) = m] / (cell mass), so the posterior is uniform over the candidates in the target's cell: with i.i.d. candidates,
    CE = sum_m p_m E log(1 + Bin(N-1, p_m)) and accuracy = sum_m (1 - (1 - p_m)^N) / N: functions of the cell masses only.
T3 (equal noise, unequal cardinality).  A code that cuts one factor (K values, effective noise e) into V equal blocks gives the V-ary resample channel with the same e from the target's block to m, with
    uniform i.i.d. distractor blocks: the whole candidate experiment depends on (V, e) only.  So two factors with equal e are tied for every N even when K differs.  A larger e is a garbling of m
    (R_e2 = R_e1 R_e' with 1 - e2 = (1 - e1)(1 - e')): the less noisy factor is at least as good for every loss and every N (Blackwell), strictly better for CE when e1 < e2.

This script constructs, for the capacities of blocks E10 and E10b, two codes with identical cell sizes whose class shares differ as much as possible, evaluates CE and accuracy exactly (T2) and by an
independent Monte-Carlo of the full noisy game with distinct candidates (as in synth_theory.bayes_game_accuracy), computes the exact finite-N CE of product codes under noise on a shared factor, and checks T3.
No trained network enters.
"""
import math
from math import lgamma

import numpy as np
import torch

import synth_data as S
import synth_theory as T

N = 128
L6 = math.log2(6)


# ------------------------------------------------------------------ codes on the copied factors ------------------------------------------------------------------
def share_of_class(cell_of_state, class_of_state):
    """I(M; class) / log2 6 for a code given on uniform copied states"""
    n = cell_of_state.size
    joint = np.zeros((cell_of_state.max() + 1, 6))
    np.add.at(joint, (cell_of_state, class_of_state), 1.0 / n)
    pm, pc = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return max(0.0, float((joint[nz] * np.log2(joint[nz] / (pm @ pc)[nz])).sum() / L6))


def profile(code):
    return tuple(sorted(np.unique(code, return_counts=True)[1].tolist()))


def copied_states(Sc):
    """copied states as (class, competitor), class slowest"""
    c = np.repeat(np.arange(6), Sc)
    o = np.tile(np.arange(Sc), 6)
    return c, o


def g_code(Sc, V):
    """competitor-keeping code attaining g: competitor o gets floor(V/Sc) or one more symbols, its classes split evenly"""
    c, o = copied_states(Sc)
    base, extra = divmod(V, Sc)
    n_o = np.array([base + (1 if i < extra else 0) for i in range(Sc)])
    off = np.concatenate([[0], np.cumsum(n_o)[:-1]])
    n = np.minimum(n_o, 6)[o]
    return off[o] + (c * n) // 6


def class_full_code(Sc, V, sizes_needed):
    """a code whose symbol determines the class, with exactly the cell sizes `sizes_needed` (multiset), or None if none exists: split each class's Sc competitor states into cells of those sizes"""
    need = {}
    for s in sizes_needed:
        need[s] = need.get(s, 0) + 1
    kinds = sorted(need)
    assert len(kinds) <= 2, kinds
    plans = []                                                          # per class: (number of cells of each kind)
    a_kind, b_kind = kinds[0], kinds[-1]
    options = [(x, y) for x in range(Sc // a_kind + 1) for y in range(Sc // b_kind + 1) if a_kind * x + b_kind * y == Sc] if a_kind != b_kind else ([(Sc // a_kind, 0)] if Sc % a_kind == 0 else [])

    def search(k, left_a, left_b, chosen):
        if k == 6:
            return chosen if left_a == 0 and left_b == 0 else None
        for x, y in options:
            if x <= left_a and y <= left_b:
                r = search(k + 1, left_a - x, left_b - y, chosen + [(x, y)])
                if r is not None:
                    return r
        return None

    plans = search(0, need[a_kind], need.get(b_kind, 0) if a_kind != b_kind else 0, [])
    if plans is None:
        return None
    code = np.empty(6 * Sc, dtype=np.int64)
    sym = 0
    for k, (x, y) in enumerate(plans):
        o = 0
        for size in [a_kind] * x + [b_kind] * y:
            code[k * Sc + o: k * Sc + o + size] = sym
            sym += 1
            o += size
        assert o == Sc
    assert sym == V
    return code


def max_class_code(Sc, size):
    """equal cells of `size`, filled class by class (minimises H(class | M) among codes with these sizes)"""
    n = 6 * Sc
    assert n % size == 0
    return np.arange(n) // size


# ------------------------------------------------------------------ exact finite-candidate values ------------------------------------------------------------------
def binom_logpmf(k, n, p):
    if p <= 0:
        return np.where(k == 0, 0.0, -np.inf)
    if p >= 1:
        return np.where(k == n, 0.0, -np.inf)
    return np.array([lgamma(n + 1) - lgamma(x + 1) - lgamma(n - x + 1) for x in k]) + k * math.log(p) + (n - k) * math.log1p(-p)


def exact_noiseless(masses, n_cand=N):
    """T2: (CE in nats, accuracy) from the cell masses, i.i.d. candidates"""
    k = np.arange(n_cand)
    ce = acc = 0.0
    for p in masses:
        pmf = np.exp(binom_logpmf(k, n_cand - 1, p))
        ce += p * float((pmf * np.log1p(k)).sum())
        acc += (1 - (1 - p) ** n_cand) / n_cand
    return ce, acc


_COUNTS = {}


def counts(n):
    """all (n11, n10, n01, n00) with sum n, and the log multinomial coefficient"""
    if n not in _COUNTS:
        a, b, c = np.meshgrid(np.arange(n + 1), np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = a + b + c <= n
        a, b, c = a[keep], b[keep], c[keep]
        d = n - a - b - c
        lg = np.array([lgamma(i + 1) for i in range(n + 1)])
        coef = lg[n] - lg[a] - lg[b] - lg[c] - lg[d]
        _COUNTS[n] = (np.stack([a, b, c, d], 1).astype(float), coef)
    return _COUNTS[n]


def exact_product(cells, Kc, Ko, e_c, e_o, n_cand=N):
    """cells: list of (|G|, |C|) for product cells G x C of class and competitor values (they partition Kc x Ko); effective pair noise e_c on the class, e_o on the competitor.  Exact CE and accuracy, i.i.d.
    candidates: the weight of a candidate is P(m | b) up to a constant, a product of one factor per shared factor, and takes at most four values."""
    cnt, coef = counts(n_cand - 1)
    cache = {}
    ce = acc = 0.0
    for G, C in cells:
        if (G, C) not in cache:
            gc, oc = G / Kc, C / Ko
            zs = [(1, 1), (1, 0), (0, 1), (0, 0)]
            w = np.array([((1 - e_c) * zc + e_c * gc) * ((1 - e_o) * zo + e_o * oc) for zc, zo in zs])
            d = np.array([(gc if zc else 1 - gc) * (oc if zo else 1 - oc) for zc, zo in zs])
            with np.errstate(divide="ignore"):
                logd = np.log(d)
            with np.errstate(invalid="ignore"):
                terms = np.where(cnt > 0, cnt * logd, 0.0)
            logpmf = coef + terms.sum(1)
            pmf = np.exp(logpmf)
            S_ = cnt @ w
            qc, qo = (1 - e_c) + e_c * gc, (1 - e_o) + e_o * oc
            q = np.array([(qc if zc else 1 - qc) * (qo if zo else 1 - qo) for zc, zo in zs])
            v_ce = v_acc = 0.0
            for i in range(4):
                if q[i] <= 0:
                    continue
                v_ce += q[i] * float((pmf * np.log((w[i] + S_) / w[i])).sum())
                higher = (cnt[:, w > w[i] + 1e-15]).sum(1)
                ties = (cnt[:, np.abs(w - w[i]) <= 1e-15]).sum(1)
                v_acc += q[i] * float((pmf * (higher == 0) / (1.0 + ties)).sum())
            cache[(G, C)] = (v_ce, v_acc)
        p = G * C / (Kc * Ko)
        ce += p * cache[(G, C)][0]
        acc += p * cache[(G, C)][1]
    return ce, acc


# ------------------------------------------------------------------ independent Monte-Carlo of the full noisy game ------------------------------------------------------------------
def monte_carlo(code_full, eps, V, trials=20000, seed=1, n_cand=N):
    """code_full: symbol of every one of the 5,184 full states.  Distinct candidates, noisy views, Bayes receiver (the setup of synth_theory.bayes_game_accuracy), CE and accuracy"""
    Q = T.q_matrices(S.SIZE_LIST, T.effective_eps(eps))
    n = code_full.size
    a_ = torch.as_tensor(code_full, dtype=torch.long)
    W = torch.zeros(V, n, dtype=T.DT)
    W[a_, torch.arange(n)] = 1.0
    pmb = T.apply_ops(W.view(V, *S.SIZE_LIST), Q).reshape(V, n)
    pmb = (pmb / pmb.sum(0, keepdim=True)).numpy()                     # proportional to P(m | b) for a uniform b
    rng = np.random.default_rng(seed)
    strides, s_ = [], n
    for k in S.SIZE_LIST:
        s_ //= k
        strides.append(s_)
    e = [float(x) for x in S.eps_vector(eps)]

    def noisy(states):
        out = np.zeros_like(states)
        for k, st, ej in zip(S.SIZE_LIST, strides, e):
            f = (states // st) % k
            redraw = rng.random(states.shape) < ej
            f = np.where(redraw, rng.integers(0, k, states.shape), f)
            out += f * st
        return out

    ce = np.empty(trials)
    hit = np.empty(trials)
    for t in range(trials):
        cand = rng.choice(n, size=n_cand, replace=False)
        m = code_full[noisy(cand[:1])[0]]
        score = pmb[m, noisy(cand)]
        top = score.max()
        tied = np.isclose(score, top, rtol=0, atol=1e-12)
        hit[t] = (1.0 / tied.sum()) if tied[0] else 0.0
        ce[t] = -math.log(score[0] / score.sum())
    return ce.mean(), ce.std(ddof=1) / math.sqrt(trials), hit.mean(), hit.std(ddof=1) / math.sqrt(trials)


def factor_index_full():
    """the factor values of the 5,184 full states, first factor slowest"""
    n = int(np.prod(S.SIZE_LIST))
    idx = np.arange(n)
    stride, F = n, {}
    for f, k in zip(S.FACTORS, S.SIZE_LIST):
        stride //= k
        F[f] = (idx // stride) % k
    return F


def expand_to_full(code_copied, names):
    """a code given on the copied factors `names` (class first, slowest) -> the 5,184 full states"""
    F = factor_index_full()
    n = F["shape"].size
    j = np.zeros(n, dtype=np.int64)
    for f in names:
        j = j * S.SIZES[f] + F[f]
    return code_copied[j]


# ------------------------------------------------------------------ the report ------------------------------------------------------------------
def main():
    torch.set_num_threads(1)
    print("THE OBJECTIVE DOES NOT SAY WHICH EXACTLY COPIED FACTOR A WORD KEEPS (theory_nonid.py; N = %d candidates)\n" % N)
    print("A. Two codes with identical cell sizes (exact copied factors: d4 class x colour x position, 432 states; d0 class x colour, 48 states).  A keeps the competitors: it attains the chain-rule minimum")
    print("   of the class share for these cell sizes.  B determines the class (share 1) where a class-determining code with these sizes exists, otherwise it fills the cells class by class (d0 V = 8, 16).")
    print("   %-4s %-5s %-34s %-11s %-10s %-22s %-22s" % ("", "V", "cell sizes (count x size)", "share A", "share B", "CE exact (nats) A = B", "accuracy exact A = B"))
    worlds = {"d4": (72, ("shape", "colour", "pos"), "w7_pos0_s"), "d0": (8, ("shape", "colour"), "w6_colour_shared")}
    pairs = {}
    for w, V in (("d4", 72), ("d4", 96), ("d4", 128), ("d4", 160), ("d4", 192), ("d4", 256), ("d0", 8), ("d0", 16), ("d0", 24), ("d0", 32)):
        Sc = worlds[w][0]
        gc = g_code(Sc, V) if V >= Sc else None
        c, _ = copied_states(Sc)
        cf = class_full_code(Sc, V, list(profile(gc))) if gc is not None and len(set(profile(gc))) <= 2 else None
        if cf is None and len(set(profile(gc))) == 1:
            cf = max_class_code(Sc, profile(gc)[0])
        if cf is None:
            print("   %-4s %-5d no class-determining code with the cell sizes of the competitor-keeping code" % (w, V))
            continue
        assert profile(cf) == profile(gc)
        sa, sb = share_of_class(gc, c), share_of_class(cf, c)
        m = np.array(profile(gc)) / (6 * Sc)
        ce, acc = exact_noiseless(m)
        sizes, num = np.unique(profile(gc), return_counts=True)
        print("   %-4s %-5d %-34s %-11.3f %-10.3f %-22.6f %-22.6f" % (w, V, ", ".join("%d x %d" % (n_, s_) for s_, n_ in zip(sizes, num)), sa, sb, ce, acc))
        pairs[(w, V)] = (gc, cf)

    print("\nB. Independent Monte-Carlo of the full noisy game (distinct candidates, noisy views, 20,000 trials, common random numbers), codes of A")
    for w, V in (("d4", 72), ("d4", 160), ("d0", 24)):
        Sc, names, cond = worlds[w]
        for lab, code in zip(("A (competitor-keeping)", "B (class-determining)"), pairs[(w, V)]):
            ce, ce_se, acc, acc_se = monte_carlo(expand_to_full(code, names), dict(S.CONDITIONS[cond]), V)
            print("   %-3s V=%-4d %-24s CE %.4f +- %.4f   accuracy %.5f +- %.5f" % (w, V, lab, ce, ce_se, acc, acc_se))

    print("\nC. Noise on the competitor breaks the tie (d0: class x colour; exact product-code values, i.i.d. candidates).  'colour' = the code that keeps colour and splits the classes; 'class' = the code that")
    print("   determines the class; eps = redraw probability of the colour per view (effective pair noise e = eps (2 - eps)).  Gap = CE(colour) - CE(class) > 0: the objective prefers the class code.")
    designs = {
        6: ("class: 6 x (1 class, all colours)", [(1, 8)] * 6, "colour: 8 colours into 6 groups (2,2,1,1,1,1), all classes", [(6, 2)] * 2 + [(6, 1)] * 4),
        8: ("class: 4 x (1, 8) + 4 x (1, 4)", [(1, 8)] * 4 + [(1, 4)] * 4, "colour: 8 x (all classes, 1 colour)", [(6, 1)] * 8),
        24: ("class: 24 x (1 class, 2 colours)", [(1, 2)] * 24, "colour: 24 x (2 classes, 1 colour)", [(2, 1)] * 24),
    }
    eps_grid = (0.0, 0.02, 0.05, 0.1, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0)
    for V, (la, ca, lb, cb) in designs.items():
        print("   V = %-3d %s  |  %s" % (V, la, lb))
        for eps in eps_grid:
            e = eps * (2 - eps)
            ce_a, acc_a = exact_product(ca, 6, 8, 0.0, e)
            ce_b, acc_b = exact_product(cb, 6, 8, 0.0, e)
            print("      eps %.2f (e %.3f):  CE class %.4f  colour %.4f  gap %+.4f nats (%+.4f bit)   accuracy class %.4f colour %.4f" % (eps, e, ce_a, ce_b, ce_b - ce_a, (ce_b - ce_a) / math.log(2), acc_a, acc_b))

    print("\nD. Check of the product-code formula against the Monte-Carlo of the noisy game (V = 24, colour eps 0.15, position redrawn, size and background 0.3: the strict world w8_strict)")
    c48, o48 = np.repeat(np.arange(6), 8), np.tile(np.arange(8), 6)
    cls = c48 * 4 + o48 // 2
    col = o48 * 3 + c48 // 2
    for lab, code, cells in (("class", cls, [(1, 2)] * 24), ("colour", col, [(2, 1)] * 24)):
        e = 0.15 * 1.85
        ex = exact_product(cells, 6, 8, 0.0, e)
        ce, ce_se, acc, acc_se = monte_carlo(expand_to_full(code, ("shape", "colour")), dict(S.CONDITIONS["w8_strict"]), 24)
        print("   %-7s exact CE %.4f accuracy %.5f | Monte-Carlo CE %.4f +- %.4f accuracy %.5f +- %.5f" % (lab, ex[0], ex[1], ce, ce_se, acc, acc_se))

    print("\nE. T3: equal blocks of factors with different cardinalities but the same noise are tied for every N (class 6 -> 2 blocks of 3, colour 8 -> 2 blocks of 4); unequal noise favours the cleaner one")
    for e in (0.0, 0.2, 0.5):
        a = exact_product([(3, 8), (3, 8)], 6, 8, e, 0.0)
        b = exact_product([(6, 4), (6, 4)], 6, 8, 0.0, e)
        print("   e = %.1f on the cut factor:  class blocks CE %.6f acc %.6f | colour blocks CE %.6f acc %.6f" % (e, a[0], a[1], b[0], b[1]))
    a = exact_product([(3, 8), (3, 8)], 6, 8, 0.2, 0.0)
    b = exact_product([(6, 4), (6, 4)], 6, 8, 0.0, 0.3)
    print("   class noise 0.2 against colour noise 0.3:  class blocks CE %.6f | colour blocks CE %.6f (the cleaner class is better)" % (a[0], b[0]))


if __name__ == "__main__":
    main()
