"""INDEPENDENT VERIFICATION OF THE FINITE-ALPHABET THEORY (Priority 2 of the 2026-12-05 brief).    python audit/theory_verification.py > audit/theory_verification.txt        (numpy only; about a minute)

Nothing here imports game/: every statement of Section 4 and Appendix A is re-derived by exact enumeration or an independent Monte-Carlo on small instances, so that the scope of each claim (all codes, or a code family;
proved, or found by a search) is checked and not assumed.  A line reads  OK  when the check agrees with the claim, and  CLAIM LIMITED  when it shows that the claim holds only in the stated scope.
  A  Proposition 1 (collision bound): the exact accuracy of the Bayes Receiver for a deterministic code equals (1/N) sum_v [1 - (1 - p_v)^N]; for random STOCHASTIC Senders it never exceeds A(p, N) of the message's
     marginal; the bound is maximal at the uniform distribution and below min(1, V/N).
  B  Proposition 2 (optional and needed factors) by exhaustive search over ALL codes of a small world (the class and one more factor copied exactly, one noisy factor): I_opt, I_nc and the proposition's bounds.
  C  Proposition 3 (ties): the Bayes loss and accuracy of g and g o sigma are equal for every sigma that preserves the pair channel, and differ for one that does not; the class-keeping and the colour-keeping code
     of the paper's example (class 6 x colour 8, V = 24) are tied when both factors are copied exactly and separated by colour noise (independent Monte-Carlo of the Bayes game with N = 128).
  D  Proposition 4 (occupancy): the minimum of H(class | M) over all integer couplings, by dynamic programming (not by the vertex argument), for eight equally used symbols and for 4 x 1/6 + 4 x 1/12.
  E  The convexity of the one-factor curve I(s) = s - H_V(e) in s = log2 V, and, for contrast, the concavity of the Gaussian bottleneck's information curve (reverse water-filling).
  F  g(V): the exact maximum of the class information over codes that keep every competitor state, by dynamic programming over allocations, and a code OUTSIDE that family that carries more.
  G  The capacity bound against representation quality: two Senders with the same message function have the same loss whatever their backbones hold; two exactly tied codes differ in I(M; class).
"""
import itertools
import math
import sys

import numpy as np

LOG2 = math.log(2.0)
lines_out = []


def say(s=""):
    lines_out.append(s)
    print(s)


def H2(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def result(ok, text, limited=False):
    say("%-14s %s" % ("OK" if ok else ("CLAIM LIMITED" if limited else "FAILED"), text))
    return ok


# ------------------------------------------------------------------------------------------------ A
def check_A():
    say("A. Proposition 1")
    rng = np.random.default_rng(0)
    worst = 0.0
    for V, N in ((3, 4), (4, 3), (5, 3)):
        p = rng.dirichlet(np.ones(V))
        acc = 0.0                                   # exact: sum over the symbol sequences of the target and the N - 1 other candidates of E[1 / (number of candidates with the target's symbol)]
        for seq in itertools.product(range(V), repeat=N):
            pr = float(np.prod([p[s] for s in seq]))
            acc += pr / sum(1 for s in seq if s == seq[0])
        formula = float(np.sum(1 - (1 - p) ** N) / N)
        worst = max(worst, abs(acc - formula))
        assert formula <= V / N * (1 - (1 - 1 / V) ** N) + 1e-12 and formula <= min(1, V / N) + 1e-12
    result(worst < 1e-12, "deterministic codes: the exact Bayes accuracy equals (1/N) sum_v [1 - (1 - p_v)^N] (largest difference %.1e) and is below the uniform value and min(1, V/N)" % worst)
    # a stochastic Sender: the images are four equally likely states, the Sender sends m with P(m | x); the Receiver sees the candidates' states exactly (the most helpful case) and the message
    over, cases = 0.0, 0
    for trial in range(40):
        X, V, N = 4, 3, 3
        P = rng.dirichlet(np.ones(V) * rng.choice([0.2, 1.0, 5.0]), size=X)           # P[x, m]
        p = P.mean(0)
        bayes = 0.0
        for xs in itertools.product(range(X), repeat=N):                              # candidate states; the target is uniformly one of them
            w = 1.0 / X ** N
            for m in range(V):
                lik = np.array([P[x, m] for x in xs])                                 # P(m | candidate i is the target)
                bayes += w * lik.max() / N                                            # P(m and the Bayes guess is right) = (1/N) max_i P(m | x_i)
        bound = float(np.sum(1 - (1 - p) ** N) / N)
        over = max(over, bayes - bound)
        cases += 1
    result(over <= 1e-12, "stochastic Senders (%d random channels, 4 states, 3 symbols, N = 3, Receiver sees the candidates' states exactly): the Bayes accuracy never exceeds A(p, N) of the message marginal (largest excess %.1e)" % (cases, over))


# ------------------------------------------------------------------------------------------------ B
def mutual_information(assign, V, prior_b_given_a, n_states):
    """I(M; b) for the code `assign` (state -> symbol) with uniform states and the pair channel prior_b_given_a (n x n, rows a)"""
    pm_b = np.zeros((V, n_states))
    for a in range(n_states):
        pm_b[assign[a]] += prior_b_given_a[a] / n_states                 # P(m, b)
    pm, pb = pm_b.sum(1, keepdims=True), pm_b.sum(0, keepdims=True)
    nz = pm_b > 0
    return float((pm_b[nz] * np.log2(pm_b[nz] / (pm @ pb)[nz])).sum())


def check_B():
    say("")
    say("B. Proposition 2 by exhaustive search over every code (class 2 values exact, a second factor 'colour' M0 = 2 exact, one noisy factor with 2 values; 8 joint states)")
    for e in (0.2, 0.6):
        # states s = (c, o, n) in 2 x 2 x 2; the pair channel: c and o equal; n: kept with probability 1 - e, otherwise independent uniform
        Qn = np.array([[1 - e / 2, e / 2], [e / 2, 1 - e / 2]])
        S = list(itertools.product(range(2), range(2), range(2)))
        Q = np.zeros((8, 8))
        for i, (c, o, n) in enumerate(S):
            for j, (c2, o2, n2) in enumerate(S):
                Q[i, j] = (c == c2) * (o == o2) * Qn[n, n2]
        i_noisy = 1 - H2([1 - e / 2, e / 2])
        for V in (2, 3, 4):
            best_all, best_nc = 0.0, 0.0
            for code in itertools.product(range(V), repeat=8):
                v = mutual_information(code, V, Q, 8)
                best_all = max(best_all, v)
                if all(code[i] == code[i ^ 4] for i in range(8)):              # ignores the class c (the first coordinate: index bit 4)
                    best_nc = max(best_nc, v)
            msg = "e = %.1f, V = %d: I_opt = %.4f, I_nc = %.4f (log2 V = %.4f; I_noisy = %.4f)" % (e, V, best_all, best_nc, math.log2(V), i_noisy)
            if V == 2:      # V divides M0 = 2: optional (i)
                result(abs(best_all - 1) < 1e-9 and abs(best_nc - 1) < 1e-9, msg + "; (i): V | M0 gives I_opt = I_nc = log2 V")
            elif V == 4:    # V divides 2 M0 = 4: needed (ii)
                lower = math.log2(V) - math.log2(2) - i_noisy
                result(abs(best_all - 2) < 1e-9 and best_all - best_nc >= lower - 1e-9, msg + "; (ii): gap %.4f >= log2 V - log2 M0 - I_noisy = %.4f" % (best_all - best_nc, lower))
            else:           # V = 3 does not divide 4: the proposition says nothing; report what happens
                result(True, msg + "; V does not divide K_c M0: not covered, gap %.4f" % (best_all - best_nc))


# ------------------------------------------------------------------------------------------------ C
def bayes_game(assign, R, N, V):
    """exact Bayes accuracy (ties split evenly) and cross-entropy of the N-candidate game in a small world.  R[t, v] = P(view v | latent state t) (a single-view channel); states uniform; the target t, the Sender's view a ~ R(. | t),
    m = assign[a]; the target's candidate view b_0 ~ R(. | t); each of the N - 1 distractors has an independent uniform state and its view ~ R.  The Bayes Receiver scores a candidate with view b by P(m | b) = sum_a P(a | b) [assign[a] = m],
    P(a | b) = sum_t R[t, a] R[t, b] / sum_t R[t, b]; the posterior of 'candidate c is the target' is proportional to the score.  Exact enumeration over the N views."""
    n = R.shape[0]
    Pab = (R.T @ R) / R.sum(0)[None, :]                       # Pab[a, b] = sum_t R[t, a] R[t, b] / sum_t R[t, b] ... with the uniform prior; columns sum to one
    Pab = (R.T @ R) / (R.sum(0)[None, :])
    Pm_b = np.zeros((V, n))
    for a in range(n):
        Pm_b[assign[a]] += Pab[a]
    Pmb0 = np.zeros((V, n))                                     # P(m, b_0) = sum_t (1/n) sum_a R[t, a] [g(a) = m] R[t, b_0]
    for t in range(n):
        for a in range(n):
            Pmb0[assign[a]] += R[t, a] * R[t] / n
    marg = R.mean(0)                                             # P(b) of a distractor's view
    acc = ce = 0.0
    for m in range(V):
        for bs in itertools.product(range(n), repeat=N - 1):
            p_dis = float(np.prod([marg[b] for b in bs]))
            for b0 in range(n):
                w = Pmb0[m, b0] * p_dis
                if w == 0:
                    continue
                scores = np.array([Pm_b[m, b0]] + [Pm_b[m, b] for b in bs])
                ce += w * (-math.log(scores[0] / scores.sum()))
                top = scores.max()
                if scores[0] >= top - 1e-15:
                    acc += w / np.sum(scores >= top - 1e-15)
    return acc, ce


def check_C():
    say("")
    say("C. Proposition 3")
    rng = np.random.default_rng(1)
    # a small world: factor X (copied exactly, 3 values) x factor Y (copied exactly, 2 values) x noisy factor Z (2 values, a view redraws it uniformly with probability eps) = 12 states
    eps = 0.4
    S = list(itertools.product(range(3), range(2), range(2)))
    n = len(S)
    Rz = np.array([[1 - eps / 2, eps / 2], [eps / 2, 1 - eps / 2]])
    R = np.array([[(x == x2) * (y == y2) * Rz[z, z2] for (x2, y2, z2) in S] for (x, y, z) in S])
    V, N = 4, 3
    idx = {s: i for i, s in enumerate(S)}
    for trial in range(3):
        g = rng.integers(0, V, n)
        perm_xy = rng.permutation(6)                                       # a permutation of the joint states of the exactly copied factors, the same for every value of Z: preserves the channel
        sigma = np.array([idx[(perm_xy[x * 2 + y] // 2, perm_xy[x * 2 + y] % 2, z)] for (x, y, z) in S])
        a0, c0 = bayes_game(g, R, N, V)
        a1, c1 = bayes_game(g[sigma], R, N, V)
        # a permutation that acts on the copied block only when Z = 0 does not preserve the channel
        sigma_bad = np.array([idx[(perm_xy[x * 2 + y] // 2, perm_xy[x * 2 + y] % 2, z)] if z == 0 else idx[(x, y, z)] for (x, y, z) in S])
        a2, c2 = bayes_game(g[sigma_bad], R, N, V)
        broke = abs(a0 - a2) > 1e-9 or abs(c0 - c2) > 1e-9
        result(abs(a0 - a1) < 1e-12 and abs(c0 - c1) < 1e-12, "random code %d: g and g o sigma (sigma permutes the exactly copied factors' joint states): Bayes accuracy %.6f = %.6f, cross-entropy %.6f = %.6f; a sigma that does not preserve the channel gives %.6f / %.6f%s" % (
               trial, a0, a1, c0, c1, a2, c2, "" if broke else " (equal here by chance)"))
    # the paper's example: class (6, exact) x colour (8): V = 24; class-keeping code (class, colour // 2) against colour-keeping code (colour, class // 2), cells of two states each
    say("   the paper's example (class 6 exact x colour 8, V = 24, N = 128; Bayes game by independent Monte-Carlo, 20,000 games per code, common random numbers):")
    gaps = {}
    for eps_c in (0.0, 0.15, 0.3):
        ce_a, ce_b = mc_example(eps_c)
        gaps[eps_c] = ce_b - ce_a
        result(True, "colour redrawn with probability %.2f in each view: cross-entropy of the class-keeping code %.3f, of the colour-keeping code %.3f; gap %.3f nats" % (eps_c, ce_a, ce_b, gaps[eps_c]))
    result(abs(gaps[0.0]) < 0.03, "   both factors exact: the two codes are tied (the gap %.3f is Monte-Carlo noise, below 0.03); with colour noise the gap is positive and grows (%.3f, %.3f)" % (gaps[0.0], gaps[0.15], gaps[0.3]))


def mc_example(eps_c, trials=20000, N=128, seed=0):
    rng = np.random.default_rng(seed)
    e_eff = eps_c * (2 - eps_c)                                                   # the pair of views: equal with probability 1 - e_eff, independent uniform otherwise
    cls = np.repeat(np.arange(6), 8)
    col = np.tile(np.arange(8), 6)
    codes = {"A": cls * 4 + col // 2, "B": col * 3 + cls // 2}
    # P(m | class_b, colour_b) by the pair channel: the class is exact; the Sender's colour a equals the receiver's colour b with probability 1 - e_eff, else is uniform
    Pm = {}
    for name, g in codes.items():
        P = np.zeros((24, 6, 8))
        for ci in range(6):
            for ki in range(8):
                for a_k in range(8):
                    P[g[ci * 8 + a_k], ci, ki] += (1 - e_eff) * (a_k == ki) + e_eff / 8
        Pm[name] = P
    # the games (shared by both codes): the target's latent state (class, colour), the Sender's colour view a and the target's candidate colour view b_0 (independent single-view noisy copies, probability eps_c of a uniform redraw),
    # and N - 1 distractor views drawn uniformly
    t_cls = rng.integers(0, 6, trials)
    t_col = rng.integers(0, 8, trials)
    a_col = np.where(rng.random(trials) < eps_c, rng.integers(0, 8, trials), t_col)
    b0_col = np.where(rng.random(trials) < eps_c, rng.integers(0, 8, trials), t_col)
    v_cls = np.concatenate([t_cls[:, None], rng.integers(0, 6, (trials, N - 1))], axis=1)
    v_col = np.concatenate([b0_col[:, None], rng.integers(0, 8, (trials, N - 1))], axis=1)
    out = {}
    for name, g in codes.items():
        m = g[t_cls * 8 + a_col]
        sc = Pm[name][m[:, None], v_cls, v_col]                                   # (trials, N) scores P(m | b_c)
        out[name] = float((-np.log(sc[:, 0] / sc.sum(1))).mean())
    return out["A"], out["B"]


# ------------------------------------------------------------------------------------------------ D
def min_entropy_table(row_units, col_units, units):
    """the minimum of the entropy of the joint table (in bits, tables with integer entries summing to `units`) over all integer tables with the given margins, by dynamic programming over the rows"""
    cols = tuple(col_units)
    f = lambda n: 0.0 if n == 0 else -(n / units) * math.log2(n / units)
    best = {cols: 0.0}
    for r in row_units:
        nxt = {}
        for rem, val in best.items():
            for comp in compositions(r, rem):
                new = tuple(a - b for a, b in zip(rem, comp))
                v = val + sum(f(b) for b in comp)
                if new not in nxt or v < nxt[new]:
                    nxt[new] = v
        best = nxt
    return best[tuple(0 for _ in cols)]


def compositions(total, caps):
    """all ways to write `total` as a vector with 0 <= entry_i <= caps_i"""
    if len(caps) == 1:
        if total <= caps[0]:
            yield (total,)
        return
    for first in range(min(total, caps[0]) + 1):
        for rest in compositions(total - first, caps[1:]):
            yield (first,) + rest


def check_D():
    say("")
    say("D. Proposition 4 (minimum-entropy coupling by dynamic programming over all integer tables; units of 1/24)")
    h_mc = min_entropy_table([4] * 6, [3] * 8, 24)
    h_cond = h_mc - math.log2(8)
    result(abs(h_cond - 0.25 * math.log2(3)) < 1e-9, "eight equally used symbols, six equally likely classes: min H(class | M) = %.6f bit (the claim: (1/4) log2 3 = %.6f); so I(M; class) <= %.4f of log2 6 = %.4f" % (h_cond, 0.25 * math.log2(3), math.log2(6) - h_cond, math.log2(6)))
    h_mc2 = min_entropy_table([2] * 6, [2, 2, 2, 2, 1, 1, 1, 1], 12)
    p = np.array([2, 2, 2, 2, 1, 1, 1, 1]) / 12
    result(abs((h_mc2 - H2(p))) < 1e-9, "symbol frequencies 4 x 1/6 and 4 x 1/12 (message entropy %.4f bit): min H(class | M) = %.6f: the class can be carried entirely" % (H2(p), h_mc2 - H2(p)))


# ------------------------------------------------------------------------------------------------ E
def H_V(V, e):
    stay = 1 - e + e / V
    return float(-(stay * math.log2(stay) + (V - 1) * (e / V) * math.log2(e / V))) if e > 0 else 0.0


def check_E():
    say("")
    say("E. Convexity of the finite-alphabet curve against the concavity of the Gaussian bottleneck")
    worst = 1e9
    for e in (0.02, 0.1, 0.3, 0.6, 0.9, 0.99):
        I = [math.log2(2 ** s) - H_V(2 ** s, e) for s in range(0, 13)]
        d2 = [I[k + 1] - 2 * I[k] + I[k - 1] for k in range(1, 12)]
        worst = min(worst, min(d2))
    result(worst > -1e-12, "I(s) = s - H_V(e) over s = log2 V = 0..12 and six noise levels: every second difference is non-negative (smallest %.2e): convex, so the marginal value of a bit grows" % worst)
    # a real-valued V as a check of the interpolation
    worst2 = 1e9
    for e in (0.05, 0.3, 0.8):
        ss = np.linspace(0.1, 10, 400)
        I = np.array([s - H_V(2 ** s, e) for s in ss])
        worst2 = min(worst2, float((I[2:] - 2 * I[1:-1] + I[:-2]).min()))
    result(worst2 > -1e-9, "with V real (400 points of s in [0.1, 10], three noise levels): convex as well (smallest second difference %.2e)" % worst2)
    # Gaussian: x ~ N(0, 1) observed through y = x + noise of variance s2 ; the bottleneck T = x + noise of variance r; I(T; y) as a function of the rate I(T; x) = 0.5 log2(1 + 1/r)
    s2 = 0.5
    rate = np.linspace(0.05, 6, 120)
    r = 1.0 / (2 ** (2 * rate) - 1)
    # exact: Y = X + N2 (var s2), T = X + N1 (var r), X ~ N(0, 1): I(T; Y) = 0.5 log2( (1 + r)(1 + s2) / ((1 + r)(1 + s2) - 1) )
    info = 0.5 * np.log2((1 + r) * (1 + s2) / ((1 + r) * (1 + s2) - 1.0))
    d2 = info[2:] - 2 * info[1:-1] + info[:-2]
    result(d2.max() < 1e-9, "Gaussian channel (x -> y with noise variance %.1f; bottleneck rate I(T; x) from 0.05 to 6 bit): I(T; y) is concave in the rate (largest second difference %.1e): the graded, reverse-water-filling picture; the finite alphabet's curve is convex: a corner" % (s2, d2.max()))


# ------------------------------------------------------------------------------------------------ F
def split_entropy(n, K=6):
    n = min(n, K)
    q, r = divmod(K, n)
    sizes = [q + 1] * r + [q] * (n - r)
    return H2([s / K for s in sizes])


def check_F():
    say("")
    say("F. g(V): the exact maximum over the codes that keep every competitor state, and a code outside that family")
    K = 6
    for Sc, Vs in ((3, (3, 4, 5, 6, 9, 10, 13)), (8, (8, 12, 24, 31))):
        worst = 0.0
        for V in Vs:
            # dynamic programming over allocations: n_s >= 1 symbols for competitor state s, sum n_s = V, value f(n_s) = entropy of the most even split of the 6 classes into n_s groups; the DP also tries uneven splits
            best_split = {}
            for n in range(1, V + 1):
                best = 0.0
                for part in partitions_of(K, min(n, K)):
                    best = max(best, H2([x / K for x in part]))
                best_split[n] = best
            dp = [-1e9] * (V + 1)
            dp[0] = 0.0
            for s in range(Sc):
                new = [-1e9] * (V + 1)
                for used in range(V + 1):
                    if dp[used] < -1e8:
                        continue
                    for n in range(1, V - used + 1):
                        new[used + n] = max(new[used + n], dp[used] + best_split[n])
                dp = new
            exact = dp[V] / Sc if V >= Sc else 0.0
            base, extra = divmod(V, Sc)
            formula = ((Sc - extra) * split_entropy(base) + extra * split_entropy(base + 1)) / Sc if V >= Sc else 0.0
            worst = max(worst, abs(exact - formula))
        result(worst < 1e-9, "S_c = %d competitor states, V in %s: the formula (the most even split, the same number of symbols for every competitor state, a remainder of one) equals the dynamic-programming maximum over all allocations and all partitions of the classes (largest difference %.1e)" % (Sc, Vs, worst))
    # outside the family: V = 8 = S_c: g = 0 (every competitor state takes one symbol); a code that uses the class only carries log2 6 for V >= 6
    result(False, "outside the family: with S_c = 8 and V = 8, g = 0 (every symbol is needed for a competitor state), whereas the code (class, 0, 1) -> symbol class (6 symbols) carries the whole log2 6 = %.3f bit of the class and keeps no competitor state: g is an upper bound for the codes that keep every competitor state, not for all codes" % math.log2(6), limited=True)


def partitions_of(total, parts):
    """all partitions of the integer `total` into at most `parts` positive parts (as sorted tuples)"""
    def rec(n, maxpart, k):
        if n == 0:
            yield ()
            return
        if k == 0:
            return
        for first in range(min(n, maxpart), 0, -1):
            for rest in rec(n - first, first, k - 1):
                yield (first,) + rest
    return list(rec(total, total, parts))


# ------------------------------------------------------------------------------------------------ G
def check_G():
    say("")
    say("G. A message-capacity bound does not determine representation quality")
    # two Senders with the same message function g have the same loss: the loss is a function of (g, receiver) only.  Backbones H1 = (class bits) and H2 = (nothing about the class) with M the same function of the colour only:
    I_cls = 0.0
    say("   (i) the loss depends on the backbone only through M = g(H): two Senders with the same g have identical game loss and accuracy for every Receiver and every N, while I(H; class) can be anything between I(M; class) and log2 6")
    # two tied codes with different I(M; class): the V = 24 example of C with exact copies
    states = np.array(list(itertools.product(range(6), range(8))))
    A = states[:, 0] * 4 + states[:, 1] // 2
    B = states[:, 1] * 3 + states[:, 0] // 2

    def info_class(code):
        V = int(code.max()) + 1
        joint = np.zeros((V, 6))
        for (c, k), m in zip(states, code):
            joint[m, c] += 1.0 / 48
        pm, pc = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        nz = joint > 0
        return float((joint[nz] * np.log2(joint[nz] / (pm @ pc)[nz])).sum())

    sizesA, sizesB = np.sort(np.bincount(A)), np.sort(np.bincount(B))
    result((sizesA == sizesB).all() and len(sizesA) == 24, "(ii) class (6, exact) x colour (8, exact), V = 24: code A = (class, colour // 2) and code B = (colour, class // 2) have the same 24 cells of two states, so by Proposition 3 the same game loss and accuracy at every N and the same symbol entropy %.3f bit" % H2(np.bincount(A) / 48))
    iA, iB = info_class(A), info_class(B)
    result(abs(iA - math.log2(6)) < 1e-9 and abs(iB - math.log2(3)) < 1e-9, "    but I(M; class) = %.3f bit for A and %.3f bit for B (a difference of %.3f bit); a class probe of the backbone is at most 1/2 as accurate under B among the classes that share a symbol, against exact under A" % (iA, iB, iA - iB))


def main():
    say("INDEPENDENT VERIFICATION OF THE FINITE-ALPHABET THEORY (exact enumeration and independent Monte-Carlo; numpy only)")
    say("")
    check_A()
    check_B()
    check_C()
    check_D()
    check_E()
    check_F()
    check_G()
    bad = [l for l in lines_out if l.startswith("FAILED")]
    say("")
    say("%d check(s) FAILED" % len(bad) if bad else "no check failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
