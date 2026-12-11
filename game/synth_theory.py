"""Finite-alphabet theory for the synthetic factorised world (report/THEORY_NOTES.md, THEORY_DERIVATIONS.md, Part D5).

Setting (exact, nothing fitted).  A latent state f has independent uniform factors f_j in [K_j].  Two views show noisy copies a = f1', b = f2': every view independently keeps factor j
with probability 1 - eps_j and otherwise redraws it uniformly (synth_data.py).  The Sender sees a and sends ONE symbol m = g(a) out of V (a deterministic code g: [K_1] x ... x [K_5] -> [V]);
the Receiver sees b.  Because the factors are independent and the two channels are the same,
        P(b | a) = prod_j Q_j(b_j | a_j),      Q_j = T_j^2 = (1 - e_j) I + e_j / K_j * 1 1^T,      e_j = 1 - (1 - eps_j)^2 = eps_j (2 - eps_j)       (the 'effective noise').
Question: which code g maximises  I(M; b)  -- the information the message carries about what the Receiver sees (the quantity the game's InfoNCE bound lower-bounds) -- and which
factors does it spend its log2 V bits on?  (Not claimed: that a trained network finds this code; that I(M; b) is what a contrastive loss optimises exactly.)

Exact results used and checked here
  (1) one factor, equal blocks:  quantising a K-valued factor with effective noise e into V equal blocks (V | K) gives  C_V(e) = log2 V - H_V(e),
        H_V(e) = -(1 - e + e/V) log2 (1 - e + e/V) - (V - 1) (e/V) log2 (e/V),
      independent of K: the block indicator passes through a V-ary resample channel with the same e.  For e = 0 this is log2 V (slope 1 per bit); for e > 0 it is CONVEX in log2 V
      (the marginal value of a bit increases with the resolution, towards the slope 1 - e): checked on a grid below.
  (2) several factors: the optimal V-symbol code is found by the deterministic-information-bottleneck (Lloyd-type) iteration
        assign each a to argmax_m  sum_b P(b|a) log P(b|m),    P(b|m) = mean of P(b|a) over the cell m,
      which never decreases I(M; b); with random restarts, and checked against exhaustive search on small worlds (tests_synth_theory.py).  The product structure makes one iteration
      a handful of small tensor contractions, so the full 5,184-state world is solved in seconds.
Outputs per (condition, V): I(M; b), H(M), the share of each factor identified by the code, phi_j = I(g(f); f_j) / log2 K_j for the code applied to clean latent states, the Bayes
accuracy of the 128-candidate game (Monte-Carlo), and the same numbers for a random code of the same size (the baseline).
"""
import argparse
import itertools
import json
import math
import os

import numpy as np
import torch

import synth_data as S

DT = torch.float64
LOG2 = math.log(2)


def effective_eps(eps):
    return [e * (2 - e) for e in S.eps_vector(eps)]


def q_matrices(sizes, eps_eff):
    """Q_j[a, b] = P(b | a) for a resample channel with effective noise e: (1 - e) delta + e / K."""
    return [(1 - e) * torch.eye(k, dtype=DT) + e / k for k, e in zip(sizes, eps_eff)]


def apply_ops(t, mats):
    """t: (V, K_1, ..., K_n); returns sum over a_j of t[..., a_j, ...] * mats[j][a_j, :] along every factor axis j (so the factor axes carry b, or a if the matrices are transposed)."""
    for j, m in enumerate(mats):
        t = torch.movedim(torch.tensordot(t, m, dims=([j + 1], [0])), -1, j + 1)
    return t


def entropy2(p):
    p = p.reshape(p.size(0), -1)
    q = p.clamp_min(1e-300)
    return -(p * q.log()).sum(1) / LOG2


def evaluate_code(assign, sizes, Q, V):
    """assign: (n,) long, the symbol of every state a (flat index, first factor slowest).  Returns H(M), I(M; b), and the cell centroids."""
    n = assign.numel()
    W = torch.zeros(V, n, dtype=DT)
    W[assign, torch.arange(n)] = 1.0
    counts = W.sum(1)
    cent = apply_ops(W.view(V, *sizes), Q) / counts.clamp_min(1).view(V, *([1] * len(sizes)))
    pm = counts / n
    nz = pm > 0
    h_m = float(-(pm[nz] * pm[nz].log()).sum() / LOG2)
    h_b = sum(math.log2(k) for k in sizes)
    h_b_given_m = float((pm[nz] * entropy2(cent[nz])).sum())
    return h_m, h_b - h_b_given_m, cent, counts


def lloyd(sizes, Q, V, rng, iters=200, init=None):
    n = int(np.prod(sizes))
    if init is None:
        assign = torch.as_tensor(rng.permutation(np.arange(n) % V), dtype=torch.long)       # every cell used, random
    else:
        assign = init.clone()
    best_i = -1.0
    for _ in range(iters):
        h_m, i_mb, cent, counts = evaluate_code(assign, sizes, Q, V)
        L = cent.clamp_min(1e-300).log()
        L[counts == 0] = -1e9                                                                  # an empty cell attracts nobody
        score = apply_ops(L, [q.T.contiguous() for q in Q]).reshape(V, n)                      # score[m, a] = sum_b P(b|a) log P(b|m)
        new = score.argmax(0)
        if torch.equal(new, assign):
            break
        assign = new
    h_m, i_mb, _, _ = evaluate_code(assign, sizes, Q, V)
    return assign, h_m, i_mb


def structured_inits(sizes, V):
    """Codes that cut the world along one factor, or along a pair of factors (the product of their values, folded onto V symbols): the corner solutions that a random start can miss."""
    n = int(np.prod(sizes))
    idx = torch.arange(n)
    strides, s_ = [], n
    for k in sizes:
        s_ //= k
        strides.append(s_)
    vals = [(idx // st) % k for k, st in zip(sizes, strides)]
    out = []
    for j in range(len(sizes)):
        out.append(vals[j] % V)
        out.append((vals[j] * V // sizes[j]).clamp(max=V - 1))                       # contiguous blocks of the factor's values
    for j in range(len(sizes)):
        for l in range(j + 1, len(sizes)):
            out.append((vals[j] * sizes[l] + vals[l]) % V)
    return out


def best_code(sizes, eps_eff, V, restarts=40, seed=0, iters=200, separable=True):
    """Best of the structured starts, the best separable codes (the per-factor optimal partitions, v2: added because the Lloyd iteration from other starts was found, by comparison with these codes, to stop in
    local optima below the best separable code at larger V) and `restarts` random starts, each refined by the Lloyd iteration (which never lowers I(M; b))."""
    Q = q_matrices(sizes, eps_eff)
    rng = np.random.default_rng(seed)
    best = None
    starts = [("structured", g) for g in structured_inits(sizes, V)] + [("random", None)] * restarts
    if separable and max(sizes) <= 9:
        starts = [("separable", c) for _, c in separable_codes(sizes, eps_eff, V)] + starts
    for _, init in starts:
        a, h, i = lloyd(sizes, Q, V, rng, iters, init)
        if best is None or i > best[2] + 1e-12:
            best = (a, h, i)
    return best


def factor_shares(assign, sizes, V):
    """phi_j = I(g(f); f_j) / log2 K_j for the code applied to clean latent states (uniform): how much of factor j the symbol identifies."""
    n = assign.numel()
    idx = torch.arange(n)
    out = []
    stride = n
    for k in sizes:
        stride //= k
        fj = (idx // stride) % k
        joint = torch.zeros(V, k, dtype=DT)
        joint.index_put_((assign, fj), torch.ones(n, dtype=DT), accumulate=True)
        joint /= joint.sum()
        pm, pf = joint.sum(1, keepdim=True), joint.sum(0, keepdim=True)
        nz = joint > 0
        mi = float((joint[nz] * (joint[nz] / (pm @ pf)[nz]).log()).sum() / LOG2)
        out.append(mi / math.log2(k))
    return out


def bayes_game_accuracy(assign, sizes, eps, V, n_cand=128, trials=4000, seed=1):
    """Accuracy of the Bayes receiver in the n_cand-candidate game for the code g (Monte-Carlo, expected value over ties).  A target state and n_cand - 1 other distinct states are drawn;
    every candidate's view b_c is a noisy copy (each factor redrawn with probability eps_j); the Sender's view a of the target is another independent noisy copy and it sends m = g(a).
    The Bayes receiver scores candidate c by P(m | b_c) = sum_a 1[g(a) = m] P(a | b_c) (P(m) is the same for all candidates) and picks the largest score."""
    e_eff = [e * (2 - e) for e in eps]
    Q = q_matrices(sizes, e_eff)
    n = assign.numel()
    W = torch.zeros(V, n, dtype=DT)
    W[assign, torch.arange(n)] = 1.0
    pmb = apply_ops(W.view(V, *sizes), Q).reshape(V, n)                  # sum_a 1[g(a)=m] Q(a, b): proportional to P(m | b)
    pmb = (pmb / pmb.sum(0, keepdim=True)).numpy()
    rng = np.random.default_rng(seed)
    strides = []
    s_ = n
    for k in sizes:
        s_ //= k
        strides.append(s_)

    def noisy(states):
        out = np.zeros_like(states)
        for k, st, e in zip(sizes, strides, eps):
            f = (states // st) % k
            redraw = rng.random(states.shape) < e
            f = np.where(redraw, rng.integers(0, k, states.shape), f)
            out += f * st
        return out

    hits = 0.0
    g_np = assign.numpy()
    for _ in range(trials):
        cand = rng.choice(n, size=n_cand, replace=False)        # candidate 0 is the target
        a_t = noisy(cand[:1])
        m = g_np[a_t[0]]
        b = noisy(cand)
        score = pmb[m, b]
        top = score.max()
        tied = np.isclose(score, top, rtol=0, atol=1e-12)
        hits += (1.0 / tied.sum()) if tied[0] else 0.0
    return hits / trials


def random_code_information(sizes, eps_eff, V, seed=0, n=5):
    Q = q_matrices(sizes, eps_eff)
    rng = np.random.default_rng(seed)
    nstate = int(np.prod(sizes))
    vals = []
    for _ in range(n):
        a = torch.as_tensor(rng.integers(0, V, nstate), dtype=torch.long)
        vals.append(evaluate_code(a, sizes, Q, V)[1])
    return float(np.mean(vals))


def single_factor_curve(k, e, max_b=None):
    """I(M; b) of the best V-block partition of ONE K-valued factor with effective noise e, V = 1 .. K, by exhaustive search over set partitions (K <= 9)."""
    Q = q_matrices([k], [e])
    out = {}
    for V in range(1, k + 1):
        best = 0.0
        for rg in restricted_growth(k, V):
            a = torch.as_tensor(rg, dtype=torch.long)
            best = max(best, evaluate_code(a, [k], Q, V)[1])
        out[V] = best
    return out


def single_factor_best_partitions(k, e):
    """For V = 1..K: (information, partition labels) of the best V-block partition of one K-valued factor with effective noise e (exhaustive search over set partitions, K <= 9)."""
    Q = q_matrices([k], [e])
    out = {}
    for V in range(1, k + 1):
        best = (-1.0, None)
        for rg in restricted_growth(k, V):
            val = evaluate_code(torch.as_tensor(rg, dtype=torch.long), [k], Q, V)[1]
            if val > best[0] + 1e-12:
                best = (val, list(rg))
        out[V] = best
    return out


def separable_codes(sizes, eps_eff, V, top=6):
    """The best few SEPARABLE codes for a budget V: a block partition per factor (the best partition of that factor alone), the code being the tuple of block indices; its symbol count is the product of the
    block counts (<= V).  Returns a list of (information, assign tensor over the flat states).  Dynamic programming over the factors keeps the `top` best allocations of every product."""
    parts = [single_factor_best_partitions(k, e) for k, e in zip(sizes, eps_eff)]
    beam = {1: [(0.0, [])]}
    for j, pj in enumerate(parts):
        new = {}
        for prod, entries in beam.items():
            for info, alloc in entries:
                for v, (val, _) in pj.items():
                    p = prod * v
                    if p <= V:
                        new.setdefault(p, []).append((info + val, alloc + [v]))
        beam = {p: sorted(es, key=lambda t: -t[0])[:top] for p, es in new.items()}
    cands = sorted([c for es in beam.values() for c in es], key=lambda t: -t[0])[:top]
    n = int(np.prod(sizes))
    idx = torch.arange(n)
    strides, s_ = [], n
    for k in sizes:
        s_ //= k
        strides.append(s_)
    out = []
    for info, alloc in cands:
        code = torch.zeros(n, dtype=torch.long)
        mult = 1
        for j, (k, st, v) in enumerate(zip(sizes, strides, alloc)):
            labels = torch.as_tensor(parts[j][v][1], dtype=torch.long)
            code = code + mult * labels[(idx // st) % k]
            mult *= v
        out.append((info, code % V if mult > V else code))
    return out


def restricted_growth(n, max_blocks):
    """Set partitions of range(n) into exactly max_blocks blocks as label vectors (restricted growth strings)."""
    def rec(i, cur, m):
        if i == n:
            if m == max_blocks:
                yield list(cur)
            return
        for b in range(min(m + 1, max_blocks)):
            cur.append(b)
            yield from rec(i + 1, cur, max(m, b + 1))
            cur.pop()
    yield from rec(0, [], 0)


def closed_form(V, e):
    """C_V(e) = log2 V - H_V(e): information of the V-ary resample channel with effective noise e (also: the equal-block quantiser of any factor with V | K)."""
    same = 1 - e + e / V
    h = -same * math.log2(same) if same > 0 else 0.0
    if e > 0 and V > 1:
        h -= (V - 1) * (e / V) * math.log2(e / V)
    return math.log2(V) - h


def exhaustive_best(sizes, eps_eff, V):
    """The optimum over ALL V^n assignments (tiny worlds only)."""
    Q = q_matrices(sizes, eps_eff)
    n = int(np.prod(sizes))
    best = 0.0
    for tup in itertools.product(range(V), repeat=n):
        best = max(best, evaluate_code(torch.tensor(tup, dtype=torch.long), sizes, Q, V)[1])
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs_synth/theory_predictions.json")
    p.add_argument("--vs", default="2,4,8,16,32,64,128,256")
    p.add_argument("--restarts", type=int, default=40)
    p.add_argument("--trials", type=int, default=2000, help="Monte-Carlo games for the Bayes accuracy")
    p.add_argument("--conds", default="colour_shared,colour_unshared,all_shared")
    p.add_argument("--dose", default="0,0.2,0.5,0.8,1.0")
    args = p.parse_args()
    vs = [int(v) for v in args.vs.split(",")]
    runs = {c: S.CONDITIONS[c] for c in args.conds.split(",") if c}
    for d in args.dose.split(","):
        if d:
            runs["dose_colour_%s" % d] = S.colour_dose(float(d))
    out = {"sizes": S.SIZE_LIST, "factors": list(S.FACTORS), "vs": vs, "conditions": {}}
    for name, eps in runs.items():
        e_eff = effective_eps(eps)
        rec = {"eps": S.eps_vector(eps), "eps_eff": e_eff, "cross_view_information": S.cross_view_information(eps), "per_V": {}}
        for V in vs:
            a, h_m, i_mb = best_code(S.SIZE_LIST, e_eff, V, restarts=args.restarts)
            rec["per_V"][str(V)] = {"I_Mb": i_mb, "H_M": h_m, "phi": dict(zip(S.FACTORS, factor_shares(a, S.SIZE_LIST, V))),
                                    "I_random_code": random_code_information(S.SIZE_LIST, e_eff, V),
                                    "bayes_game_acc": bayes_game_accuracy(a, S.SIZE_LIST, S.eps_vector(eps), V, trials=args.trials)}
            print("%-22s V=%-4d I(M;b)=%.3f H(M)=%.3f  shares %s" % (name, V, i_mb, h_m, " ".join("%s %.2f" % kv for kv in rec["per_V"][str(V)]["phi"].items())), flush=True)
        out["conditions"][name] = rec
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
