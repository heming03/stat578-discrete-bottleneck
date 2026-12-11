"""Tests of synth10b_gate.py on fabricated worlds (CPU, under a minute; needs runs_core/synth_theory_predictions_w10b.json):  python tests_synth10b_gate.py

First the pieces: the ceiling formula against brute force on small splits, and the exact class share of constructed competitor-keeping codes against the formula.  Then fabricated runs_synth/syn10b_*/{eval.json, codes.npy}:
the ceiling world (every rule supported), a step world (no class just above the competitor count), a world in which the class enters already at the competitor count, a d0 world that falls short of g, a failed
manipulation check, a standard recipe that uses more than 72 symbols, a missing rise of the representation at d0 V = 8, a missing run, wrong stored arguments and the no-overwrite guard.  The codes are real codes, so
the shares, k and rho_obj go through the same functions as for real runs.
"""
import itertools
import json
import os
import shutil
import tempfile

import numpy as np
import torch

import synth_data as S
import synth10_gate as G10
import synth10b_gate as G
import synth10b_predictions as P

HERE = os.path.dirname(os.path.abspath(__file__))
F = S.state_to_factors(torch.arange(S.N_STATES)).numpy()
COMP = {"d4": F[:, 1] + 8 * F[:, 2], "d0": F[:, 1]}


def brute_ceiling(V, Sc, K=6):
    """the best class information over every allocation of V symbols to Sc competitor states (classes kept whole), by enumeration"""
    def split(n):
        best = 0.0
        for lab in itertools.product(range(n), repeat=K):
            c = np.bincount(lab, minlength=n) / K
            c = c[c > 0]
            best = max(best, float(-(c * np.log2(c)).sum()))
        return best

    f = {n: split(n) for n in range(1, 5)}
    best = -1.0
    for alloc in itertools.combinations_with_replacement(range(1, 5), Sc):
        if sum(alloc) == V:
            best = max(best, sum(f[n] for n in alloc) / Sc)
    return best / np.log2(K)


def ceil_code(w, k, by_scale=()):
    """keeps the competitors exactly (k >= S_c): competitor state c gets n_c symbols (n_c as even as possible), split by the class, except for the states in by_scale, split by the size"""
    Sc, comp = G.SC[w], COMP[w]
    base, extra = divmod(k, Sc)
    n = np.full(Sc, base)
    n[:extra] += 1
    assert n.min() >= 1 and n.max() <= 6, (w, k)
    off = np.concatenate([[0], np.cumsum(n)[:-1]])
    bs = np.zeros(Sc, bool)
    bs[list(by_scale)] = True
    assert not bs.any() or n[bs].max() <= 3
    code = off[comp] + np.where(bs[comp], F[:, 3] * n[comp] // 3, F[:, 0] * n[comp] // 6)
    assert np.unique(code).size == k, (w, k, np.unique(code).size)
    return code


def low_code(w, k):
    assert k < G.SC[w]
    return COMP[w] % k


def early_code_d4():
    """72 symbols, but the colours 0 and 1 are merged at every position and the freed symbols split the merged states by the class: the class enters at the competitor count"""
    comp = COMP["d4"]
    merged = F[:, 1] <= 1
    ids = {c: i for i, c in enumerate(sorted(set(comp[~merged].tolist())))}
    code = np.zeros(S.N_STATES, np.int64)
    code[~merged] = [ids[c] for c in comp[~merged]]
    code[merged] = len(ids) + 2 * F[merged, 2] + (F[merged, 0] >= 3)
    assert np.unique(code).size == 72
    return code


def test_pieces():
    for Sc, Vs in ((2, range(2, 9)), (3, range(3, 13)), (4, range(4, 13))):
        for V in Vs:
            if V <= 4 * Sc:
                assert abs(brute_ceiling(V, Sc) - P.ceiling_share(V, Sc)) < 1e-9, (V, Sc, brute_ceiling(V, Sc), P.ceiling_share(V, Sc))
    assert P.ceiling_share(7, 8) == 0.0 and abs(P.ceiling_share(48, 8) - 1.0) < 1e-12
    for w, ks in (("d4", (72, 96, 128, 160, 192, 256)), ("d0", (8, 12, 16, 24, 32))):
        for k in ks:
            got = G.exact_share(ceil_code(w, k), "shape")
            assert abs(got - P.ceiling_share(k, G.SC[w])) < 1e-9, (w, k, got, P.ceiling_share(k, G.SC[w]))
            assert abs(G.exact_share(ceil_code(w, k), "colour") - 1) < 1e-9
    assert abs(G.exact_share(low_code("d4", 40), "shape")) < 1e-9
    assert abs(G.exact_share(early_code_d4(), "shape") - 9 * (2 / 72) / np.log2(6)) < 1e-9
    assert abs(G.exact_share(F[:, 0], "shape") - 1) < 1e-12 and abs(G.exact_share(F[:, 1], "shape")) < 1e-12
    print("the ceiling formula, the constructed codes and the exact share agree")


def scenario(**override):
    """{(w, V, arm): (codes, class bits of the backbone)}: the ceiling world, with overrides {"w_V_arm": (codes, bits)}"""
    sc = {}
    for arm, cells in G.ARM_CELLS.items():
        for w, V in cells:
            if arm == "B":
                k = {("d4", 96): 28, ("d4", 192): 38, ("d0", 8): 6}[(w, V)]
                sc[(w, V, arm)] = (low_code(w, k), 0.25)
            else:
                code = low_code(w, V) if V < G.SC[w] else ceil_code(w, V)
                sc[(w, V, arm)] = (code, {"R": 0.85, "P": 0.80}[arm] if (w, V) == ("d0", 8) else 1.5)
    for key, x in override.items():
        w, V, arm = key.split("_")
        sc[(w, int(V[1:]), arm)] = x
    return sc


def fabricate(root, sc, drop=(), wrong=None):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    shutil.copy(os.path.join(HERE, "runs_core", "synth_theory_predictions_w10b.json"), os.path.join(root, "runs_core"))
    for (w, V, arm), (code, b) in sc.items():
        eps = {f: float(S.CONDITIONS[G.COND[w]][f]) for f in S.FACTORS}
        for s in G.SEEDS:
            if (w, V, arm, s) in drop:
                continue
            nm = G.name(w, V, arm, s)
            d = os.path.join(root, "runs_synth", nm)
            os.makedirs(d, exist_ok=True)
            args = dict(G10.FIXED, cond=G.COND[w], vocab=V, seed=s, revive_until=0)
            args.update(G10.ARMS[arm])
            if wrong == nm:
                args["balance"] = 0.02
            np.save(os.path.join(d, "codes.npy"), np.asarray(code).astype(np.int16))
            rec = {"args": args, "eps": eps, "sender": {"shape": {"bits": b + 0.02 * (s - 97)}}, "word": {"mi_frac": {"shape": 0.1, "colour": 0.5, "pos": 0.2}},
                   "revival": {"revived_total": 40 if arm == "R" else 0, "events": []}}
            json.dump(rec, open(os.path.join(d, "eval.json"), "w"))


def judged(**kw):
    sc = kw.pop("sc", None) or scenario()
    with tempfile.TemporaryDirectory() as root:
        fabricate(root, sc, **kw)
        return G.decide(root)


def status(v):
    return {k: v[k]["status"] for k in G.RULES}


def run():
    test_pieces()
    v = judged()
    st = status(v)
    print("ceiling world:", st)
    assert all(x == "SUPPORTED" for x in st.values()), st
    cl = " | ".join(v["may_claim"])
    assert "within 0.06 of g" in cl and "usage-balance weight of 0.1" in cl and "in d0 (8 colour states) the class share is within 0.06" in cl, cl
    assert "not specific to the revival" in cl and "mean absolute error of 0.000" in cl, cl
    G.report(v)

    step = scenario(d4_V96_R=(ceil_code("d4", 96, by_scale=range(24)), 1.0), d4_V96_P=(ceil_code("d4", 96, by_scale=range(24)), 1.0))
    v = judged(sc=step)
    st = status(v)
    print("step world:", st)
    assert st["E10b-2"] == "REFUTED" and st["E10b-3"] == st["E10b-4"] == st["E10b-1"] == "SUPPORTED" and st["E10b-6"] == "REFUTED" and st["E10b-9"] == "REFUTED", st
    cl = " | ".join(v["may_claim"])
    assert "E10b-2 refuted" in cl and "held at d4 V = 72, 160, 192 only" in cl and "misses g at d4 V = 96" in cl and "within 0.06 of g, the most" not in cl, cl

    v = judged(sc=scenario(d4_V72_R=(early_code_d4(), 1.0)))
    st = status(v)
    print("early entry:", st)
    assert st["E10b-1"] == "REFUTED" and st["E10b-2"] == "SUPPORTED", st
    assert "against the predicted at most 0.06" in " | ".join(v["may_claim"])

    short = scenario(d0_V12_R=(ceil_code("d0", 12, by_scale=(0, 1)), 1.0), d0_V24_R=(ceil_code("d0", 24, by_scale=(0, 1, 2)), 1.0))
    v = judged(sc=short)
    st = status(v)
    print("d0 falls short:", st)
    assert st["E10b-7"] == st["E10b-8"] == "REFUTED" and st["E10b-4"] == "SUPPORTED", st
    assert "in d0 the prediction misses at V = 12: observed - predicted = -0.097" in " | ".join(v["may_claim"]), v["may_claim"]

    v = judged(sc=scenario(d4_V160_R=(ceil_code("d4", 100), 1.5)))
    st = status(v)
    print("manipulation fails at d4 V160:", st)
    assert st["E10b-0"] == "REFUTED" and st["E10b-3"] == "VOID" and st["E10b-2"] == "SUPPORTED" and st["E10b-9"] == "SUPPORTED", st

    v = judged(sc=scenario(d4_V192_B=(ceil_code("d4", 100), 1.5)))
    st = status(v)
    print("the standard recipe uses more than 72:", st)
    assert st["E10b-5"] == "REFUTED" and v["E10b-5"]["cells"]["192"]["k"] == 100, st

    v = judged(sc=scenario(d0_V8_R=(ceil_code("d0", 8), 0.35)))
    st = status(v)
    print("no rise under the revival:", st)
    assert st["E10b-10"] == "REFUTED" and st["E10b-11"] == "SUPPORTED", st
    assert "did not meet the criterion" in " | ".join(v["may_claim"])

    v = judged(drop={("d4", 192, "P", 97)})
    st = status(v)
    print("a run missing:", st)
    assert st["E10b-0"] == st["E10b-6"] == st["E10b-9"] == "INCOMPLETE" and st["E10b-4"] == "SUPPORTED" and st["E10b-5"] == "SUPPORTED", st

    try:
        judged(wrong=G.name("d4", 96, "R", 96))
        raise AssertionError("wrong arguments were accepted")
    except SystemExit as e:
        assert "registered arguments" in str(e), e
    print("wrong stored arguments stop the gate: ok")

    with tempfile.TemporaryDirectory() as root:
        fabricate(root, scenario())
        import sys
        argv = sys.argv
        sys.argv = ["x", "--root", root]
        try:
            G.main()
            before = open(os.path.join(root, "runs_core", "synth10b_verdict.json")).read()
            for d in os.listdir(os.path.join(root, "runs_synth")):
                os.remove(os.path.join(root, "runs_synth", d, "eval.json"))
            G.main()
        finally:
            sys.argv = argv
        assert open(os.path.join(root, "runs_core", "synth10b_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all E10b gate tests passed")


if __name__ == "__main__":
    run()
