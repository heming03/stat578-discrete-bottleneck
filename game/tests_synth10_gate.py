"""Tests of synth10_gate.py on fabricated worlds (CPU, under a minute; needs runs_core/synth_theory_predictions_w10.json):  python tests_synth10_gate.py

Fabricated runs_synth/syn10_*/{eval.json, codes.npy}: a world in which filling the codebook brings the class in (and not below the competitor count), a world in which the revived symbols are used by single states
only (counted, but carrying almost no information: no gain), a world in which the revival raises the class everywhere (the negative controls fail), a failed manipulation check, a missing run, a successful P arm,
wrong stored arguments and the no-overwrite guard.  The codes are real codes, so that k and rho_obj go through the same functions as for real runs.
"""
import json
import os
import shutil
import tempfile

import numpy as np
import torch

import synth_data as S
import synth10_gate as G

HERE = os.path.dirname(os.path.abspath(__file__))
F = S.state_to_factors(torch.arange(S.N_STATES)).numpy()
SHARED_ID = {"d4": F[:, 1] + 8 * F[:, 2] + 72 * F[:, 0], "d0": F[:, 1] + 8 * F[:, 0]}
# (k, B) of the baseline arm B, as in blocks E7/E7b
BASE = {("d0", 8): (5, 0.22), ("d0", 16): (8, 1.0), ("d0", 32): (11, 1.8), ("d4", 64): (22, 0.1), ("d4", 128): (29, 0.1), ("d4", 256): (42, 0.1)}


def shared_code(w, k):
    c = SHARED_ID[w] % k
    assert np.unique(c).size == k, (w, k)
    return c


def weak_code(w, k0, k, rng):
    """the code of k0 symbols plus k - k0 symbols used by one state each: k symbols counted, almost no information added"""
    c = shared_code(w, k0).copy()
    idx = rng.choice(S.N_STATES, k - k0, replace=False)
    c[idx] = np.arange(k0, k)
    assert np.unique(c).size == k, (w, k)
    return c


def scenario(R=None, P=None):
    """{(w, V, arm): (k, B, kind)}; R, P: {(w, V): (k, B, kind)} overriding the defaults (the capacity world)."""
    sc = {(w, V, "B"): (k, b, "shared") for (w, V), (k, b) in BASE.items()}
    cap = {("d0", 8): (8, 0.3, "shared"), ("d0", 16): (15, 1.8, "shared"), ("d0", 32): (29, 2.2, "shared"), ("d4", 64): (58, 0.15, "shared"), ("d4", 128): (115, 1.8, "shared"), ("d4", 256): (230, 2.1, "shared")}
    cap.update(R or {})
    sc.update({(w, V, "R"): x for (w, V), x in cap.items()})
    pdef = {("d4", 256): (60, 0.15, "shared"), ("d0", 16): (9, 1.0, "shared")}
    pdef.update(P or {})
    sc.update({(w, V, "P"): x for (w, V), x in pdef.items()})
    return sc


def fabricate(root, sc, drop=(), wrong=None):
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    shutil.copy(os.path.join(HERE, "runs_core", "synth_theory_predictions_w10.json"), os.path.join(root, "runs_core"))
    for (w, V, arm), (k, b, kind) in sc.items():
        eps = {f: float(S.CONDITIONS[G.COND[w]][f]) for f in S.FACTORS}
        for s in G.SEEDS:
            if (w, V, arm, s) in drop:
                continue
            nm = G.name(w, V, arm, s)
            d = os.path.join(root, "runs_synth", nm)
            os.makedirs(d, exist_ok=True)
            args = dict(G.FIXED, cond=G.COND[w], vocab=V, seed=s, revive_until=0)
            args.update(G.ARMS[arm])
            if wrong == nm:
                args["balance"] = 0.02
            kk = k if kind != "weak" else k
            c = shared_code(w, kk) if kind == "shared" else weak_code(w, BASE[(w, V)][0], kk, rng)
            np.save(os.path.join(d, "codes.npy"), c.astype(np.int16))
            rv = {"revived_total": 40 if arm == "R" else 0, "events": [{"step": 100, "used_in_training": 3, "dead": V - 3, "revived": 5}] if arm == "R" else []}
            rec = {"args": args, "eps": eps, "sender": {"shape": {"bits": b + 0.02 * (s - 92)}}, "word": {"mi_frac": {"shape": 0.1, "colour": 0.5, "pos": 0.2}}, "revival": rv}
            json.dump(rec, open(os.path.join(d, "eval.json"), "w"))


KEYS = ("E10-0", "E10-1", "E10-2", "E10-3", "E10-4", "E10-5", "E10-6", "E10-7a", "E10-7b")


def status(v):
    return {k: v[k]["status"] for k in KEYS}


def judged(sc, **kw):
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, sc, **kw)
        return G.decide(t)


def run():
    v = judged(scenario())
    st = status(v)
    print("capacity world:", st)
    assert st == {"E10-0": "SUPPORTED", "E10-1": "SUPPORTED", "E10-2": "SUPPORTED", "E10-3": "SUPPORTED", "E10-4": "SUPPORTED", "E10-5": "SUPPORTED", "E10-6": "REFUTED", "E10-7a": "SUPPORTED", "E10-7b": "SUPPORTED"}, st
    cl = " | ".join(v["may_claim"])
    assert "brings the class into the Sender backbone at V = 128 and 256" in cl and "at V = 16 and not at V = 8" in cl and "negative control failed" not in cl, cl
    G.report(v)

    weak = {(w, V): (k, BASE[(w, V)][1] + 0.05, "weak") for (w, V), k in {("d0", 8): 8, ("d0", 16): 15, ("d0", 32): 29, ("d4", 64): 58, ("d4", 128): 115, ("d4", 256): 230}.items()}
    v = judged(scenario(R=weak))
    st = status(v)
    print("symbols used by single states only:", st, " rho diff d4 V256 %+.3f" % v["E10-7a"]["mean"])
    assert st["E10-0"] == "SUPPORTED" and st["E10-1"] == st["E10-2"] == st["E10-4"] == "REFUTED" and st["E10-3"] == st["E10-5"] == "SUPPORTED" and st["E10-7a"] == st["E10-7b"] == "REFUTED", st
    cl = " | ".join(v["may_claim"])
    assert "did not by itself bring the class in" in cl and "brings the class into" not in cl, cl

    pert = {("d4", 64): (58, 1.5, "shared"), ("d0", 8): (8, 1.2, "shared")}
    v = judged(scenario(R=pert))
    st = status(v)
    print("the revival raises the class everywhere:", st)
    assert st["E10-3"] == "REFUTED" and st["E10-5"] == "REFUTED" and st["E10-1"] == "SUPPORTED"
    cl = " | ".join(v["may_claim"])
    assert "a negative control failed (E10-3, E10-5)" in cl and "brings the class" not in cl.split(" | ")[0] and "at V = 128 and 256" not in cl, cl

    v = judged(scenario(R={("d4", 256): (77, 2.1, "shared")}))
    st = status(v)
    print("the manipulation fails at d4 V256:", st)
    assert st["E10-0"] == "REFUTED" and st["E10-1"] == "VOID" and st["E10-7a"] == "VOID" and st["E10-2"] == "SUPPORTED" and not v["E10-0"]["cells"]["d4_V256"]["pass"] and v["E10-0"]["cells"]["d4_V128"]["pass"]
    assert "at V = 128 and 256" not in " | ".join(v["may_claim"])

    v = judged(scenario(), drop={("d4", 128, "R", 92)})
    st = status(v)
    print("one run missing:", st)
    assert st["E10-0"] == "INCOMPLETE" and st["E10-2"] == "INCOMPLETE" and st["E10-1"] == "SUPPORTED" and st["E10-6"] == "REFUTED"

    v = judged(scenario(P={("d4", 256): (180, 1.6, "shared")}))
    assert v["E10-6"]["status"] == "SUPPORTED" and "ten times stronger" in " | ".join(v["may_claim"])
    print("P arm reaching the criterion: E10-6 SUPPORTED: ok")

    try:
        judged(scenario(), wrong=G.name("d4", 64, "B", 91))
        raise AssertionError("wrong arguments were accepted")
    except SystemExit as e:
        assert "registered arguments" in str(e), e
    print("wrong stored arguments stop the gate: ok")

    with tempfile.TemporaryDirectory() as t:
        fabricate(t, scenario())
        G.L.write_verdict(t, "synth10_verdict.json", G.decide(t), KEYS)
        before = open(os.path.join(t, "runs_core", "synth10_verdict.json")).read()
        shutil.rmtree(os.path.join(t, "runs_synth"))
        G.L.write_verdict(t, "synth10_verdict.json", G.decide(t), KEYS)
        assert open(os.path.join(t, "runs_core", "synth10_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all synth10-gate tests passed")


if __name__ == "__main__":
    run()
