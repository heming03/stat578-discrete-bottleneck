"""Tests of synth11_gate.py on fabricated worlds (CPU, seconds):  python tests_synth11_gate.py

Worlds: the one I predict (the random start keeps the colour until high noise, the class pretraining switches early), a world in which the objective wins immediately, one in which training never switches, a
failed manipulation, a non-monotone dose, missing runs and the no-overwrite guard.  The codes are real codes, so that the exact share and I(M; b) run through the real functions.
"""
import json
import os
import tempfile

import numpy as np

import synth_data as S
import synth11_gate as G
from theory_nonid import factor_index_full

F = factor_index_full()
CODES = {"colour": F["colour"], "class": np.where(F["shape"] < 4, F["shape"], 4 + 2 * (F["shape"] - 4) + (F["colour"] >= 4))}


def scenario(none=(0.01, 0.02, 0.05, 0.2, 0.4, 0.7, 0.9), cb=(0.5, 0.8, 0.9, 0.95, 0.95, 0.95, 0.95)):
    return {"none": dict(zip(G.EPS, none)), "cb": dict(zip(G.EPS, cb))}


def fabricate(root, scen, break_manip=(), drop=(), theory=True):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    if theory:
        json.dump({"per_eps": {"%.2f" % e: {"I_best": 3.0 if e == 0 else 2.7, "delta_bits": 2.0 * min(1.0, e * 3)} for e in G.EPS}},
                  open(os.path.join(root, "runs_core", "synth11_theory.json"), "w"))
    for arm in G.ARMS:
        for e in G.EPS:
            for s in G.SEEDS:
                if (e, arm, s) in drop or (e, arm) in drop:
                    continue
                d = os.path.join(root, "runs_synth", G.name(e, arm, s))
                os.makedirs(d, exist_ok=True)
                jit = 0.005 * ((s * 7919) % 5 - 2)
                phi = max(0.0, scen[arm][e] + jit)
                r = {"eps": dict(S.CONDITIONS["w6_colour_shared"], colour=e), "word": {"mi_frac": {"shape": phi, "colour": max(0.0, 0.7 - phi + jit), "pos": 0.0, "scale": 0.0, "bg": 0.0}},
                     "sender": {"shape": {"bits": 0.3 + 2 * phi}}, "game": {"acc": 0.05}, "pretrain": {}}
                if arm == "cb":
                    ok = (e, arm) not in break_manip
                    r["pretrain"] = {"agents": {a: {"before": {"shape": 0.2}, "after": {"shape": 2.5 if ok else 1.2}} for a in ("sender", "receiver")}}
                json.dump(r, open(os.path.join(d, "eval.json"), "w"))
                np.save(os.path.join(d, "codes.npy"), CODES["class" if phi >= 0.5 else "colour"].astype(np.int16))


def judged(**kw):
    with tempfile.TemporaryDirectory() as root:
        scen = kw.pop("scen", None) or scenario()
        fabricate(root, scen, **kw)
        return G.decide(root)


def st(v):
    return {k: v[k]["status"] for k in G.RULES}


def run():
    v = judged()
    print("predicted:", st(v))
    assert all(x == "SUPPORTED" for x in st(v).values()), st(v)
    assert v["E11-D"]["eps50_none"] == 0.75 and v["E11-D"]["eps50_cb"] == 0.0 and v["E11-D"]["ignored_at_eps"] == 0.6
    assert v["E11-D"]["cells"]["e0.90_none"]["exact_class"] > 0.9 and v["E11-D"]["cells"]["e0.15_none"]["exact_class"] < 0.01
    cl = " | ".join(v["may_claim"])
    assert "keeps the colour" in cl and "smaller colour noise" in cl and "first keeps the class at colour noise 0.75" in cl, cl
    G.report(v)

    v = judged(scen=scenario(none=(0.05, 0.9, 0.95, 0.95, 0.95, 0.95, 0.95)))
    print("objective wins at once:", st(v))
    assert st(v)["E11-2"] == "REFUTED" and st(v)["E11-3"] == "REFUTED" and st(v)["E11-4"] == "SUPPORTED" and st(v)["E11-7"] == "SUPPORTED"
    assert "E11-2 refuted" in " | ".join(v["may_claim"])

    v = judged(scen=scenario(none=(0.01,) * 7, cb=(0.1,) * 7))
    print("never switches:", st(v))
    assert st(v)["E11-4"] == "REFUTED" and st(v)["E11-6"] == "REFUTED" and st(v)["E11-7"] == "REFUTED" and st(v)["E11-2"] == "SUPPORTED"
    assert v["E11-7"]["eps50_cb"] == float("inf")

    v = judged(break_manip={(0.3, "cb")})
    print("manipulation fails at 0.3:", st(v))
    assert st(v)["E11-0"] == "REFUTED" and st(v)["E11-6"] == "VOID" and st(v)["E11-7"] == "VOID" and st(v)["E11-4"] == "SUPPORTED"

    v = judged(scen=scenario(none=(0.01, 0.02, 0.05, 0.45, 0.2, 0.7, 0.9)))
    print("non-monotone:", st(v))
    assert st(v)["E11-5"] == "REFUTED" and st(v)["E11-3"] == "SUPPORTED"

    v = judged(drop={(0.45, "none", 102)})
    print("missing run:", st(v))
    assert st(v)["E11-3"] == st(v)["E11-5"] == st(v)["E11-7"] == "INCOMPLETE" and st(v)["E11-2"] == "SUPPORTED"

    with tempfile.TemporaryDirectory() as root:
        fabricate(root, scenario())
        import sys
        argv = sys.argv
        sys.argv = ["x", "--root", root]
        try:
            G.main()
            before = open(os.path.join(root, "runs_core", "synth11_verdict.json")).read()
            for d in os.listdir(os.path.join(root, "runs_synth")):
                os.remove(os.path.join(root, "runs_synth", d, "eval.json"))
            G.main()
        finally:
            sys.argv = argv
        assert open(os.path.join(root, "runs_core", "synth11_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all E11-gate tests passed")


if __name__ == "__main__":
    run()
