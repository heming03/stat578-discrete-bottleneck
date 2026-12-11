"""Tests of synth7_gate.py on fabricated worlds (CPU, seconds):  python tests_synth7_gate.py

Fabricated runs_synth/syn7_*/eval.json whose class bits follow a logistic curve of log2 V with a chosen EDGE per world: an 'accessibility' world (the edge moves with the visible competitor and not with the
inaccessible information), an 'information' world (the edge follows the total shared information), a world where a prerequisite fails, a censored world, missing cells and the no-overwrite guard.
"""
import json
import math
import os
import tempfile

import numpy as np

import synth7_gate as G

X = {"d0": (6.34, 3.58, 3.0, 1), "d1": (6.35, 3.58, 3.01, 2), "d2": (6.59, 3.58, 3.25, 2), "d3": (7.64, 3.58, 4.31, 2), "d4": (9.51, 7.0, 6.17, 2), "inv": (9.17, 7.0, 3.0, 1)}
ACCESS = {"d0": 4.9, "d1": 5.2, "d2": 7.0, "d3": 8.8, "d4": 9.8, "inv": 5.2}
INFO = {"d0": 4.9, "d1": 4.9, "d2": 5.2, "d3": 7.0, "d4": 9.0, "inv": 8.8}


def fabricate(root, edge, b_u=2.5, drop=(), steep=0.45):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    json.dump({"worlds": {w: {"x_info": x[0], "x_need": x[1], "x_acc": x[2], "x_pres": x[3]} for w, x in X.items()}}, open(os.path.join(root, "runs_core", "synth_theory_predictions_w7.json"), "w"))
    for w, grid in G.GRIDS.items():
        for kind, vs in (("s", grid), ("u", (G.U_V,))):
            for V in vs:
                if (w, kind, V) in drop:
                    continue
                for k, s in enumerate(G.SEEDS):
                    e = edge[w] + 0.12 * (k - 2)
                    b = 2.585 / (1 + math.exp(-(math.log2(V) - e) / steep)) if kind == "s" else b_u
                    d = os.path.join(root, "runs_synth", G.name(w, kind, V, s))
                    os.makedirs(d, exist_ok=True)
                    json.dump({"sender": {"shape": {"bits": b}}, "word": {"mi_frac": {"shape": 0.1, "colour": 0.5, "pos": 0.3}}}, open(os.path.join(d, "eval.json"), "w"))


def status(v):
    return {k: v[k]["status"] for k in ("ER0", "ER1", "ER2a", "ER2b", "ER3", "ER3x", "ER4")}


def run():
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, ACCESS)
        v = G.decide(t)
        st = status(v)
        print("accessibility world:", st, "winner", v["ER5"]["winner"], "MAE", {p: round(x["mae"], 2) for p, x in v["ER5"]["table"].items()})
        assert st["ER0"] == "SUPPORTED" and st["ER1"] == "SUPPORTED" and st["ER2a"] == "REFUTED" and st["ER2b"] == "SUPPORTED" and st["ER3"] == "SUPPORTED" and st["ER3x"] == "REFUTED" and st["ER4"] == "SUPPORTED"
        assert abs(v["ER6"]["edge"]["d3"]["log2V_mean"] - 8.8) < 0.5, v["ER6"]["edge"]["d3"]
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, INFO)
        v = G.decide(t)
        st = status(v)
        print("information world:", st, "winner", v["ER5"]["winner"])
        assert st["ER3"] == "REFUTED" and st["ER3x"] == "SUPPORTED" and st["ER4"] == "REFUTED" and v["ER5"]["winner"] == "x_info"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, ACCESS, b_u=1.5)
        st = status(G.decide(t))
        print("prerequisite fails (the U twin does not take the class):", st)
        assert st["ER0"] == "REFUTED" and st["ER1"] == "VOID"
    with tempfile.TemporaryDirectory() as t:
        e = dict(ACCESS, d4=14.0)                                # the edge of d4 lies above the largest grid V
        fabricate(t, e)
        v = G.decide(t)
        print("censored world:", status(v))
        assert v["ER6"]["censored"]["d4"] == ["high"] * 5 and v["ER4"]["status"] == "INCOMPLETE" and v["ER5"]["status"] == "INCOMPLETE"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, ACCESS, drop={("d3", "s", 512)})
        st = status(G.decide(t))
        print("missing cell:", st)
        assert st["ER1"] == "INCOMPLETE" and st["ER0"] == "INCOMPLETE" and st["ER3"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, ACCESS)
        keys = ("ER0", "ER1", "ER2a", "ER2b", "ER3", "ER3x", "ER4")
        G.L.write_verdict(t, "synth7_verdict.json", G.decide(t), keys)
        before = open(os.path.join(t, "runs_core", "synth7_verdict.json")).read()
        for d in os.listdir(os.path.join(t, "runs_synth")):
            os.remove(os.path.join(t, "runs_synth", d, "eval.json"))
        G.L.write_verdict(t, "synth7_verdict.json", G.decide(t), keys)
        assert open(os.path.join(t, "runs_core", "synth7_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all synth7-gate tests passed")


if __name__ == "__main__":
    run()
