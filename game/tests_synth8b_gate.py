"""Tests of synth8b_gate.py on fabricated worlds (CPU, seconds):  python tests_synth8b_gate.py
A world in which the word follows the readability DIFFERENCE, one in which it follows the class's readability only, a world in which the manipulation check fails, missing cells and the no-overwrite guard."""
import json
import math
import os
import tempfile

import numpy as np

import synth8b_gate as G

# (class bits, colour bits) of the Sender backbone at the start of the game, per initialisation
START = {"none": (0.2, 2.6), "cb": (2.58, 0.13), "kb": (0.35, 3.0), "ckb": (2.58, 3.0), "pb": (0.83, 0.63), "sb": (1.35, 0.18), "psb": (1.25, 0.09)}


def fabricate(root, phi_fn, break_pb=False, drop=()):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    for V in (8, 16):
        for i, (c0, k0) in START.items():
            if (V, i) in drop:
                continue
            for s in G.SEEDS:
                jit = 0.01 * ((s * 7919) % 5 - 2)
                pc, pk = phi_fn(c0, k0)
                r = {"word": {"mi_frac": {"shape": max(0.0, pc + jit), "colour": pk}}, "sender": {"shape": {"bits": c0}}, "dynamics": [{"step": 0, "sender": {"shape": c0 + 0.01 * jit, "colour": k0}}], "pretrain": {}}
                if i != "none":
                    colour_after = 1.5 if (break_pb and i == "pb") else k0
                    r["pretrain"] = {"agents": {a: {"before": {"shape": 0.2, "colour": 2.6}, "after": {"shape": c0, "colour": colour_after if i in G.E8B_INITS else 3.0}} for a in ("sender", "receiver")}}
                    if i in G.E8_INITS:
                        r["pretrain"] = {"agents": {a: {"before": {"shape": 0.2, "colour": 2.6}, "after": {"shape": c0, "colour": k0}} for a in ("sender", "receiver")}}
                d = os.path.join(root, "runs_synth", G.name(V, i, s))
                os.makedirs(d, exist_ok=True)
                json.dump(r, open(os.path.join(d, "eval.json"), "w"))


def follows_difference(c0, k0):
    return 0.02 + 0.6 / (1 + math.exp(-(c0 - k0) * 1.2)), 0.5


def follows_class_only(c0, k0):
    return 0.02 + 0.5 / (1 + math.exp(-(c0 - 1.9) * 3.0)), 0.5


def st(v):
    return {k: v[k]["status"] for k in ("EB0", "EB1", "EB2", "EB3")}


def run():
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, follows_difference)
        s = st(G.decide(t))
        print("the word follows the readability difference:", s)
        assert all(x == "SUPPORTED" for x in s.values()), s
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, follows_class_only)
        v = G.decide(t)
        s = st(v)
        print("the word follows the class's readability only:", s, "spearman V8 %.2f" % v["EB1"].get("spearman", float("nan")))
        assert s["EB2"] == "REFUTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, follows_difference, break_pb=True)
        s = st(G.decide(t))
        print("manipulation fails:", s)
        assert s["EB0"] == "REFUTED" and s["EB1"] == "VOID" and s["EB2"] == "VOID" and s["EB3"] == "VOID"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, follows_difference, drop={(8, "ckb")})
        s = st(G.decide(t))
        print("missing cell:", s)
        assert s["EB1"] == "INCOMPLETE" and s["EB2"] == "INCOMPLETE" and s["EB3"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, follows_difference)
        keys = ("EB0", "EB1", "EB2", "EB3")
        G.L.write_verdict(t, "synth8b_verdict.json", G.decide(t), keys)
        before = open(os.path.join(t, "runs_core", "synth8b_verdict.json")).read()
        for d in os.listdir(os.path.join(t, "runs_synth")):
            os.remove(os.path.join(t, "runs_synth", d, "eval.json"))
        G.L.write_verdict(t, "synth8b_verdict.json", G.decide(t), keys)
        assert open(os.path.join(t, "runs_core", "synth8b_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all synth8b-gate tests passed")


if __name__ == "__main__":
    run()
