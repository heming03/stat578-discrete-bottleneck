"""Tests of synth9b_gate.py on fabricated worlds (CPU, seconds):  python tests_synth9b_gate.py

Fabricated runs_synth/syn9b_*/{eval.json, codes.npy} (and the cells of block E9 for the comparison ED5): a world in which the history effects of E9 survive the restart of the learning rate, a world in which they were a
consequence of the decayed learning rate, a world in which a prerequisite fails, missing cells (of E9b and of E9), and the no-overwrite guard.  The codes are real codes so that rho_obj goes through synth_theory.evaluate_code.
"""
import json
import os
import tempfile

import numpy as np
import torch

import synth_data as S
import synth9b_gate as G
import tests_synth9_gate as T9
from tests_synth8_gate import code

COND = T9.COND


def fabricate9b(root, scen, drop=()):
    """scen[(V, sched)] = dict(final=phi_c at the end, mid=phi_c at the switch, kind=code kind, B=class bits)."""
    rng = np.random.default_rng(1)
    for (V, sched), sc in scen.items():
        if (V, sched) in drop:
            continue
        w = "s" if sched[1] == "S" else "u"
        eps = {f: float(S.CONDITIONS[COND[w]][f]) for f in S.FACTORS}
        for s in G.SEEDS:
            d = os.path.join(root, "runs_synth", G.name(V, sched, s))
            os.makedirs(d, exist_ok=True)
            jit = 0.02 * ((s * 7919) % 5 - 2) / 2

            def word(p):
                return {"mi_frac": {"shape": max(0.0, p + jit), "colour": 0.5, "pos": 0.0, "scale": 0.0, "bg": 0.0}}

            dyn = [{"step": 0, "word": word(0.0)}, {"step": 3000, "word": word(sc["mid"])}, {"step": 3100, "word": word((sc["mid"] + sc["final"]) / 2)}, {"step": 6000, "word": word(sc["final"])}]
            r = {"eps": eps, "word": word(sc["final"]), "sender": {"shape": {"bits": sc["B"] + jit}}, "game": {"acc": 0.1}, "dynamics": dyn}
            json.dump(r, open(os.path.join(d, "eval.json"), "w"))
            np.save(os.path.join(d, "codes.npy"), code(sc["kind"], V, rng).astype(np.int16))
            if (V, sched, s) == (16, "SU", G.SEEDS[0]):
                json.dump({"lr_restart": 1, "phases": [3000, 3000], "warmup": 300, "lr_fraction_at_step": {"3001": 1 / 300}}, open(os.path.join(d, "lr_schedule.json"), "w"))


def persistent_world():
    sc = {}
    for V in (8, 16):
        sc[(V, "SS")] = dict(final=0.02, mid=0.02, kind="colour_noisy", B=0.2)
        sc[(V, "UU")] = dict(final=0.9, mid=0.9, kind="class", B=2.5)
        sc[(V, "US")] = dict(final=0.6, mid=0.9, kind="both", B=2.4)
        sc[(V, "SU")] = dict(final=0.35, mid=0.02, kind="class", B=1.8)
    return sc


def lr_world():
    """the effects of block E9 were a consequence of the decayed learning rate: no persistence, full recovery"""
    sc = persistent_world()
    for V in (8, 16):
        sc[(V, "US")] = dict(final=0.04, mid=0.9, kind="colour_noisy", B=0.4)
        sc[(V, "SU")] = dict(final=0.85, mid=0.02, kind="class", B=2.5)
    return sc


def e9_scen():
    sc = {}
    for V in (8, 16):
        sc[(V, "SS", None)] = dict(final=0.02, mid=0.02, kind="colour_noisy", B=0.2)
        sc[(V, "UU", None)] = dict(final=0.9, mid=0.9, kind="class", B=2.5)
        sc[(V, "US", None)] = dict(final=0.7, mid=0.9, kind="both", B=2.4)
        sc[(V, "SU", None)] = dict(final=0.3, mid=0.02, kind="class", B=1.8)
    return sc


def status(v):
    return {k: v[k]["status"] for k in ("ED0", "ED1", "ED2", "ED3", "ED4", "ED5a", "ED5b")}


def run():
    with tempfile.TemporaryDirectory() as t:
        T9.fabricate(t, e9_scen())
        fabricate9b(t, persistent_world())
        st = status(G.decide(t))
        print("the effects survive the restart:", st)
        assert st["ED0"] == "SUPPORTED" and st["ED1"] == "SUPPORTED" and st["ED2"] == "REFUTED" and st["ED4"] == "SUPPORTED" and st["ED5a"] == "REFUTED" and st["ED5b"] == "REFUTED", st
    with tempfile.TemporaryDirectory() as t:
        T9.fabricate(t, e9_scen())
        fabricate9b(t, lr_world())
        v = G.decide(t)
        st = status(v)
        print("the effects were the decayed learning rate:", st)
        assert st["ED0"] == "SUPPORTED" and st["ED1"] == "REFUTED" and st["ED2"] == "SUPPORTED" and st["ED4"] == "REFUTED" and st["ED5a"] == "SUPPORTED" and st["ED5b"] == "SUPPORTED", st
        assert v["ED5a"]["mean"] > 0.4 and v["ED5a"]["ci95"][0] > 0
        assert v["ED6"]["lr_fraction_at_step"]["lr_restart"] == 1
    with tempfile.TemporaryDirectory() as t:
        T9.fabricate(t, e9_scen())
        sc = persistent_world()
        sc[(16, "US")] = dict(sc[(16, "US")], mid=0.2)                                   # the class was not learned in the first phase
        fabricate9b(t, sc)
        st = status(G.decide(t))
        print("prerequisite fails:", st)
        assert st["ED0"] == "REFUTED" and st["ED1"] == "VOID" and st["ED2"] == "VOID" and st["ED3"] == "VOID" and st["ED4"] == "SUPPORTED", st
    with tempfile.TemporaryDirectory() as t:
        T9.fabricate(t, e9_scen())
        fabricate9b(t, persistent_world(), drop={(8, "US"), (16, "SU")})
        st = status(G.decide(t))
        print("missing cells of E9b:", st)
        assert st["ED4"] == "INCOMPLETE" and st["ED0"] == "INCOMPLETE" and st["ED2"] == "INCOMPLETE" and st["ED5a"] == "INCOMPLETE" and st["ED5b"] == "REFUTED", st
    with tempfile.TemporaryDirectory() as t:
        fabricate9b(t, persistent_world())
        T9.fabricate(t, e9_scen(), drop={(16, "US", None)})                                # the cells of block E9 are missing
        os.makedirs(os.path.join(t, "runs_core"), exist_ok=True)
        st = status(G.decide(t))
        print("missing cells of E9:", st)
        assert st["ED5b"] == "INCOMPLETE" and st["ED5a"] == "REFUTED" and st["ED1"] == "SUPPORTED", st
    with tempfile.TemporaryDirectory() as t:
        T9.fabricate(t, e9_scen())
        fabricate9b(t, persistent_world())
        keys = ("ED0", "ED1", "ED2", "ED3", "ED4", "ED5a", "ED5b")
        G.L.write_verdict(t, "synth9b_verdict.json", G.decide(t), keys)
        before = open(os.path.join(t, "runs_core", "synth9b_verdict.json")).read()
        for d in os.listdir(os.path.join(t, "runs_synth")):
            if d.startswith("syn9b_"):
                os.remove(os.path.join(t, "runs_synth", d, "eval.json"))
        G.L.write_verdict(t, "synth9b_verdict.json", G.decide(t), keys)
        assert open(os.path.join(t, "runs_core", "synth9b_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all synth9b-gate tests passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
