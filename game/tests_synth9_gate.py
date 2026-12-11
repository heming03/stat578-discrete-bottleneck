"""Tests of synth9_gate.py on fabricated worlds (CPU, seconds):  python tests_synth9_gate.py

Fabricated runs_synth/syn9_*/{eval.json, codes.npy}: a world in which the pre-registered history effects hold, a world without any history effect, a world in which a prerequisite fails, missing cells, and the
no-overwrite guard.  The codes are real codes (class only, noisy colour, class x colour folded onto V symbols) so that rho_obj goes through synth_theory.evaluate_code.
"""
import json
import os
import tempfile

import numpy as np
import torch

import synth_data as S
import synth_theory as T
import synth9_gate as G
from tests_synth8_gate import code, info

COND = {"s": "w6_colour_shared", "u": "w5_class_only"}


def fabricate(root, scen, drop=()):
    """scen[(V, sched, reset)] = dict(final=phi_c at the end, mid=phi_c at the switch, kind=code kind, B=class bits)."""
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    pred = {"worlds": {}}
    for w, cond in COND.items():
        eps = S.eps_vector(S.CONDITIONS[cond])
        pred["worlds"][w] = {"per_V": {str(V): {"I_opt": max(info(code(k, V, rng), eps, V) for k in ("class", "colour", "both"))} for V in (8, 16)}}
    json.dump(pred, open(os.path.join(root, "runs_core", "synth_theory_predictions_w9.json"), "w"))
    for (V, sched, rs), sc in scen.items():
        if (V, sched, rs) in drop:
            continue
        w = "s" if sched[1] == "S" else "u"
        eps = {f: float(S.CONDITIONS[COND[w]][f]) for f in S.FACTORS}
        for s in G.SEEDS:
            d = os.path.join(root, "runs_synth", G.name(V, sched, rs, s))
            os.makedirs(d, exist_ok=True)
            jit = 0.02 * ((s * 7919) % 5 - 2) / 2

            def word(p):
                return {"mi_frac": {"shape": max(0.0, p + jit), "colour": 0.5, "pos": 0.0, "scale": 0.0, "bg": 0.0}}

            dyn = [{"step": 0, "word": word(0.0)}, {"step": 3000, "word": word(sc["mid"])}]
            if rs:
                dyn.append({"step": 3000, "after_reset": True, "word": word(0.0)})
            dyn += [{"step": 3100, "word": word((sc["mid"] + sc["final"]) / 2)}, {"step": 6000, "word": word(sc["final"])}]
            r = {"eps": eps, "word": word(sc["final"]), "sender": {"shape": {"bits": sc["B"] + jit}}, "game": {"acc": 0.1}, "dynamics": dyn}
            json.dump(r, open(os.path.join(d, "eval.json"), "w"))
            np.save(os.path.join(d, "codes.npy"), code(sc["kind"], V, rng).astype(np.int16))


def supported_world():
    sc = {}
    for V in (8, 16):
        sc[(V, "SS", None)] = dict(final=0.02, mid=0.02, kind="colour_noisy", B=0.2)
        sc[(V, "UU", None)] = dict(final=0.9, mid=0.9, kind="class", B=2.5)
        sc[(V, "US", None)] = dict(final=0.6, mid=0.9, kind="both", B=2.4)
        sc[(V, "SU", None)] = dict(final=0.8, mid=0.02, kind="class", B=2.3)
    sc[(16, "US", "rsend")] = dict(final=0.1, mid=0.9, kind="colour_noisy", B=0.3)
    sc[(16, "US", "rheads")] = dict(final=0.55, mid=0.9, kind="both", B=2.4)
    sc[(16, "US", "rrecv")] = dict(final=0.4, mid=0.9, kind="both", B=2.2)
    sc[(16, "US", "rhead")] = dict(final=0.6, mid=0.9, kind="both", B=2.4)
    return sc


def null_world():
    sc = supported_world()
    for k in list(sc):
        if k[1] == "US":
            sc[k] = dict(sc[(k[0], "SS", None)], mid=0.9)
        if k[1] == "SU":
            sc[k] = dict(sc[(k[0], "UU", None)], mid=0.02)
    return sc


def status(v):
    return {k: v[k]["status"] for k in ("EC0", "EC1", "EC2", "EC3", "EC4a", "EC4b", "EC4c", "EC5")}


def run():
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world())
        st = status(G.decide(t))
        print("supported world:", st)
        assert all(s == "SUPPORTED" for s in st.values()), st
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, null_world())
        v = G.decide(t)
        st = status(v)
        print("no history effect:", st)
        assert st["EC0"] == "SUPPORTED" and st["EC1"] == "REFUTED" and st["EC3"] == "REFUTED" and st["EC5"] == "REFUTED" and st["EC4a"] == "REFUTED" and st["EC4b"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        sc = supported_world()
        sc[(16, "US", None)] = dict(sc[(16, "US", None)], mid=0.2)                       # the class was not learned in the first phase
        fabricate(t, sc)
        st = status(G.decide(t))
        print("prerequisite fails:", st)
        assert st["EC0"] == "REFUTED" and st["EC1"] == "VOID" and st["EC2"] == "VOID" and st["EC4a"] == "VOID" and st["EC5"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world(), drop={(16, "US", "rrecv"), (8, "US", None)})
        st = status(G.decide(t))
        print("missing cells:", st)
        assert st["EC4c"] == "INCOMPLETE" and st["EC5"] == "INCOMPLETE" and st["EC1"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world())
        keys = ("EC0", "EC1", "EC2", "EC3", "EC4a", "EC4b", "EC4c", "EC5")
        G.L.write_verdict(t, "synth9_verdict.json", G.decide(t), keys)
        before = open(os.path.join(t, "runs_core", "synth9_verdict.json")).read()
        for d in os.listdir(os.path.join(t, "runs_synth")):
            os.remove(os.path.join(t, "runs_synth", d, "eval.json"))
        G.L.write_verdict(t, "synth9_verdict.json", G.decide(t), keys)
        assert open(os.path.join(t, "runs_core", "synth9_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all synth9-gate tests passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
