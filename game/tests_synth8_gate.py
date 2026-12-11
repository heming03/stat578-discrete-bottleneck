"""Tests of synth8_gate.py on fabricated worlds (CPU, seconds):  python tests_synth8_gate.py

Fabricated runs_synth/syn8_*/{eval.json, codes.npy}: a world in which the pre-registered effects hold, a world in which the initialisation changes nothing, a world in which the manipulation fails, missing cells,
and the no-overwrite guard.  The codes are real codes (class only, colour only, class x colour folded onto V symbols) so that rho_obj goes through synth_theory.evaluate_code.
"""
import json
import os
import tempfile

import numpy as np
import torch

import synth_data as S
import synth_theory as T
import synth8_gate as G

F = S.state_to_factors(torch.arange(S.N_STATES)).numpy()


def code(kind, V, rng):
    if kind == "class":
        return F[:, 0] % V
    if kind == "colour":
        return F[:, 1] % V
    if kind == "both":
        return (F[:, 0] * 8 + F[:, 1]) % V
    if kind == "colour_noisy":                      # a colour code with 35% of the states assigned at random (what a trained Sender does)
        c = F[:, 1] % V
        flip = rng.random(S.N_STATES) < 0.35
        return np.where(flip, rng.integers(0, V, S.N_STATES), c)
    return rng.integers(0, V, S.N_STATES)


def info(c, eps, V):
    return float(T.evaluate_code(torch.as_tensor(c, dtype=torch.long), S.SIZE_LIST, T.q_matrices(S.SIZE_LIST, T.effective_eps(eps)), V)[1])


WORLD_COND = {"s6": "w6_colour_shared", "st": "w8_strict"}


def fabricate(root, scen, break_manip=(), drop=()):
    """scen[(w, V, init)] = (phi_class, phi_colour, code kind, B); the same for all seeds up to a small deterministic noise."""
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    pred = {"worlds": {}}
    for w, cond in WORLD_COND.items():
        eps = S.eps_vector(S.CONDITIONS[cond])
        pred["worlds"][w] = {"per_V": {}}
        for V in (6, 8, 16, 64):
            best = max(info(code(k, V, rng), eps, V) for k in ("class", "colour", "both"))
            pred["worlds"][w]["per_V"][str(V)] = {"I_opt": best}
    json.dump(pred, open(os.path.join(root, "runs_core", "synth_theory_predictions_w8.json"), "w"))
    for (w, V, init), (pc, pk, kind, B) in scen.items():
        eps = {f: float(S.CONDITIONS[WORLD_COND[w]][f]) for f in S.FACTORS}
        for s in G.SEEDS:
            nm = G.name(w, V, init, s)
            if (w, V, init) in drop:
                continue
            d = os.path.join(root, "runs_synth", nm)
            os.makedirs(d, exist_ok=True)
            jit = 0.02 * ((s * 7919) % 5 - 2) / 2
            r = {"eps": eps, "word": {"mi_frac": {"shape": max(0.0, pc + jit), "colour": max(0.0, pk + jit), "pos": 0.0, "scale": 0.0, "bg": 0.0}}, "sender": {"shape": {"bits": B + jit}},
                 "game": {"acc": 0.1}, "pretrain": {}}
            if init != "none":
                ok = (w, V, init) not in break_manip
                agents = G.AGENTS[init]
                r["pretrain"] = {"agents": {a: {"before": {"shape": 0.2, "colour": 2.5}, "after": {"shape": (2.5 if "shape" in G.FACTORS_OF[init] else 0.3) if ok else 1.0, "colour": 2.8}} for a in agents}}
            json.dump(r, open(os.path.join(d, "eval.json"), "w"))
            np.save(os.path.join(d, "codes.npy"), code(kind, V, rng).astype(np.int16))


def supported_world():
    sc = {}
    for V in (8, 16, 64):
        sc[("s6", V, "none")] = (0.02, 0.6, "colour_noisy", 0.2)
        sc[("s6", V, "cb")] = (0.7, 0.2, "class", 2.5)
        sc[("s6", V, "ckb")] = (0.6, 0.6, "both", 2.5)
    for V in (8, 16):
        sc[("s6", V, "cs")] = (0.2, 0.5, "colour_noisy", 1.0)
        sc[("s6", V, "cr")] = (0.5, 0.4, "class", 2.0)
        sc[("s6", V, "kb")] = (0.02, 0.7, "colour_noisy", 0.2)
    for V in (6, 16):
        sc[("st", V, "none")] = (0.1, 0.6, "colour_noisy", 0.3)
        sc[("st", V, "cb")] = (0.9, 0.1, "class", 2.5)
        sc[("st", V, "kb")] = (0.1, 0.7, "colour_noisy", 0.3)
    return sc


def null_world():
    sc = supported_world()
    for k in list(sc):
        if k[2] != "none":
            sc[k] = sc[(k[0], k[1], "none")]
    return sc


def status(v):
    return {k: v[k]["status"] for k in ("EA0", "EA1", "EA2", "EA3", "EA4", "EA5a", "EA5b", "EA6")}


def run():
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world())
        v = G.decide(t)
        st = status(v)
        print("supported world:", st)
        assert all(s == "SUPPORTED" for s in st.values()), st
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, null_world())
        v = G.decide(t)
        st = status(v)
        print("no effect of the initialisation:", st)
        assert st["EA1"] == "REFUTED" and st["EA2"] == "REFUTED" and st["EA5b"] == "REFUTED" and st["EA6"] == "REFUTED"
        assert st["EA3"] == "SUPPORTED" and st["EA4"] == "SUPPORTED" and st["EA5a"] == "SUPPORTED"                  # these describe the random initialisation or a control: they hold in a world without the effect
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world(), break_manip={("s6", 8, "cb")})
        v = G.decide(t)
        st = status(v)
        print("manipulation fails in s6 V8 cb:", st)
        assert st["EA0"] == "REFUTED" and st["EA1"] == "VOID" and st["EA2"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world(), drop={("s6", 16, "ckb"), ("st", 6, "cb")})
        v = G.decide(t)
        st = status(v)
        print("missing cells:", st)
        assert st["EA2"] == "INCOMPLETE" and st["EA5b"] == "INCOMPLETE" and st["EA0"] == "INCOMPLETE" and st["EA1"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as t:
        fabricate(t, supported_world())
        G.L.write_verdict(t, "synth8_verdict.json", G.decide(t), ("EA0", "EA1", "EA2", "EA3", "EA4", "EA5a", "EA5b", "EA6"))
        before = open(os.path.join(t, "runs_core", "synth8_verdict.json")).read()
        for d in os.listdir(os.path.join(t, "runs_synth")):
            os.remove(os.path.join(t, "runs_synth", d, "eval.json"))
        G.L.write_verdict(t, "synth8_verdict.json", G.decide(t), ("EA0", "EA1", "EA2", "EA3", "EA4", "EA5a", "EA5b", "EA6"))
        assert open(os.path.join(t, "runs_core", "synth8_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all synth8-gate tests passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
