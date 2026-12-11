"""Tests of synth14_gate.py on fabricated worlds (CPU, a minute):  python tests_synth14_gate.py

World A (the E12 picture, at both lengths): the base uses 40 symbols; R and P3 fill the codebook with competitor-keeping codes (P3's word gives the class less); R's backbone reads 1.5 bit more of the class
than its word says, P3's about 0.05.  Every rule supported.
World B: as A, but with doubled training the balance arm's backbone moves far above its word: E14-3 and E14-4 refuted, the 6,000-step rules unchanged.
World C: at 6,000 steps the revival's WORD takes the whole class and its backbone reads about what the word says: E14-1 supported, E14-2 refuted.
World D: at 6,000 steps the balance arm does not fill: E14-0a refuted, E14-1 and E14-2 void, the 12,000-step rules unchanged.
World E: missing runs give INCOMPLETE, and an all-INCOMPLETE verdict does not overwrite a complete one.
"""
import json
import os
import shutil
import tempfile

import numpy as np

import synth14_gate as G
from tests_synth13_gate import CLS, COLOUR, POS, split_code

EPS = {"shape": 0.0, "colour": 0.0, "pos": 0.0, "scale": 0.3, "bg": 0.3}
COMP = COLOUR * 9 + POS


def code_of(world, T, arm):
    base = COMP % 40
    if arm == "B" or (world == "D" and T == 6000 and arm == "P3"):
        return base
    if world == "C" and T == 6000 and arm == "R":
        return CLS * 21 + COMP % 21                  # the whole class in 126 symbols
    return split_code(COMP, 72, 128 if arm == "R" else 112)


def bits_of(world, T, arm, word, i):
    if arm == "B":
        return 0.2 + 0.01 * i
    if world == "C" and T == 6000 and arm == "R":
        return word - 0.03 + 0.001 * i
    excess = 1.5 if arm == "R" else 0.05
    if world == "B" and T == 12000 and arm == "P3":
        excess = 1.45
    return word + excess + 0.01 * i


def fabricate(root, world):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    for T in G.LENGTHS:
        for arm in G.ARMS:
            for i, s in enumerate(G.SEEDS):
                d = os.path.join(root, "runs_synth", G.name(T, arm, s))
                os.makedirs(d, exist_ok=True)
                code = code_of(world, T, arm)
                np.save(os.path.join(d, "codes.npy"), code.astype(np.int16))
                share = G.exact_share(code, "shape")
                word = share * np.log2(6)
                bits = bits_of(world, T, arm, word, i)
                dyn = [{"step": 0, "sender": {"shape": 0.2}, "word": {"mi_frac": {"shape": 0.0}}}, {"step": T, "sender": {"shape": bits}, "word": {"mi_frac": {"shape": share}}}]
                json.dump({"sender": {"shape": {"bits": bits}}, "game": {"acc": 0.1}, "eps": EPS, "dynamics": dyn}, open(os.path.join(d, "eval.json"), "w"))


def statuses(v):
    return {k: v[k]["status"] for k in G.rules()}


def main():
    all_ok = {k: "SUPPORTED" for k in G.rules()}
    with tempfile.TemporaryDirectory() as t:
        a = os.path.join(t, "A")
        fabricate(a, "A")
        v = G.decide(a)
        assert statuses(v) == all_ok, (statuses(v), v)
        c = v["E14-D"]["cells"]
        assert abs(c["T6_R"]["I_comp"] - np.log2(72)) < 1e-9 and c["T6_R"]["k"] == 128 and c["T12_B"]["k"] == 40 and c["T6_P3"]["traj"][-1][0] == 6000, c
        assert abs(v["E14-D"]["contrasts"]["B_gap_change_12_minus_6"]["mean"]) < 1e-9
        print("world A: every rule supported; R I_class %.3f, P3 %.3f, R - P3 backbone %.3f" % (c["T6_R"]["I_class"], c["T6_P3"]["I_class"], v["E14-D"]["contrasts"]["R_minus_P3_B_T6"]["mean"]))
        for world, want in (("B", dict(all_ok, **{"E14-3": "REFUTED", "E14-4": "REFUTED"})), ("C", dict(all_ok, **{"E14-2": "REFUTED"})),
                            ("D", dict(all_ok, **{"E14-0a": "REFUTED", "E14-1": "VOID", "E14-2": "VOID"}))):
            root = os.path.join(t, world)
            fabricate(root, world)
            got = statuses(G.decide(root))
            assert got == want, (world, got, G.decide(root))
            print("world %s: ok (%s)" % (world, ", ".join(k + " " + s for k, s in got.items() if s != "SUPPORTED")))
        e = os.path.join(t, "E")
        fabricate(e, "A")
        G.L.write_verdict(e, "synth14_verdict.json", G.decide(e), G.rules())
        shutil.rmtree(os.path.join(e, "runs_synth"))
        v = G.decide(e)
        assert set(statuses(v).values()) == {"INCOMPLETE"}, statuses(v)
        G.L.write_verdict(e, "synth14_verdict.json", v, G.rules())
        assert json.load(open(os.path.join(e, "runs_core", "synth14_verdict.json")))["E14-1"]["status"] == "SUPPORTED"
        print("world E: missing runs: ok")
        text = G.report(G.decide(a))
        assert "May claim" in text and "Never claim" in text and "R_minus_P3_B_T12" in text and "class bits" in text
        for w in ("B", "C", "D"):
            G.report(G.decide(os.path.join(t, w)))
    print("all synth14 gate tests passed")


if __name__ == "__main__":
    main()
