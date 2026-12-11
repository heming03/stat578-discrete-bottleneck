"""Tests of synth13_gate.py on fabricated worlds (CPU, seconds):  python tests_synth13_gate.py

World A: every R code keeps colour x size exactly and splits the classes as evenly as possible (the construction behind g with S = 24): E13-0, E13-1, E13-2 supported, E13-3 refuted.
World B: every R code keeps only the colour and splits by class, then by position (the readable-only account): E13-1, E13-2 refuted, E13-3 supported.
World C: world B with one R run at V = 96 using too few symbols: E13-0 refuted, E13-2 and E13-3 void, E13-1 still evaluated.
World D: a missing run gives INCOMPLETE, and an all-INCOMPLETE verdict does not overwrite a complete one.
"""
import json
import os
import tempfile

import numpy as np

import synth13_gate as G
from synth10b_predictions import ceiling_share

F = G.F
CLS = F[:, G.S.FACTORS.index("shape")]
COLOUR = F[:, G.S.FACTORS.index("colour")]
SIZE = F[:, G.S.FACTORS.index("scale")]
POS = F[:, G.S.FACTORS.index("pos")]


def split_code(state, n_states, V):
    """k = V symbols: every competitor state gets base or base + 1 symbols, its classes split into as even groups as possible; symbols beyond six classes split a state further by position"""
    base, extra = divmod(V, n_states)
    code = np.zeros(len(state), np.int64)
    offset = 0
    for s in range(n_states):
        n = base + (1 if s < extra else 0)
        sel = state == s
        groups = min(n, 6)
        g = CLS[sel] * groups // 6
        sub = n // groups
        code[sel] = offset + g * sub + (POS[sel] % sub if sub > 1 else 0)
        offset += n
    return code


def fabricate(root, world):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    for V in G.VS:
        for arm in G.ARMS:
            for s in G.SEEDS:
                d = os.path.join(root, "runs_synth", G.name(V, arm, s))
                os.makedirs(d, exist_ok=True)
                if arm == "B":
                    code = (COLOUR * 3 + SIZE) % 20
                elif world == "A":
                    code = split_code(COLOUR * 3 + SIZE, 24, V)
                else:
                    code = split_code(COLOUR, 8, V)
                    if world == "C" and V == 96 and s == G.SEEDS[2]:
                        code = code % 60
                np.save(os.path.join(d, "codes.npy"), code.astype(np.int16))
                json.dump({"sender": {"shape": {"bits": 1.0}}, "game": {"acc": 0.1}}, open(os.path.join(d, "eval.json"), "w"))


def statuses(v):
    return {k: v[k]["status"] for k in G.RULES}


def main():
    with tempfile.TemporaryDirectory() as t:
        a = os.path.join(t, "A")
        fabricate(a, "A")
        v = G.decide(a)
        assert statuses(v) == {"E13-0": "SUPPORTED", "E13-1": "SUPPORTED", "E13-2": "SUPPORTED", "E13-3": "REFUTED"}, (statuses(v), v)
        for V in G.VS:
            c = v["E13-D"]["cells"]["V%d_R" % V]
            assert abs(c["phi_c"] - ceiling_share(V, 24)) < 1e-9 and c["k"] == V, c
        print("world A (g with every copied competitor holds): ok  phi_c %.3f / %.3f" % (v["E13-D"]["cells"]["V48_R"]["phi_c"], v["E13-D"]["cells"]["V96_R"]["phi_c"]))
        b = os.path.join(t, "B")
        fabricate(b, "B")
        v = G.decide(b)
        assert statuses(v) == {"E13-0": "SUPPORTED", "E13-1": "REFUTED", "E13-2": "REFUTED", "E13-3": "SUPPORTED"}, statuses(v)
        c = v["E13-D"]["cells"]["V96_R"]
        assert abs(c["phi_c"] - 1.0) < 1e-9 and abs(c["colour"] - 1.0) < 1e-9 and c["scale"] < 0.01 and c["k"] == 96, c
        print("world B (only the readable competitor is kept): ok")
        c_ = os.path.join(t, "C")
        fabricate(c_, "C")
        v = G.decide(c_)
        assert statuses(v) == {"E13-0": "REFUTED", "E13-1": "REFUTED", "E13-2": "VOID", "E13-3": "VOID"}, statuses(v)
        print("world C (a run at V = 96 not filled): ok")
        d = os.path.join(t, "D")
        fabricate(d, "A")
        G.L.write_verdict(d, "synth13_verdict.json", G.decide(d), G.RULES)
        import shutil
        shutil.rmtree(os.path.join(d, "runs_synth"))
        v = G.decide(d)
        assert set(statuses(v).values()) == {"INCOMPLETE"}, statuses(v)
        G.L.write_verdict(d, "synth13_verdict.json", v, G.RULES)
        assert json.load(open(os.path.join(d, "runs_core", "synth13_verdict.json")))["E13-1"]["status"] == "SUPPORTED"
        print("world D (missing runs): ok")
        text = G.report(G.decide(a))
        assert "May claim" in text and "Never claim" in text
    print("all synth13 gate tests passed")


if __name__ == "__main__":
    main()
