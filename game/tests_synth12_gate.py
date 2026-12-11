"""Tests of synth12_gate.py on fabricated worlds (CPU, a minute):  python tests_synth12_gate.py

World A (everything as predicted): in d4c every filling arm fills 128 symbols with a competitor-keeping code (the g construction) and reads the class with 1.5 bit more than the base; in d4x the class bits do
not move; in e60 the base merges three classes (four symbols), the revival and the prototypes split all six over eight symbols of unequal frequencies, and the balance arm P3 uses eight symbols equally
often (six pure and two of three classes each: 2.19 bit, the most that equal frequencies allow).  Every rule supported.
World B: as A, but one arm raises the class bits by 0.6 bit in d4x (a side effect) and its e60 code is the base's partition split by colour: its E12-3 and E12-4 refuted, the other arms unchanged.
World C: one arm leaves the codebook as the base does: its E12-0 refuted and all its rules void.
World D: missing runs give INCOMPLETE, and an all-INCOMPLETE verdict does not overwrite a complete one.
"""
import json
import os
import shutil
import tempfile

import numpy as np

import synth12_gate as G
import synth_data as S
from tests_synth13_gate import CLS, COLOUR, POS, split_code

EPS = {"d4c": {"shape": 0.0, "colour": 0.0, "pos": 0.0, "scale": 0.3, "bg": 0.3}, "d4x": {"shape": 1.0, "colour": 0.0, "pos": 0.0, "scale": 0.3, "bg": 0.3},
       "e60": {"shape": 0.0, "colour": 0.6, "pos": 1.0, "scale": 0.3, "bg": 0.3}}


def code_of(cell, arm, filled, side_arm):
    if cell in ("d4c", "d4x"):
        if arm == "B" or not filled:
            return (COLOUR * 9 + POS) % 40
        return split_code(COLOUR * 9 + POS, 72, 128)
    base = np.minimum(CLS, 3)
    if arm == "B" or not filled:
        return base
    if arm == side_arm:
        return base * 2 + COLOUR % 2          # the base partition refined by the colour: eight symbols, the same class information
    if arm == "P3":
        rank = np.zeros(len(CLS), np.int64)
        for c in range(6):
            rank[CLS == c] = np.arange((CLS == c).sum())
        return np.where(rank < 648, CLS, 6 + (CLS >= 3))          # eight symbols, 648 states each
    return np.where((CLS < 2) & (COLOUR % 2 == 1), CLS + 6, CLS)


def fabricate(root, side_arm=None, empty_arm=None):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    for cell in G.CELLS:
        for arm in G.arms_of(cell):
            for i, s in enumerate(G.SEEDS):
                d = os.path.join(root, "runs_synth", G.name(cell, arm, s))
                os.makedirs(d, exist_ok=True)
                filled = arm != empty_arm
                np.save(os.path.join(d, "codes.npy"), code_of(cell, arm, filled, side_arm).astype(np.int16))
                bits = 0.2 + 0.01 * i
                if cell == "d4c" and arm != "B" and filled:
                    bits += 1.5
                if cell == "d4x" and arm == side_arm:
                    bits += 0.6
                json.dump({"sender": {"shape": {"bits": bits}}, "game": {"acc": 0.1}, "eps": EPS[cell]}, open(os.path.join(d, "eval.json"), "w"))


def statuses(v):
    return {k: v[k]["status"] for k in G.rules()}


def main():
    with tempfile.TemporaryDirectory() as t:
        a = os.path.join(t, "A")
        fabricate(a)
        v = G.decide(a)
        st = statuses(v)
        assert set(st.values()) == {"SUPPORTED"}, st
        c = v["E12-D"]["cells"]
        assert abs(c["e60_P3"]["I_class"] - 2.1887) < 1e-3 and abs(c["e60_P3"]["perplexity"] - 8) < 1e-9 and abs(c["e60_R"]["I_class"] - np.log2(6)) < 1e-9, c
        print("world A: every rule supported (%d rules); d4c R: g %.3f phi %.3f; e60 I_class base %.2f, R %.2f (perplexity %.2f), equal frequencies %.3f (perplexity %.2f)" % (
            len(st), c["d4c_R"]["g"], c["d4c_R"]["phi_c"], c["e60_B"]["I_class"], c["e60_R"]["I_class"], c["e60_R"]["perplexity"], c["e60_P3"]["I_class"], c["e60_P3"]["perplexity"]))
        x = G.FILL_ARMS[-1]
        b = os.path.join(t, "B")
        fabricate(b, side_arm=x)
        st = statuses(G.decide(b))
        bad = {k for k, s in st.items() if s != "SUPPORTED"}
        assert bad == {"E12-3" + x, "E12-4" + x}, st
        assert st["E12-3" + x] == "REFUTED" and st["E12-4" + x] == "REFUTED"
        print("world B: the side effect and the useless refinement of arm %s are refuted, nothing else: ok" % x)
        y = G.FILL_ARMS[0]
        c = os.path.join(t, "C")
        fabricate(c, empty_arm=y)
        st = statuses(G.decide(c))
        assert st["E12-0" + y] == "REFUTED" and all(st["E12-%d%s" % (r, y)] == "VOID" for r in (1, 2, 3, 4)), st
        assert st["E12-5"] == "VOID" and all(s == "SUPPORTED" for k, s in st.items() if not (k.endswith(y) or k == "E12-5")), st
        print("world C: an arm that does not fill is refuted on the manipulation and void elsewhere: ok")
        d = os.path.join(t, "D")
        fabricate(d)
        G.L.write_verdict(d, "synth12_verdict.json", G.decide(d), G.rules())
        shutil.rmtree(os.path.join(d, "runs_synth"))
        v = G.decide(d)
        assert set(statuses(v).values()) == {"INCOMPLETE"}, statuses(v)
        G.L.write_verdict(d, "synth12_verdict.json", v, G.rules())
        assert json.load(open(os.path.join(d, "runs_core", "synth12_verdict.json")))["E12-1" + y]["status"] == "SUPPORTED"
        print("world D: missing runs: ok")
        text = G.report(G.decide(a))
        assert "May claim" in text and "Never claim" in text and "manipulation" in text
    print("all synth12 gate tests passed")


if __name__ == "__main__":
    main()
