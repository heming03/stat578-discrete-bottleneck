"""Tests of synth7b_gate.py on fabricated worlds (CPU, seconds):  python tests_synth7b_gate.py

The scenarios of tests_synth7_gate.py on the extended grids, and the one that motivates the block: worlds whose edge lies below V = 16 (censored on the grid of block E7, resolved on the extended grid).
"""
import os
import tempfile

import synth7_gate as G7
import synth7b_gate as G
import tests_synth7_gate as T7


def test_old_scenarios():
    T7.run()


def test_low_edges_are_resolved():
    low = dict(T7.ACCESS, d0=3.6, d1=3.9, d2=4.4)                  # the edges of d0 and d1 below log2 16 = 4: censored on the old grid
    with tempfile.TemporaryDirectory() as t:
        T7.fabricate(t, low)
        v = G.decide(t)
        print("low edges, extended grid:", T7.status(v))
        assert all(v["ER6"]["censored"][w] == [""] * 5 for w in ("d0", "d1", "d2")), v["ER6"]["censored"]
        assert abs(v["ER6"]["edge"]["d0"]["log2V_mean"] - 3.6) < 0.5 and v["ER1"]["status"] == "SUPPORTED" and v["ER2a"]["status"] == "REFUTED"
        old = dict(G.G.GRIDS)
        try:
            G.G.GRIDS = {w: tuple(V for V in g if V >= 16) if w in ("d0", "d1", "d2") else g for w, g in old.items()}      # the grids of block E7
            v7 = G7.decide(t)
        finally:
            G.G.GRIDS = old
        print("the same worlds on the grid of block E7:", T7.status(v7))
        assert v7["ER1"]["status"] in ("INCOMPLETE", "VOID"), v7["ER1"]                  # on the old grid the rule cannot be evaluated (a prerequisite fails or the edge is censored)


def test_grids():
    assert G.G.GRIDS["d0"][:2] == (4, 8) and G.G.GRIDS["inv"][-2:] == (4096, 8192) and G.G.GRIDS["d3"] == (64, 128, 256, 512, 1024, 2048)
    assert G7.GRIDS is G.G.GRIDS


if __name__ == "__main__":
    for name in ("test_grids", "test_old_scenarios", "test_low_edges_are_resolved"):
        globals()[name]()
        print("ok    ", name)
    print("all synth7b-gate tests passed")
