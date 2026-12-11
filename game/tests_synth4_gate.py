"""Tests of synth4_gate.py on fabricated result files.   python tests_synth4_gate.py"""
import json
import os
import tempfile

import numpy as np

import synth4_gate as G
import synth_data as S
import synth_visibility as V

F = G.FACTORS


def write(root, name, phi, phi300=None, acc=0.03):
    d = os.path.join(root, "runs_synth", name)
    os.makedirs(d, exist_ok=True)
    ph = {f: float(phi.get(f, 0.0)) for f in F}
    p3 = ph if phi300 is None else {f: float(phi300.get(f, 0.0)) for f in F}
    json.dump({"word": {"mi_frac": ph}, "game": {"acc": acc}, "dynamics": [{"step": 0}, {"step": 300, "word": {"mi_frac": p3}}, {"step": 6000, "word": {"mi_frac": ph}}]}, open(os.path.join(d, "eval.json"), "w"))


def fab(root, boundary=None, rule=None, late_flip=0.0, skip=()):
    """boundary[eps]: the colour wins when c <= boundary[eps]; rule='product': the winner is the data-level product's; late_flip: fraction of runs whose step-300 top differs from the final one."""
    rng = np.random.default_rng(3)
    boundary = boundary or {0.0: 0.3, 0.2: 0.2, 0.4: 0.1}
    for e in G.EPS:
        for c in G.CONTRASTS:
            for s in G.SEEDS:
                n = G.run_name(e, c, s)
                if n in skip:
                    continue
                if rule == "product":
                    w = V.predicted_winner(G.info_of(e), c)[0]
                elif rule == "flat":
                    w = "bg"
                else:
                    w = "colour" if c <= boundary[e] else "bg"
                ph = {w: 0.9}
                p3 = ph
                if late_flip and rng.random() < late_flip:
                    p3 = {"bg" if w == "colour" else "colour": 0.9}
                write(root, n, ph, p3)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        return G.decide(root)


def test_helpers():
    assert abs(G.c50([0, 0, 1, 1, 1, 1, 1]) - (0.35 * 0.25) ** 0.5) < 1e-9
    assert G.c50([1, 1, 1, 1, 1, 1, 1]) == 0.5 and G.c50([0, 0, 0, 0, 0, 0, 0]) == 0.05
    assert abs(G.c50([0, 0.2, 0.8, 1, 1, 1, 1]) - np.exp(np.log(0.35) + 0.5 * (np.log(0.25) - np.log(0.35)))) < 1e-9
    r = G.pixel_ratio(0.25)
    assert 5 < r < 9, r                                           # the table value at c = 0.25 is 7.1
    assert G.run_name(0.2, 0.35, 7) == "syn4_V4_e20_c35_s7"


def test_boundary_world():
    v = verdict()
    for k in ("EX1", "EX2", "EX3", "EX4", "EX5", "EX6"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    e = v["EX7"]
    assert abs(e["c50"]["0.0"] - (0.35 * 0.25) ** 0.5) < 1e-9 and abs(e["c50"]["0.2"] - (0.25 * 0.18) ** 0.5) < 1e-9 and abs(e["c50"]["0.4"] - (0.12 * 0.08) ** 0.5) < 1e-9, e["c50"]
    assert e["c50"]["0.0"] > e["c50"]["0.2"] > e["c50"]["0.4"] and e["slope_ci95"][0] <= e["slope_logR50_on_loginfo_ratio"] <= e["slope_ci95"][1], e
    assert len(v["may_claim"]) >= 3


def test_product_world_supports_ex8():
    v = verdict(rule="product")
    assert v["EX8"]["status"] == "SUPPORTED", v["EX8"]


def test_flat_world():
    v = verdict(rule="flat")
    assert v["EX1"]["status"] == "REFUTED" and v["EX4"]["status"] == "REFUTED" and v["EX5"]["status"] == "REFUTED", v


def test_early_commitment_rule():
    v = verdict(late_flip=0.3)
    assert v["EX6"]["status"] == "REFUTED" and v["EX6"]["fraction_same"] < 0.9, v["EX6"]


def test_non_monotone_world():
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for s in G.SEEDS:                                         # at eps = 0, c = 0.18 the background wins again in all seeds although the colour won at c = 0.25 and 0.3
            write(root, G.run_name(0.0, 0.18, s), {"bg": 0.9})
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        v = G.decide(root)
        assert v["EX2"]["status"] == "REFUTED", v["EX2"]


def test_missing():
    v = verdict(skip=(G.run_name(0.0, 0.12, 6), G.run_name(0.4, 0.05, 9)))
    assert v["EX1"]["status"] == "INCOMPLETE" and v["EX2"]["status"] == "INCOMPLETE" and v["EX7"]["status"] == "INCOMPLETE"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e)[:500])
    print("all synth4-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
