"""Tests of synth5_gate.py on fabricated result files.   python tests_synth5_gate.py"""
import json
import os
import shutil
import tempfile

import synth5_gate as G

F = G.FACTORS
HERE = os.path.dirname(os.path.abspath(__file__))


def write(root, name, phi, phi300=None, acc=0.03):
    d = os.path.join(root, "runs_synth", name)
    os.makedirs(d, exist_ok=True)
    ph = {f: float(phi.get(f, 0.0)) for f in F}
    p3 = ph if phi300 is None else {f: float(phi300.get(f, 0.0)) for f in F}
    json.dump({"word": {"mi_frac": ph}, "game": {"acc": acc}, "dynamics": [{"step": 0}, {"step": 300, "word": {"mi_frac": p3}}, {"step": 6000, "word": {"mi_frac": ph}}]}, open(os.path.join(d, "eval.json"), "w"))


NET = {1.0: {"shape": 0.002, "colour": 0.008, "pos": 0.02, "scale": 0.001, "bg": 0.85}, 0.1: {"shape": 0.003, "colour": 0.07, "pos": 0.12, "scale": 0.005, "bg": 0.10},
       0.05: {"shape": 0.003, "colour": 0.08, "pos": 0.12, "scale": 0.005, "bg": 0.03}, 0.03: {"shape": 0.003, "colour": 0.08, "pos": 0.12, "scale": 0.005, "bg": 0.010},
       0.02: {"shape": 0.003, "colour": 0.08, "pos": 0.12, "scale": 0.005, "bg": 0.005}, 0.01: {"shape": 0.003, "colour": 0.08, "pos": 0.12, "scale": 0.005, "bg": 0.002}}


def fab(root, takeover=0.03, flat=False, skip=(), shares=True):
    """the class factor wins when c <= takeover (flat: never)."""
    for V in G.VS:
        for c in G.CONTRASTS:
            for s in G.SEEDS:
                n = G.run_name(V, c, s)
                if n in skip:
                    continue
                w = "shape" if (not flat and c <= takeover) else "bg"
                write(root, n, {w: 0.9})
    if shares:
        rows = [{"run": "x", "contrast": c, "seed": s, "sender": {"share": NET[c], "bits": {}}} for c in G.CONTRASTS for s in G.SEEDS]
        json.dump(rows, open(os.path.join(root, "runs_synth", "accessibility_e5.json"), "w"))


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        shutil.copy(os.path.join(HERE, "runs_core", "synth_theory_predictions_w5.json"), os.path.join(root, "runs_core"))
        return G.decide(root)


def test_outcompeted_world():
    v = verdict()
    for k in ("EQ1", "EQ2", "EQ3", "EQ4", "EQ5"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    d = v["EQ6"]["contrast_at_which_phi_shape_reaches_0.5"]
    assert 0.03 < d["V8"] < 0.05 and 0.03 < d["V4"] < 0.05, d                       # the class factor first wins at c = 0.03, so the crossing lies between 0.05 and 0.03
    assert len(v["may_claim"]) == 2


def test_flat_world():
    v = verdict(flat=True)
    assert v["EQ1"]["status"] == "SUPPORTED" and v["EQ2"]["status"] == "REFUTED" and v["EQ4"]["status"] == "REFUTED", v
    assert v["EQ6"]["contrast_at_which_phi_shape_reaches_0.5"]["V8"] is None


def test_class_taken_everywhere():
    v = verdict(takeover=1.0)
    assert v["EQ1"]["status"] == "REFUTED" and v["EQ2"]["status"] == "SUPPORTED", v


def test_missing():
    v = verdict(skip=(G.run_name(8, 0.01, 12),))
    assert v["EQ2"]["status"] == "INCOMPLETE" and v["EQ3"]["status"] == "INCOMPLETE" and v["EQ5"]["status"] == "INCOMPLETE" and v["EQ1"]["status"] == "SUPPORTED"
    v = verdict(shares=False)
    assert v["EQ5"]["status"] == "INCOMPLETE" and v["EQ2"]["status"] == "SUPPORTED"


def test_first_crossing():
    c = G.first_crossing([0, 0, 0, 0, 1, 1])
    assert abs(c - (0.03 * 0.02) ** 0.5) < 1e-9
    assert G.first_crossing([0, 0, 0, 0, 0, 0]) is None and G.first_crossing([1, 1, 1, 1, 1, 1]) == 1.0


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
    print("all synth5-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
