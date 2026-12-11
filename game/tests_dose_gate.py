"""Tests of dose_gate.py on fabricated result files.   python tests_dose_gate.py"""
import json
import os
import tempfile

import numpy as np

import dose_gate as G

ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]


def write(root, name, acc):
    d = os.path.join(root, "runs", name)
    os.makedirs(d, exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))


def fab(root, colour_v128=None, colour_cont=None, crop_v128=None, crop_cont=None, shared_col=None, shared_lay=None, skip=(), noise=0.1):
    rng = np.random.default_rng(0)
    cv = colour_v128 or {0.0: 37.5, 0.25: 50.0, 0.5: 60.0, 1.0: 67.1}
    cc = colour_cont or {0.0: 61.0, 0.25: 68.0, 0.5: 74.0, 1.0: 78.4}
    xv = crop_v128 or {0.2: 67.1, 0.5: 58.0, 0.8: 45.0, 1.0: 24.9}
    xc = crop_cont or {0.2: 78.4, 0.5: 74.0, 0.8: 68.0, 1.0: 52.7}
    for (lev, prefix, _) in G.COLOUR_AXIS:
        for ch, tab in (("V128", cv), ("cont", cc)):
            for s in G.SEEDS:
                n = "%s_s%d" % (G.name(prefix, ch), s)
                if n not in skip:
                    write(root, n, tab[lev] + noise * rng.standard_normal())
    for (lev, prefix, _) in G.CROP_AXIS:
        for ch, tab in (("V128", xv), ("cont", xc)):
            for s in G.SEEDS:
                n = "%s_s%d" % (G.name(prefix, ch), s)
                if n not in skip:
                    write(root, n, tab[lev] + noise * rng.standard_normal())
    for ch in ("V128", "cont"):
        for s in G.SEEDS:
            write(root, "%s_s%d" % (G.name(G.JIT2[0], ch), s), 70.0 + noise * rng.standard_normal())
    sc = shared_col or {"crop": 0.9, "jit0.25": 0.6, "jit0.5": 0.4, "full": 0.2}
    sl = shared_lay or {"full": 0.1, "cs0.5": 0.2, "cs0.8": 0.4, "color": 0.7}
    pol = {}
    for p in set(sc) | set(sl) | {"color", "crop", "full"}:
        pol[p] = {a: {"shared_bits": (sc.get(p, 0.3) if a in G.COLOUR else sl.get(p, 0.3))} for a in ATTRS}
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    json.dump({"policies": pol}, open(os.path.join(root, "runs_core", "view_shared_info_dose.json"), "w"))


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(**{"root": root, **kw})
        return G.decide(root)


def test_supported_world():
    v = verdict()
    for k in ("DR1", "DR2", "DR3", "DR4", "DR5"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 2 and v["DR6"]["status"] == "DESCRIPTIVE"


def test_each_rule_can_fail():
    # no dose-response: the interaction is the same at every level
    flat_v = {0.0: 57.1, 0.25: 57.1, 0.5: 57.1, 1.0: 67.1}
    assert verdict(colour_v128=flat_v)["DR1"]["status"] == "REFUTED"
    assert verdict(colour_cont={0.0: 78.0, 0.25: 70.0, 0.5: 74.0, 1.0: 78.4})["DR2"]["status"] == "REFUTED"                   # a dip in the continuous channel
    assert verdict(shared_col={"crop": 0.2, "jit0.25": 0.4, "jit0.5": 0.6, "full": 0.9})["DR3"]["status"] == "REFUTED"       # shared colour information goes the wrong way
    assert verdict(crop_v128={0.2: 67.1, 0.5: 66.0, 0.8: 65.0, 1.0: 64.0})["DR4"]["status"] == "REFUTED"                       # the crop axis barely matters
    assert verdict(shared_lay={"full": 0.7, "cs0.5": 0.4, "cs0.8": 0.2, "color": 0.1})["DR5"]["status"] == "REFUTED"


def test_missing_runs_give_incomplete():
    v = verdict(skip=("dose_jit0.5_cont_s1",))
    assert v["DR1"]["status"] == "INCOMPLETE" and v["DR2"]["status"] == "INCOMPLETE" and v["DR4"]["status"] == "SUPPORTED"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e)[:300])
    print("all dose-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
