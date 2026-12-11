"""Tests of het_gate.py on fabricated result files.   python tests_het_gate.py"""
import json
import os
import tempfile

import het_gate as G


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def put(root, name, sender, receiver, H=None, I=None):
    write(os.path.join(root, "runs", name, "readouts.json"), {"sender": {"linear": {"acc": sender / 100.0}}, "receiver": {"linear": {"acc": receiver / 100.0}}})
    if H is not None:
        write(os.path.join(root, "runs_core", name, "attributes.json"), {"word_info": {"H_word": H, "class": I}})


def fab(root, cont=60.0, v2048=55.0, v128=52.0, eta128=0.22, eta2048=0.20, eta_lum=0.10, floor=40.0, skip=()):
    for s in (0, 1):
        for name, snd, rcv, H, eta in (("x_lumchroma_cont", cont, 50.0, None, None), ("x_lumchroma_V2048", v2048, 45.0, 7.5, eta2048), ("x_lumchroma_V128", v128, 44.0, 5.0, eta128),
                                       ("x_lumchroma_sigk32", 58.0, 47.0, None, None), ("x_lum_cont", 62.0, 63.0, None, None), ("x_lum_V2048", 57.0, 56.0, 7.4, eta_lum)):
            n = "%s_s%d" % (name, s)
            if n not in skip:
                put(root, n, snd, rcv, H, None if eta is None else eta * H)
        put(root, "floor_lumchroma_s%d" % s, floor, 38.0)
        put(root, "floor_lum_s%d" % s, floor, floor)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    for k in ("HX1", "HX2", "HX3", "HX4"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 4 and "Never claim" in G.report(v)


def test_hx1_gap_limit():
    assert verdict(cont=60.0, v2048=50.0)["HX1"]["status"] == "REFUTED"       # gap 10.0 > 9.6
    assert verdict(cont=60.0, v2048=50.5)["HX1"]["status"] == "SUPPORTED"     # gap 9.5


def test_hx2_hx3_hx4_thresholds():
    assert verdict(eta128=0.18)["HX2"]["status"] == "REFUTED"
    assert verdict(v128=44.0, floor=40.0)["HX3"]["status"] == "REFUTED"       # margin 4 < 5
    assert verdict(v128=46.0, floor=40.0)["HX3"]["status"] == "SUPPORTED"
    assert verdict(eta2048=0.09, eta_lum=0.10)["HX4"]["status"] == "REFUTED"


def test_missing_data_gives_incomplete():
    v = verdict(skip=("x_lumchroma_V2048_s0", "x_lumchroma_V2048_s1"))
    assert v["HX1"]["status"] == "INCOMPLETE" and v["HX4"]["status"] == "INCOMPLETE"
    v = verdict(skip=("x_lumchroma_V128_s1",))
    assert v["HX2"]["status"] == "INCOMPLETE" and v["HX3"]["status"] == "INCOMPLETE"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e))
    print("all het-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
