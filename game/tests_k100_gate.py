"""Tests of k100_gate.py on fabricated readouts.   python tests_k100_gate.py"""
import json
import os
import tempfile

import k100_gate as G


def write(root, name, acc):
    d = os.path.join(root, "runs", name)
    os.makedirs(d, exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))


def fab(root, hard_drop=14.0, cont_drop=6.0, noise=(0.5, -0.4, 0.2), skip=(), floor=15.0, flip_logit=False):
    for i, s in enumerate(G.SEEDS):
        n = noise[i]
        write(root, "c100_floor_s%d" % s, floor)
        write(root, "c100_cont_s%d" % s, 52.0 + n)
        write(root, "c100_crop_cont_s%d" % s, 52.0 + n - cont_drop)
        for c, base in (("V2048", 32.0), ("V128", 27.0)):
            write(root, "c100_%s_s%d" % (c, s), base + n)
            write(root, "c100_crop_%s_s%d" % (c, s), base + n - hard_drop)
    for name in skip:
        os.remove(os.path.join(root, "runs", name, "readouts.json"))


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported():
    v = verdict()
    assert v["K1"]["status"] == "SUPPORTED" and v["K2"]["status"] == "SUPPORTED", (v["K1"], v["K2"])
    assert len(v["may_claim"]) == 2 and v["K3"]["status"] == "DESCRIPTIVE" and "floor" in v["K3"]


def test_refuted_and_unresolved():
    v = verdict(hard_drop=3.0, cont_drop=6.0)                 # the hard channel loses LESS than the continuous one
    assert v["K1"]["status"] == "REFUTED" and v["K2"]["status"] == "REFUTED", v
    v = verdict(hard_drop=6.3, cont_drop=6.0, noise=(0.0, 0.0, 0.0))   # a tiny positive interaction with a seed-to-seed spread: unresolved or supported only if every seed is positive and the interval excludes 0
    assert v["K1"]["status"] in ("UNRESOLVED", "SUPPORTED"), v["K1"]


def test_floor_limited_flag():
    v = verdict(hard_drop=13.0, floor=15.0)                   # V = 128: 27 - 13 = 14 < floor + 3
    assert "V128 crop" in v["K3"]["floor_limited_cells"], v["K3"]


def test_missing():
    v = verdict(skip=("c100_crop_V2048_s1", "c100_floor_s2"))
    assert v["K1"]["status"] == "INCOMPLETE" and v["K2"]["status"] == "INCOMPLETE"


def test_interval_helper():
    m, lo, hi, n = G.interval([1.0, 2.0, 3.0])
    assert abs(m - 2.0) < 1e-12 and n == 3 and abs(hi - m - 4.303 / 3 ** 0.5) < 1e-9


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e)[:400])
    print("all k100-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
