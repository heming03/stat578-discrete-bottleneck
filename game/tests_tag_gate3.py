"""Tests of tag_gate3.py on fabricated result files.   python tests_tag_gate3.py"""
import json
import os
import tempfile

import tag_gate3 as G


def write(root, name, probe=None, tag=None, words=None):
    if probe is not None:
        d = os.path.join(root, "runs", name)
        os.makedirs(d, exist_ok=True)
        json.dump({"sender": {"linear": {"acc": probe / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))
    if tag is not None:
        d = os.path.join(root, "runs_core", name)
        os.makedirs(d, exist_ok=True)
        json.dump(tag, open(os.path.join(d, "tag.json"), "w"))
    if words is not None:
        d = os.path.join(root, "runs_core", name)
        os.makedirs(d, exist_ok=True)
        json.dump({"word_info": words}, open(os.path.join(d, "attributes.json"), "w"))


def fab(root, itag6=3.5, iclass6=0.10, itag4=1.5, iclass4=0.17, skip=()):
    for s in range(5):
        write(root, "crop_V128_s%d" % s, probe=37.5, words={"H_word": 4.47, "class": 0.26})
    for s in G.SEEDS:
        write(root, "tagc2_V128_s%d" % s, probe=37.8, tag={"tag_probe_sender": 0.26, "H_word": 4.38, "I_tag": 0.0, "I_class": 0.253, "eta": 0.058})
        for b, it, ic, hh in ((4, itag4, iclass4, 4.4), (6, itag6, iclass6, 4.3)):
            n = "tagc%d_V128_s%d" % (b, s)
            if n not in skip:
                write(root, n, probe=30.0, tag={"tag_probe_sender": 0.97, "H_word": hh, "I_tag": it, "I_class": ic, "eta": ic / hh})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_tag_wins_world():
    v = verdict(itag6=3.5, iclass6=0.058 * (4.3 - 3.5), itag4=1.5, iclass4=0.058 * (4.4 - 1.5))
    assert v["T9a"]["status"] == "SUPPORTED" and v["T9b"]["status"] == "SUPPORTED" and v["T9c"]["status"] == "SUPPORTED" and "wins against" in v["may_claim"][0]


def test_tag_loses_world():
    v = verdict(itag6=0.1, iclass6=0.255, itag4=0.0, iclass4=0.26)
    assert v["T9a"]["status"] == "REFUTED" and v["T9b"]["status"] == "REFUTED" and v["T9c"]["status"] == "VOID" and "not taken" in v["may_claim"][0]


def test_budget_model_can_fail():
    v = verdict(itag6=3.5, iclass6=0.30)             # the tag is taken but the class information does not follow the budget
    assert v["T9a"]["status"] == "SUPPORTED" and v["T9c"]["status"] == "REFUTED"


def test_missing_runs():
    v = verdict(skip=("tagc6_V128_s1",))
    assert v["T9a"]["status"] == "INCOMPLETE"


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
    print("all tag-gate3 tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
