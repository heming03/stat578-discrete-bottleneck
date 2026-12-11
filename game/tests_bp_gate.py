"""Tests of bp_gate.py on fabricated result files.   python tests_bp_gate.py"""
import json
import os
import tempfile

import bp_gate as G


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def fab(root, crop_colour=1.2, full_colour=0.6, colour_layout=1.0, full_layout=0.5, word_colour_crop=0.05, word_colour_full=0.15, loss_colour=0.05, loss_shape=0.30, skip=(), word_big=False):
    for (chan, pol), names in G.CELLS.items():
        for n in names:
            if n in skip:
                continue
            col = {"full": full_colour, "crop": crop_colour, "color": full_colour}[pol]
            lay = {"full": full_layout, "crop": full_layout, "color": colour_layout}[pol]
            attr = {a: {"acc": 0.5, "bits": col if a in G.COLOUR else lay} for a in G.ATTRS}
            full_acc = [0.9] * 10
            acc = list(full_acc) if pol != "crop" else [0.9 - (loss_colour if i in G.CLASS_COLOUR else (loss_shape if i in G.CLASS_SHAPE else 0.1)) for i in range(10)]
            write(os.path.join(root, "runs_core", n, "backbone_probes.json"), {"attr": attr, "class": {"acc": 0.7, "bits": 1.0, "per_class_acc": acc}})
            if chan == "V128":
                wc = word_colour_crop if pol == "crop" else word_colour_full
                w = {a: (wc if a in G.COLOUR else 0.1) + (5.0 if word_big else 0.0) for a in G.ATTRS}
                w.update({"class": 0.5, "H_word": 5.0})
                write(os.path.join(root, "runs_core", n, "attributes.json"), {"word_info": w})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    for k in ("BP1", "BP2", "BP3", "BP4"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 4 and "Never claim" in G.report(v)


def test_each_rule_can_fail():
    assert verdict(crop_colour=0.5)["BP1"]["status"] == "REFUTED"
    assert verdict(colour_layout=0.4)["BP2"]["status"] == "REFUTED"
    assert verdict(word_big=True)["BP3"]["status"] == "REFUTED"                          # the words say more than the backbone
    assert verdict(word_colour_crop=0.3)["BP3"]["status"] == "REFUTED"                    # the word does not lose colour information under crop-only
    assert verdict(loss_colour=0.4, loss_shape=0.1)["BP4"]["status"] == "REFUTED"


def test_missing_runs_give_incomplete():
    v = verdict(skip=("color_cont_s1",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("BP1", "BP2", "BP3", "BP4")) and v["may_claim"] == []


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
    print("all bp-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
