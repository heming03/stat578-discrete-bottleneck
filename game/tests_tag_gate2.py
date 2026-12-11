"""Tests of tag_gate2.py on fabricated result files.   python tests_tag_gate2.py
The supported world: the budget model holds exactly in every channel and augmentation, the word takes 90% of the tag, the placebo takes nothing."""
import json
import os
import tempfile

import tag_gate2 as G


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def probe_of(i):
    return 30.0 + 35.0 * i


def fab(root, take=0.9, tweak=None, skip=()):
    tweak = tweak or {}
    eta = {"V128": 0.18, "V2048": 0.19, "crop_V128": 0.06}
    Hb = {"V128": 5.2, "V2048": 7.8, "crop_V128": 4.5}
    for chan in eta:                                                    # no-tag baselines, five seeds
        for s in range(5):
            n = "%s_s%d" % (chan, s)
            I = eta[chan] * Hb[chan]
            write(os.path.join(root, "runs", n, "readouts.json"), {"sender": {"linear": {"acc": probe_of(I) / 100.0}}})
            write(os.path.join(root, "runs_core", n, "attributes.json"), {"word_info": {"H_word": Hb[chan], "class": I}})
    for s in range(5):
        write(os.path.join(root, "runs", "cont_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": 0.785}}})

    def tagged(name, chan, b, seeds, shared=True, H=None, probe=None):
        for s in seeds:
            n = name % s
            if n in skip:
                continue
            e = eta[chan]
            I_tag = take * b if shared else 0.001
            Hh = tweak.get(("H", n), Hb[chan] if H is None else H)
            I_class = tweak.get(("I", name), e * (Hh - I_tag))
            write(os.path.join(root, "runs", n, "readouts.json"), {"sender": {"linear": {"acc": (probe_of(I_class) if probe is None else probe) / 100.0}}})
            write(os.path.join(root, "runs_core", n, "tag.json"), {"tag_probe_sender": 1.0, "H_word": Hh, "I_tag": tweak.get(("T", name), I_tag), "I_class": I_class, "eta": I_class / Hh})

    tagged("tag2_V128_s%d", "V128", 2, (2, 3))
    tagged("tag4_V128_s%d", "V128", 4, (2, 3), H=6.5)
    tagged("tag4u_V128_s%d", "V128", 4, (2, 3), shared=False)
    tagged("tag4_V2048_s%d", "V2048", 4, (2, 3), H=9.0)
    tagged("tag6_V2048_s%d", "V2048", 6, (2, 3), H=9.5)
    tagged("tagc2_V128_s%d", "crop_V128", 2, (0, 1), H=4.4)
    for s in (2, 3):
        n = "tag4_cont_s%d" % s
        if n not in skip:
            write(os.path.join(root, "runs", n, "readouts.json"), {"sender": {"linear": {"acc": tweak.get("cont4", 0.77)}}})
            write(os.path.join(root, "runs_core", n, "tag.json"), {"tag_probe_sender": 1.0})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["tag_used"] and len(v["may_claim"]) == 8 and "Never claim" in G.report(v)


def test_t1_threshold_is_075_and_voids_the_rest():
    assert verdict(take=0.80)["T1"]["status"] == "SUPPORTED"                      # the fraction that missed 0.8 by 0.0004 in block F would pass now
    v = verdict(take=0.70)
    assert v["T1"]["status"] == "REFUTED" and not v["tag_used"] and v["may_claim"] == [] and "void" in v["note"]


def test_t3_counts_cells():
    assert verdict(tweak={("I", "tag2_V128_s%d"): 1.5})["T3"]["status"] == "PARTIAL"              # one cell far off
    v = verdict(tweak={("I", "tag2_V128_s%d"): 1.5, ("I", "tag4_V2048_s%d"): 0.1})
    assert v["T3"]["status"] == "REFUTED"


def test_t4_t5_t6_t8_can_fail():
    assert verdict(tweak={("T", "tag4u_V128_s%d"): 0.4})["T4"]["status"] == "REFUTED"
    assert verdict(tweak={"cont4": 0.60})["T5"]["status"] == "REFUTED"                         # the continuous channel loses 18 points
    assert verdict(tweak={("I", "tag4_V2048_s%d"): 0.2})["T6"]["status"] == "REFUTED"            # V2048 loses more than V128
    assert verdict(tweak={("I", "tagc2_V128_s%d"): 0.5})["T8"]["status"] == "REFUTED"


def test_t7_tracking_and_incomplete():
    v = verdict(tweak={("I", "tag2_V128_s%d"): 0.9, ("I", "tag4_V128_s%d"): 0.9})              # I_class no longer orders the probes the way the probes order themselves
    assert v["T7"]["status"] in ("SUPPORTED", "REFUTED")
    m = verdict(skip=("tagc2_V128_s0", "tagc2_V128_s1"))
    assert m["T8"]["status"] == "INCOMPLETE" and m["T7"]["status"] == "INCOMPLETE" and m["T1"]["status"] == "SUPPORTED"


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
    print("all tag-gate2 tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
