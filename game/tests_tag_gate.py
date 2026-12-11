"""Tests of tag_gate.py: every branch of the block-F rules on fabricated result files.   python tests_tag_gate.py
The 'supported world': the word takes the shared tag (I_tag = 0.97 b), the class information follows the budget model exactly
(I_class = 0.18 (H - I_tag)), the Sender probe is an increasing function of I_class, the placebo tag takes no bits, the continuous channel
barely notices the tag and V = 2048 loses a smaller share than V = 128."""
import json
import os
import tempfile

import tag_gate as G

ETA0 = 0.18


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def probe_of(i):
    return 36.0 + 31.0 * i


def fab(root, skip=(), tweak=None):
    tweak = tweak or {}

    def base(chan, seeds, H, probe=None):
        for s in seeds:
            n = "%s_s%d" % (chan, s)
            if n in skip:
                continue
            I = ETA0 * H if H else None
            write(os.path.join(root, "runs", n, "readouts.json"), {"sender": {"linear": {"acc": (probe if probe is not None else probe_of(I)) / 100.0}}})
            if H:
                write(os.path.join(root, "runs_core", n, "attributes.json"), {"word_info": {"H_word": H, "class": I}})

    base("V128", range(5), 5.2)
    base("V2048", range(2), 7.8)
    base("cont", range(2), None, probe=78.4)

    def tagged(name, probe, tag_probe=1.0, H=None, I_tag=None, I_class=None):
        if name in skip:
            return
        write(os.path.join(root, "runs", name, "readouts.json"), {"sender": {"linear": {"acc": probe / 100.0}}})
        t = {"tag_probe_sender": tag_probe}
        if H is not None:
            t.update(H_word=H, I_tag=I_tag, I_class=I_class, eta=I_class / H)
        write(os.path.join(root, "runs_core", name, "tag.json"), t)

    for s in (0, 1):
        for b in (2, 4, 6):
            H, It = 7.0, 0.97 * b
            Ic = tweak.get(("V128", b), ETA0 * (H - It))
            tagged("tag%d_V128_s%d" % (b, s), probe_of(Ic), H=H, I_tag=tweak.get(("tag", b), It), I_class=Ic)
        Hu = 5.2
        tagged("tag4u_V128_s%d" % s, probe_of(tweak.get("placebo_I", ETA0 * Hu)), H=Hu, I_tag=tweak.get("placebo_tag", 0.02), I_class=tweak.get("placebo_I", ETA0 * Hu))
        tagged("tag4_cont_s%d" % s, tweak.get("cont4", 76.0))
        tagged("tag6_cont_s%d" % s, 75.0)
        for b, H in ((4, 9.0), (6, 9.5)):
            It = 0.97 * b
            Ic = ETA0 * (H - It)
            tagged("tag%d_V2048_s%d" % (b, s), probe_of(Ic), H=H, I_tag=It, I_class=Ic)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    for k in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["tag_used"] and len(v["may_claim"]) == 7
    assert "May claim" in G.report(v) and "Never claim" in G.report(v)


def test_f1_refuted_voids_the_rest():
    v = verdict(tweak={("tag", 4): 1.0})                         # the word carries only 1 of the 4 tag bits
    assert v["F1"]["status"] == "REFUTED" and not v["tag_used"] and v["may_claim"] == []
    assert "void" in v["note"] and "void" in G.report(v)


def test_f2_needs_the_class_information_to_fall_by_a_third():
    assert verdict(tweak={("V128", 4): 0.8})["F2"]["status"] == "REFUTED"      # 0.8 of 0.936 is a fall of 15%, not a third
    assert verdict()["F2"]["status"] == "SUPPORTED"


def test_f3_budget_model_supported_partial_refuted():
    assert verdict()["F3"]["status"] == "SUPPORTED"
    one_off = verdict(tweak={("V128", 6): 0.18 * (7 - 5.82) + 0.5})            # b = 6 is 0.5 bit above the model
    assert one_off["F3"]["status"] == "PARTIAL", one_off["F3"]
    two_off = verdict(tweak={("V128", 6): 0.9, ("V128", 4): 1.2})
    assert two_off["F3"]["status"] == "REFUTED", two_off["F3"]


def test_f4_placebo():
    assert verdict(tweak={"placebo_tag": 0.4})["F4"]["status"] == "REFUTED"    # the unshared tag was taken after all
    assert verdict(tweak={"placebo_I": 0.5})["F4"]["status"] == "REFUTED"      # the class information collapsed without any shared tag


def test_f5_needs_both_seeds_and_f6_the_smaller_share():
    assert verdict(tweak={"cont4": 50.0})["F5"]["status"] == "REFUTED"         # the continuous channel loses more than V = 128
    v = verdict()
    assert v["F5"]["seeds"][0]["wider_loses_less"] and v["F6"]["relative_loss_V2048"] < v["F6"]["relative_loss_V128"]


def test_f7_tracking_fails_when_the_probe_ignores_the_class_information():
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for n in os.listdir(os.path.join(root, "runs")):
            if "V128" in n or "V2048" in n:
                write(os.path.join(root, "runs", n, "readouts.json"), {"sender": {"linear": {"acc": 0.5}}})
        v = G.decide(root)
    assert v["F7"]["status"] == "REFUTED" or v["F7"]["spearman_I_class"] != v["F7"]["spearman_I_class"]


def test_missing_cells_give_incomplete():
    v = verdict(skip=("tag4_V128_s0", "tag4_V128_s1"))
    assert v["F1"]["status"] == "INCOMPLETE" and v["F2"]["status"] == "INCOMPLETE" and v["F3"]["status"] == "INCOMPLETE" and not v["tag_used"]
    assert verdict(skip=("tag4u_V128_s0", "tag4u_V128_s1"))["F4"]["status"] == "INCOMPLETE"
    assert verdict(skip=("tag4_cont_s1",))["F5"]["status"] in ("INCOMPLETE",)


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
    print("all tag-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
