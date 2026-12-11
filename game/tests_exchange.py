"""Tests of exchange_analysis.py: every branch of the block-E rules on fabricated result files, so that the mechanical verdict can be trusted.
    python tests_exchange.py
A fabricated root holds runs/<name>/readouts.json (Sender linear probe), runs_core/<name>/attributes.json (word information) and the two
model-free shared-bit files.  The 'supported' world: eta = 0.18 under full augmentation, 0.06 crop-only, 0.05 colour-only, the probe is an
increasing function of I(word; class), the words' attribute information follows Delta S in both interventions, the interaction is positive."""
import json
import os
import tempfile

import numpy as np

import exchange_analysis as X

COLOUR_ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
FULL_H = {"V4": 1.9, "V128": 5.2, "V2048": 7.8, "sigk7": 6.8, "V32": 3.2, "V512": 6.7, "V10": 3.0, "sigk5": 4.4, "sigk9": 6.0, "sigk11": 7.4}
CROP_H = {"V4": 1.9, "V128": 4.5, "V2048": 7.5, "sigk7": 7.0}
SEEDS = {"V4": 5, "V128": 5, "V2048": 2, "sigk7": 2, "V32": 3, "V512": 3, "V10": 2, "sigk5": 2, "sigk9": 2, "sigk11": 2}
DS_CROP = {a: (0.6 if a in COLOUR_ATTRS else 0.05) for a in X.ATTRS}
DS_COLOR = {a: (1.0 if a in ("top_minus_bottom", "left_minus_right") else 0.05) for a in X.ATTRS}


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def fab(root, eta_full=0.18, eta_crop=0.06, eta_color=0.05, probe_of=lambda i: 25 + 32 * i, attr_gain=0.3, ds_color=None, skip=(), inter=(5.0, 5.0)):
    """build a fake result tree; `attr_gain` scales how much each word's attribute information follows Delta S (negative: falls everywhere)."""
    ds_color = DS_COLOR if ds_color is None else ds_color

    def put(name, probe, H, eta, attr_base, extra=None):
        if name in skip:
            return
        write(os.path.join(root, "runs", name, "readouts.json"), {"sender": {"linear": {"acc": probe / 100.0}}})
        w = {"H_word": H, "class": eta * H}
        for a in X.ATTRS:
            w[a] = attr_base + (extra or {}).get(a, 0.0)
        write(os.path.join(root, "runs_core", name, "attributes.json"), {"word_info": w})

    for base, H in FULL_H.items():
        for s in range(SEEDS[base]):
            put("%s_s%d" % (base, s), probe_of(eta_full * H), H, eta_full, 0.2)
    for base, H in CROP_H.items():
        for s in range(SEEDS[base]):
            extra = {a: attr_gain * DS_CROP[a] for a in X.ATTRS} if base == "V128" else None
            put("crop_%s_s%d" % (base, s), probe_of(eta_crop * H), H, eta_crop, 0.2, extra)
    for s in (0, 1):
        extra = {a: attr_gain * ds_color[a] for a in X.ATTRS}
        put("color_V128_s%d" % s, probe_of(eta_color * 4.5), 4.5, eta_color, 0.2, extra)
    # the continuous channels have a probe but no word: full 78.4; colour-only = 78.4 - (drop(V128) - interaction), so that HA2 sees `inter`
    for s in (0, 1):
        if "cont_s%d" % s not in skip:
            write(os.path.join(root, "runs", "cont_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": 0.784}}})
        full_v, col_v = X.Data(root).probe("V128_s%d" % s), X.Data(root).probe("color_V128_s%d" % s)
        if full_v is not None and col_v is not None and "color_cont_s%d" % s not in skip:
            write(os.path.join(root, "runs", "color_cont_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": (78.4 - ((full_v - col_v) - inter[s])) / 100.0}}})
    full = {a: {"shared_bits": 0.2} for a in X.ATTRS}
    crop = {a: {"shared_bits": 0.2 + DS_CROP[a]} for a in X.ATTRS}
    color = {a: {"shared_bits": 0.2 + ds_color[a]} for a in X.ATTRS}
    write(os.path.join(root, "runs_core", "view_shared_info.json"), {"policies": {"full": full, "crop": crop}})
    write(os.path.join(root, "runs_core", "view_shared_info_color.json"), {"policies": {"color": color}})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return X.decide(root)


def test_rank_and_spearman_handle_ties_and_known_values():
    assert X.rank([3, 1, 2]).tolist() == [3, 1, 2]
    assert X.rank([5, 5, 1]).tolist() == [2.5, 2.5, 1]
    assert abs(X.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(X.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert X.spearman([1, 1, 1], [1, 2, 3]) != X.spearman([1, 1, 1], [1, 2, 3])          # a constant vector has no correlation (nan)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    assert v["HC1"]["status"] == "SUPPORTED" and v["HC2"]["status"] == "SUPPORTED", (v["HC1"], v["HC2"])
    assert v["HD"]["status"] == "SUPPORTED" and v["HD"]["oos_within_one_place"], v["HD"]
    assert v["HB2"]["status"] == "SUPPORTED", v["HB2"]
    assert v["HA2"]["status"] == "SUPPORTED", v["HA2"]
    assert not v["drop_exchange_rate"] and len(v["may_claim"]) == 5
    assert "a new principle" in v["never_claim"][0]
    assert "May claim" in X.report(v) and "Never claim" in X.report(v)


def test_hc1_is_refuted_when_one_unseen_vocabulary_leaves_the_band():
    ok = verdict()
    assert ok["HC1"]["cells"]["full V=512"]["inside"] and ok["HC1"]["cells"]["full V=32"]["inside"]
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for s in range(3):                                      # V = 512 with eta 0.30: outside [0.14, 0.23]
            path = os.path.join(root, "runs_core", "V512_s%d" % s, "attributes.json")
            a = json.load(open(path))
            a["word_info"]["class"] = 0.30 * a["word_info"]["H_word"]
            json.dump(a, open(path, "w"))
        v = X.decide(root)
    assert v["HC1"]["status"] == "REFUTED" and not v["HC1"]["cells"]["full V=512"]["inside"] and v["HC1"]["cells"]["full V=32"]["inside"]


def test_hc2_needs_eta_below_the_limit():
    assert verdict(eta_color=0.119)["HC2"]["status"] == "SUPPORTED"
    assert verdict(eta_color=0.121)["HC2"]["status"] == "REFUTED"


def test_hd_fails_when_the_probe_follows_the_bits_instead_of_the_class_information():
    v = verdict(probe_of=lambda i: 40.0)                         # a flat probe: no correlation with anything
    assert v["HD"]["status"] == "REFUTED", v["HD"]
    # the probe follows H(word) instead of I(word; class): rank(I) differs from rank(H) across policies, so the gap criterion fails
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for lab, names in X.SEEN + X.NEW_FULL + X.COLOR:
            for n in names:
                p = os.path.join(root, "runs_core", n, "attributes.json")
                if os.path.exists(p):
                    H = json.load(open(p))["word_info"]["H_word"]
                    write(os.path.join(root, "runs", n, "readouts.json"), {"sender": {"linear": {"acc": (20 + 6 * H) / 100.0}}})
        v = X.decide(root)
    assert v["HD"]["status"] == "REFUTED" and v["HD"]["spearman_H"] > v["HD"]["spearman_I"] - X.HD_GAP, v["HD"]


def test_exchange_rate_is_dropped_only_when_hc1_and_hd_are_both_refuted():
    v = verdict(eta_full=0.40, probe_of=lambda i: 40.0)           # eta far outside the band and a flat probe
    assert v["HC1"]["status"] == "REFUTED" and v["HD"]["status"] == "REFUTED" and v["drop_exchange_rate"]
    assert "DROPPED" in X.report(v)
    v2 = verdict(eta_full=0.40)                                  # eta outside the band, the probe still tracks I
    assert v2["HC1"]["status"] == "REFUTED" and not v2["drop_exchange_rate"]


def test_hb2_branches():
    assert verdict(ds_color={a: 0.1 for a in X.ATTRS})["HB2"]["status"] == "UNTESTABLE"            # no spread of Delta S: nothing can be tested
    assert verdict(attr_gain=-0.3)["HB2"]["status"] == "REFUTED"                                    # information about every attribute falls (see below)
    flat = verdict(attr_gain=0.0)["HB2"]                                                          # nothing moves: not refuted by the rule, not supported
    assert flat["status"] in ("UNRESOLVED", "REFUTED"), flat


def test_hb2_refuted_requires_every_attribute_to_fall():
    with tempfile.TemporaryDirectory() as root:
        fab(root, attr_gain=0.3)
        for s in (0, 1):                                         # make the words of the colour-only runs lose everything except one attribute
            path = os.path.join(root, "runs_core", "color_V128_s%d" % s, "attributes.json")
            a = json.load(open(path))
            for k in X.ATTRS:
                a["word_info"][k] = 0.05
            a["word_info"]["saturation"] = 0.5
            json.dump(a, open(path, "w"))
        v = X.decide(root)
    assert v["HB2"]["status"] != "REFUTED" and v["HB2"]["attributes_rising"] == ["saturation"]


def test_ha2_signs():
    assert verdict(inter=(5.0, 5.0))["HA2"]["status"] == "SUPPORTED"
    assert verdict(inter=(5.0, -2.0))["HA2"]["status"] == "UNRESOLVED"
    assert verdict(inter=(-1.0, -2.0))["HA2"]["status"] == "REFUTED"


def test_missing_data_gives_incomplete_not_a_verdict():
    v = verdict(skip=("V512_s0", "V512_s1", "V512_s2"))
    assert v["HC1"]["status"] == "INCOMPLETE" and v["HD"]["status"] == "INCOMPLETE"
    v = verdict(skip=("color_V128_s0", "color_V128_s1"))
    assert v["HC2"]["status"] == "INCOMPLETE" and v["HD"]["status"] == "INCOMPLETE" and v["HB2"]["status"] == "INCOMPLETE"
    v = verdict(skip=("color_cont_s1",))
    assert v["HA2"]["status"] == "INCOMPLETE"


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
    print("all exchange tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
