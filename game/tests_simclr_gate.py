"""Tests of simclr_gate.py: every branch of the block-H rules on fabricated result files.   python tests_simclr_gate.py
The game cells come from tests_exchange.fab (probe = 25 + 32 I(word; class)); the SimCLR cells are added on top."""
import json
import os
import tempfile

import simclr_gate as S
import tests_exchange as TE


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def fab(root, cont_crop=(66.0, 66.0, 66.0), eta_full=0.17, eta_crop=0.06, H_full=6.5, H_crop=6.3, b7_probe=None, skip_code=False):
    TE.fab(root)
    for s in range(3):
        write(os.path.join(root, "runs", "simclr_T0.5_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": 0.847}}})
        write(os.path.join(root, "runs", "simclr_T0.5_crop_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": cont_crop[s] / 100.0}}})
        for name, eta, H in (("simclrb7sig_s%d" % s, eta_full, H_full), ("simclrb7sig_crop_s%d" % s, eta_crop, H_crop)):
            I = eta * H
            probe = (b7_probe or {}).get(name, 25 + 32 * I)
            write(os.path.join(root, "runs", name, "readouts.json"), {"sender": {"linear": {"acc": probe / 100.0}}})
            if not skip_code:
                write(os.path.join(root, "runs_core", name, "simclr_code.json"), {"eta": eta, "H_word": H, "I_class": I})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return S.decide(root)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    assert v["HS1"]["status"] == "SUPPORTED" and v["HS2"]["status"] == "SUPPORTED" and v["HS3"]["status"] == "SUPPORTED", (v["HS1"], v["HS2"], v["HS3"])
    assert len(v["may_claim"]) == 3 and "Never claim" in S.report(v) and v["HS4"]["drop_continuous_simclr"] > 18


def test_hs1_counts_positive_seeds():
    # the 7-bit drop is 23.3 in the planted world; make the continuous drop larger in 1, 2 or 3 seeds by lowering the crop-only continuous probe
    assert verdict(cont_crop=(66, 66, 66))["HS1"]["status"] == "SUPPORTED"
    assert verdict(cont_crop=(66, 66, 55))["HS1"]["status"] == "SUPPORTED"            # 2 of 3 positive and the mean is positive
    assert verdict(cont_crop=(66, 55, 55))["HS1"]["status"] == "UNRESOLVED"           # exactly one positive
    assert verdict(cont_crop=(55, 55, 55))["HS1"]["status"] == "REFUTED"


def test_hs2_band_and_drop():
    assert verdict(eta_full=0.30)["HS2"]["status"] == "PARTIAL"                        # outside the band, but crop 0.06 is under two thirds of 0.30
    assert verdict(eta_crop=0.15)["HS2"]["status"] == "PARTIAL"                        # in the band, but the drop is only 0.88
    assert verdict(eta_full=0.30, eta_crop=0.28)["HS2"]["status"] == "REFUTED"


def test_hs3_tracking_fails_when_the_simclr_probes_ignore_the_code():
    v = verdict(b7_probe={"simclrb7sig_s0": 30.0, "simclrb7sig_s1": 30.0, "simclrb7sig_s2": 30.0, "simclrb7sig_crop_s0": 80.0, "simclrb7sig_crop_s1": 80.0, "simclrb7sig_crop_s2": 80.0})
    assert v["HS3"]["status"] == "REFUTED", v["HS3"]


def test_missing_files_give_incomplete():
    v = verdict(skip_code=True)
    assert v["HS2"]["status"] == "INCOMPLETE" and v["HS3"]["status"] == "INCOMPLETE" and v["HS1"]["status"] == "SUPPORTED"
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.remove(os.path.join(root, "runs", "simclr_T0.5_crop_s1", "readouts.json"))
        assert S.decide(root)["HS1"]["status"] == "INCOMPLETE"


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
    print("all simclr-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
