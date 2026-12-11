"""Tests of sens_gate.py: every branch of the block-S rules on fabricated result files.   python tests_sens_gate.py
The 'supported world': crop-only words move for colour (0.7) and little for geometry (0.2), colour-only words the other way round, full-augmentation
words are insensitive to both (0.1 and 0.1); the continuous features follow the same pattern; the probe loses accuracy under the family left shareable."""
import json
import os
import tempfile

import sens_gate as S


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


WORLD = {   # cell -> (R_C, R_G, D_C, D_G, L_C, L_G)
    "V128 full": (0.10, 0.10, 0.3, 0.3, 0.05, 0.05), "V128 crop": (0.70, 0.20, 0.9, 0.4, 0.30, 0.04), "V128 color": (0.15, 0.65, 0.4, 0.9, 0.03, 0.28),
    "cont full": (None, None, 0.3, 0.3, 0.05, 0.05), "cont crop": (None, None, 0.9, 0.4, 0.3, 0.04), "cont color": (None, None, 0.4, 0.9, 0.03, 0.28)}


def fab(root, world=None, drop=()):
    world = dict(WORLD, **(world or {}))
    for cell, names in S.CELLS.items():
        rc, rg, dc, dg, lc, lg = world[cell]
        for i, n in enumerate(names):
            if n in drop:
                continue
            fam = {"colour": {"feat": dc, "acc_loss": lc}, "geometry": {"feat": dg, "acc_loss": lg}}
            if rc is not None:
                fam["colour"]["flip"], fam["geometry"]["flip"] = rc, rg
            write(os.path.join(root, "runs_core", n, "sens.json"), {"family": fam})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return S.decide(root)


def test_everything_supported_in_the_planted_world():
    v = verdict()
    for k in ("SP1", "SP2", "SP3", "SP4", "SP5"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 4 and "Never claim" in S.report(v)


def test_sp1_counts_seeds_and_needs_both_halves():
    # crop-only models whose words move more for geometry in 2 of 5 seeds: only 3 of 5 agree, below the 4 required
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for n in ("crop_V128_s0", "crop_V128_s1"):
            j = json.load(open(os.path.join(root, "runs_core", n, "sens.json")))
            j["family"]["colour"]["flip"], j["family"]["geometry"]["flip"] = 0.2, 0.7
            json.dump(j, open(os.path.join(root, "runs_core", n, "sens.json"), "w"))
        v = S.decide(root)
    assert v["SP1"]["status"] == "PARTIAL" and v["SP1"]["crop_seeds_colour_gt_geometry"] == 3
    assert verdict(world={"V128 color": (0.65, 0.15, 0.4, 0.9, 0.03, 0.28)})["SP1"]["status"] == "PARTIAL"          # the colour-only half fails
    assert verdict(world={"V128 crop": (0.2, 0.7, 0.9, 0.4, 0.3, 0.04), "V128 color": (0.65, 0.15, 0.4, 0.9, 0.03, 0.28)})["SP1"]["status"] == "REFUTED"


def test_sp2_needs_a_factor_two_between_the_ratios():
    assert verdict(world={"V128 color": (0.70, 0.20, 0.4, 0.9, 0.03, 0.28)})["SP2"]["status"] == "REFUTED"           # the colour-only cell is as colour-sensitive: 3.5 against 3.5
    assert verdict(world={"V128 color": (0.40, 0.20, 0.4, 0.9, 0.03, 0.28)})["SP2"]["status"] == "REFUTED"           # ratio 2.0: 3.5 >= 2 x 2.0 fails
    assert verdict(world={"V128 color": (0.30, 0.20, 0.4, 0.9, 0.03, 0.28)})["SP2"]["status"] == "SUPPORTED"         # ratio 1.5: 3.5 >= 3.0 holds
    assert verdict()["SP2"]["status"] == "SUPPORTED"


def test_sp3_sp4_sp5():
    assert verdict(world={"V128 full": (0.80, 0.10, 0.3, 0.3, 0.05, 0.05)})["SP3"]["status"] == "PARTIAL"            # full is already colour-sensitive
    assert verdict(world={"V128 full": (0.80, 0.90, 0.3, 0.3, 0.05, 0.05)})["SP3"]["status"] == "REFUTED"
    assert verdict(world={"cont crop": (None, None, 0.3, 0.9, 0.3, 0.04)})["SP4"]["status"] == "REFUTED"
    assert verdict(world={"V128 crop": (0.7, 0.2, 0.9, 0.4, 0.05, 0.04)})["SP5"]["status"] == "PARTIAL"              # the probe barely notices the colour shift


def test_missing_runs_give_incomplete():
    v = verdict(drop=("color_V128_s1",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("SP1", "SP2", "SP3", "SP4", "SP5")) and v["may_claim"] == []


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
    print("all sens-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
