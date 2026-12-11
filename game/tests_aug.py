"""Tests of the augmentation policies of cifar_data.py (needs torchvision: run on the server).   python tests_aug.py"""
import argparse

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from game import MP1_DATA          # first: it puts Mini-Project 1 on the path

import cifar_data as C

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def ops(aug):
    return [repr(t) for t in C.ssl_transform(aug).transforms]


def test_names():
    check("full, crop, color parse", all(C.parse_aug(n)[0] == n for n in ("full", "crop", "color")))
    check("jit0.5 and cs0.8 parse with their parameter", C.parse_aug("jit0.5") == ("jit", 0.5) and C.parse_aug("cs0.8") == ("cs", 0.8))
    for bad in ("jit-1", "jit4", "cs0", "cs1.5", "csx", "foo"):
        try:
            C.parse_aug(bad)
            check("%s is rejected" % bad, False)
        except ValueError:
            check("%s is rejected" % bad, True)
    try:
        C.check_aug("nope")
        check("check_aug raises ArgumentTypeError", False)
    except argparse.ArgumentTypeError:
        check("check_aug raises ArgumentTypeError", True)


def test_equivalences():
    check("jit1 is the full pipeline", ops("jit1") == ops("full"))
    check("cs0.2 is the full pipeline", ops("cs0.2") == ops("full"))
    check("cs1 has no crop and is the 'color' policy", ops("cs1") == ops("color"))
    j0 = C.ssl_transform("jit0").transforms
    check("jit0 has no colour augmentation left: jitter of strength 0, grayscale probability 0", "brightness=None" in repr(j0[2]) or "(1.0, 1.0)" in repr(j0[2]) or "0.0" in repr(j0[3]))
    check("jit0 differs from crop only by those two inactive operations", [repr(t) for t in j0 if "ColorJitter" not in repr(t) and "RandomApply" not in repr(t) and "Grayscale" not in repr(t)] == [repr(t) for t in C.ssl_transform("crop").transforms])


def test_strength_scales():
    j = C.ssl_transform("jit0.5").transforms[2].transforms[0]
    check("jit0.5 halves the jitter: brightness range (0.8, 1.2)", tuple(round(x, 3) for x in j.brightness) == (0.8, 1.2) and abs(j.hue[1] - 0.05) < 1e-9)
    g = C.ssl_transform("jit0.5").transforms[3]
    check("jit0.5 halves the grayscale probability", abs(g.p - 0.1) < 1e-9)
    j2 = C.ssl_transform("jit2").transforms[2].transforms[0]
    check("jit2 doubles the jitter: brightness range (0.2, 1.8)", tuple(round(x, 3) for x in j2.brightness) == (0.2, 1.8))
    c = C.ssl_transform("cs0.5").transforms[0]
    check("cs0.5 restricts the crop scale to (0.5, 1)", tuple(c.scale) == (0.5, 1.0))


def test_apply():
    img = Image.fromarray((np.random.default_rng(0).random((32, 32, 3)) * 255).astype("uint8"))
    for aug in ("full", "crop", "color", "jit0.25", "jit2", "cs0.5", "cs0.8", "cs1"):
        out = C.ssl_transform(aug)(img)
        check("%s produces a (3, 32, 32) tensor" % aug, tuple(out.shape) == (3, 32, 32) and torch.isfinite(out).all().item())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all augmentation tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
