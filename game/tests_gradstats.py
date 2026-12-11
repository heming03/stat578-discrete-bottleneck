"""Tests of gradstats.py.   python tests_gradstats.py"""
import math

import torch

from gradstats import GradLogger

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def test_known_gradients():
    w = torch.zeros(2, requires_grad=True)
    v = torch.zeros(1, requires_grad=True)
    gl = GradLogger({"w": [w], "v": [v]})
    for a, b in (([3.0, 4.0], 1.0), ([4.0, 3.0], -2.0), ([-3.0, -4.0], 0.5)):
        w.grad, v.grad = torch.tensor(a), torch.tensor([b])
        gl.step()
    s = gl.summary()
    check("mean norm of w is (5 + 5 + 5) / 3 = 5", abs(s["w_norm"] - 5.0) < 1e-6)
    cos12 = (3 * 4 + 4 * 3) / 25.0
    cos23 = (4 * -3 + 3 * -4) / 25.0
    check("mean consecutive cosine of w is (24/25 - 24/25) / 2 = 0", abs(s["w_cos"] - (cos12 + cos23) / 2) < 1e-6)
    check("a scalar group has cosine +-1: (-1 + -1) / 2", abs(s["v_cos"] - (-1.0)) < 1e-6 or abs(s["v_cos"] - (math.copysign(1, 1) * (-1 + -1) / 2)) < 1e-6)
    gl.reset()
    check("reset clears the epoch statistics but keeps the previous gradient (the first step of the next epoch has a cosine)", all(math.isnan(v) for v in gl.summary().values()) and "w" in gl.prev)


def test_zero_gradient_and_missing_grad():
    w = torch.zeros(3, requires_grad=True)
    u = torch.zeros(3, requires_grad=True)
    gl = GradLogger({"w": [w], "u": [u]})
    w.grad = torch.zeros(3)
    u.grad = None
    gl.step()
    w.grad = torch.ones(3)
    gl.step()
    s = gl.summary()
    check("a zero gradient contributes a zero cosine, not NaN", s["w_cos"] == 0.0 and abs(s["w_norm"] - (0 + math.sqrt(3)) / 2) < 1e-6)
    check("a group without gradients is reported as NaN", math.isnan(s["u_norm"]))


def test_random_gradients_are_unaligned():
    torch.manual_seed(0)
    w = torch.zeros(2000, requires_grad=True)
    gl = GradLogger({"w": [w]})
    for _ in range(50):
        w.grad = torch.randn(2000)
        gl.step()
    check("independent random gradients have cosine near 0", abs(gl.summary()["w_cos"]) < 0.05)
    base = torch.randn(2000)
    gl2 = GradLogger({"w": [w]})
    for _ in range(50):
        w.grad = base + 0.3 * torch.randn(2000)
        gl2.step()
    check("a shared signal gives a cosine near 1", gl2.summary()["w_cos"] > 0.9)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all gradstats tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
