"""Tests of synth_data.py (the synthetic factorised world).   python tests_synth.py     (CPU, a few seconds)"""
import math

import torch

import synth_data as S

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def all_images():
    idx = torch.arange(S.N_STATES)
    out = []
    for i in range(0, S.N_STATES, 512):
        out.append(S.clean(S.state_to_factors(idx[i:i + 512])))
    return torch.cat(out)


def test_states():
    idx = torch.arange(S.N_STATES)
    f = S.state_to_factors(idx)
    check("5,184 latent states", S.N_STATES == 6 * 8 * 9 * 3 * 4 == 5184)
    check("state <-> factors round trip", bool((S.factors_to_state(f) == idx).all()))
    check("every factor takes every value equally often", all(bool((torch.bincount(f[:, j], minlength=k) == S.N_STATES // k).all()) for j, k in enumerate(S.SIZE_LIST)))
    g = torch.Generator().manual_seed(0)
    d = S.sample_states(128, "cpu", g, distinct=True)
    check("distinct candidate sets have no duplicate state", d.unique().numel() == 128)


def test_render():
    x = all_images()
    check("images are (5184, 3, 32, 32) in [0, 1]", tuple(x.shape) == (5184, 3, 32, 32) and float(x.min()) >= 0.0 and float(x.max()) <= 1.0)
    flat = x.view(x.size(0), -1)
    # no two latent states give the same image (the world is injective): nearest neighbour distance of a random subset against everything
    g = torch.Generator().manual_seed(1)
    sub = torch.randperm(S.N_STATES, generator=g)[:300]
    d = torch.cdist(flat[sub], flat)
    d[torch.arange(300), sub] = float("inf")
    check("no two latent states render to (nearly) the same image: smallest distance %.3f" % float(d.min()), float(d.min()) > 0.3)
    # each factor is visible at the smallest scale: changing ONE factor changes the image by far more than the pixel noise could (the noise norm is 0.03 * sqrt(3072) = 1.66, and a
    # linear read-out only needs the separation per pixel), so every factor is recoverable
    base = torch.tensor([[0, 0, 4, 0, 0]])                 # circle, colour 0, centre, smallest, dark background
    for j, k in enumerate(S.SIZE_LIST):
        ds = []
        for a in range(k):
            for b in range(a + 1, k):
                fa, fb = base.clone(), base.clone()
                fa[0, j], fb[0, j] = a, b
                ds.append(float((S.clean(fa) - S.clean(fb)).norm()))
        check("factor %s: smallest change of the image when only it changes: %.2f (> 1)" % (S.FACTORS[j], min(ds)), min(ds) > 1.0)
    check("rendering is deterministic without jitter and noise", bool((S.clean(S.state_to_factors(torch.arange(50))) == x[:50]).all()))


def test_views():
    g = torch.Generator().manual_seed(2)
    n = 200000
    f = torch.stack([torch.randint(0, k, (n,), generator=g) for k in S.SIZE_LIST], dim=1)
    f0 = S.noisy_copy(f, [0, 0, 0, 0, 0], g)
    check("eps = 0 copies every factor", bool((f0 == f).all()))
    f1, f2 = S.noisy_copy(f, [1, 1, 1, 1, 1], g), S.noisy_copy(f, [1, 1, 1, 1, 1], g)
    check("eps = 1: the two views agree only by chance (1/K)", all(abs(float((f1[:, j] == f2[:, j]).float().mean()) - 1 / k) < 0.01 for j, k in enumerate(S.SIZE_LIST)))
    eps = [0.3, 0.0, 0.5, 0.7, 0.3]
    a, b = S.noisy_copy(f, eps, g), S.noisy_copy(f, eps, g)
    ok = True
    for j, (k, e) in enumerate(zip(S.SIZE_LIST, eps)):
        t = S.channel_matrix(k, e)
        p_same = float((t.T @ t).diagonal().sum() / k)                # P(a = b) = sum_f P(f) sum_a T[a, f]^2
        ok &= abs(float((a[:, j] == b[:, j]).float().mean()) - p_same) < 0.006
    check("agreement of the two views matches the channel matrix", ok)


def mc_mi(a, b, ka, kb):
    joint = torch.zeros(ka, kb)
    joint.index_put_((a, b), torch.ones(a.numel()), accumulate=True)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdim=True), joint.sum(0, keepdim=True)
    nz = joint > 0
    return float((joint[nz] * torch.log2(joint[nz] / (pa @ pb)[nz])).sum())


def test_information():
    full = S.cross_view_information([0, 0, 0, 0, 0])
    check("eps = 0: I(f1; f2) = log2 K for every factor", all(abs(full[f] - math.log2(S.SIZES[f])) < 1e-9 for f in S.FACTORS))
    none = S.cross_view_information([1, 1, 1, 1, 1])
    check("eps = 1: I(f1; f2) = 0", all(abs(none[f]) < 1e-9 for f in S.FACTORS))
    eps = [0.3, 0.1, 0.5, 0.7, 0.3]
    exact = S.cross_view_information(eps)
    g = torch.Generator().manual_seed(3)
    n = 1500000
    f = torch.stack([torch.randint(0, k, (n,), generator=g) for k in S.SIZE_LIST], dim=1)
    a, b = S.noisy_copy(f, eps, g), S.noisy_copy(f, eps, g)
    err = max(abs(exact[name] - mc_mi(a[:, j], b[:, j], S.SIZE_LIST[j], S.SIZE_LIST[j])) for j, name in enumerate(S.FACTORS))
    check("exact cross-view information agrees with a Monte-Carlo estimate (largest error %.4f bit)" % err, err < 0.006)
    d = S.cross_view_information(S.CONDITIONS["colour_shared"])
    check("named condition colour_shared: colour 3 bits, the class factor (shape) well below 2.585", abs(d["colour"] - 3.0) < 1e-9 and d["shape"] < 1.5)
    check("named condition colour_unshared: colour carries 0 bits", abs(S.cross_view_information(S.CONDITIONS["colour_unshared"])["colour"]) < 1e-9)


def test_background_contrast():
    f = torch.tensor([[0, 0, 4, 0, 0], [0, 0, 4, 0, 1]])           # the same object, the dark and the light background
    base = S.clean(f)
    check("default contrast 1: the two backgrounds differ strongly (%.2f)" % float((base[0] - base[1]).abs().mean()), float((base[0] - base[1]).abs().mean()) > 0.5)
    S.set_bg_contrast(0.25)
    try:
        low = S.clean(f)
        d1, d0 = float((low[0, :, 0, 0] - low[1, :, 0, 0]).abs().mean()), float((base[0, :, 0, 0] - base[1, :, 0, 0]).abs().mean())
        check("contrast 0.25 shrinks the difference between the backgrounds by 4 (%.3f against %.3f)" % (d1, d0), abs(d1 - d0 / 4) < 1e-5)
        check("the object is untouched by the background contrast (colour of the centre pixel)", bool(torch.allclose(low[0, :, 16, 16], base[0, :, 16, 16], atol=1e-5)))
    finally:
        S.set_bg_contrast(1.0)
    check("resetting the contrast restores the original images", bool((S.clean(f) == base).all()))
    try:
        S.set_bg_contrast(0.0)
        check("contrast 0 is rejected", False)
    except AssertionError:
        check("contrast 0 is rejected", True)


def test_views_images():
    g = torch.Generator().manual_seed(4)
    f = S.state_to_factors(S.sample_states(64, "cpu", g))
    x1, x2, f1, f2 = S.two_views(f, S.CONDITIONS["all_shared"], g)
    check("all_shared: both views show the same factors, the images differ only by jitter and noise", bool((f1 == f2).all()) and 0 < float((x1 - x2).abs().mean()) < 0.1)
    check("views are (B, 3, 32, 32) in [0, 1]", tuple(x1.shape) == (64, 3, 32, 32) and float(x1.min()) >= 0 and float(x1.max()) <= 1)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all synth_data tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
