"""Tests of the planted tag (tagdata.py), pure torch.   python tests_tag.py
What must hold for the controlled experiment of block F to mean what it says: the code is written after the augmentation (exact +-2 blocks, only
in the corner), both views carry the same code when shared and independent codes when not, the code is a deterministic function of
(seed, split, index) and independent of the label, nothing changes when no tag is set."""
import torch

import tagdata as T


class Fake(torch.utils.data.Dataset):
    """((view1, view2), label) items with wild pixel values, so that a leaking planted block would show."""

    def __init__(self, n=2000, pair=True, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 2, 3, 32, 32, generator=g) * 5
        self.y = torch.randint(0, 10, (n,), generator=g)
        self.pair = pair

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return ((self.x[i, 0], self.x[i, 1]) if self.pair else self.x[i, 0]), int(self.y[i])


def test_plant_and_read_roundtrip_and_touch_only_the_corner():
    for bits in (1, 2, 4, 6, 8):
        x = torch.randn(3, 32, 32) * 5
        for tag in range(min(2 ** bits, 64)):
            y = T.plant(x, tag, bits)
            assert T.read(y, bits) == tag
            diff = (y != x).any(0)
            assert not diff[2:, :].any() and not diff[:, 2 * bits:].any()           # rows 0-1, columns < 2 * bits only
            assert set(y[:, 0:2, 0:2 * bits].unique().tolist()) <= {-T.LEVEL, T.LEVEL}
        assert (T.plant(x, 0, bits)[:, 2:, :] == x[:, 2:, :]).all()
    x = torch.randn(3, 32, 32)
    T.plant(x, 5, 4)
    assert not torch.equal(x, T.plant(x, 5, 4)) and (x == x).all()                    # plant works on a copy


def test_shared_code_is_the_same_in_both_views_and_unshared_is_independent():
    base = Fake()
    T.set_tag(4, 0, True)
    ds = T.wrap(base, 0, pair=True)
    for i in range(0, 2000, 37):
        (a, b), y = ds[i]
        assert T.read(a, 4) == T.read(b, 4) == int(ds.t1[i])
        assert y == int(base.y[i])
    T.set_tag(4, 0, False)
    ds = T.wrap(base, 0, pair=True)
    same = sum(T.read(ds[i][0][0], 4) == T.read(ds[i][0][1], 4) for i in range(400)) / 400
    assert same < 0.2, same                                                          # about 1/16 by chance
    assert [T.read(ds[i][0][0], 4) for i in range(5)] == ds.t1[:5].tolist()
    assert [T.read(ds[i][0][1], 4) for i in range(5)] == ds.t2[:5].tolist()
    T.set_tag(0)


def test_codes_are_deterministic_uniform_and_independent_of_the_label():
    T.set_tag(4, 7, True)
    a, b = T.tag_values(20000, 0), T.tag_values(20000, 0)
    assert torch.equal(a, b)
    assert not torch.equal(a, T.tag_values(20000, 1))                                # another split
    T.set_tag(4, 8, True)
    assert not torch.equal(a, T.tag_values(20000, 0))                                # another seed
    T.set_tag(4, 7, True)
    assert 0 <= int(a.min()) and int(a.max()) < 16 and a.numel() == 20000
    counts = torch.bincount(a, minlength=16).double()
    assert ((counts - 20000 / 16).abs() < 5 * (20000 / 16 * 15 / 16) ** 0.5).all()  # uniform within 5 sigma
    g = torch.Generator().manual_seed(1)
    y = torch.randint(0, 10, (20000,), generator=g)                                  # labels the codes know nothing about
    joint = torch.bincount(a * 10 + y, minlength=160).view(16, 10).double()
    exp = joint.sum(1, keepdim=True) * joint.sum(0, keepdim=True) / joint.sum()
    chi2, df = float(((joint - exp) ** 2 / exp).sum()), 15 * 9
    assert chi2 < df + 6 * (2 * df) ** 0.5, (chi2, df)                               # independence (a 6-sigma bound on chi-square)
    T.set_tag(0)


def test_nothing_changes_when_no_tag_is_set_and_wrapped_sets_work_in_a_loader():
    T.set_tag(0)
    base = Fake(50)
    assert T.wrap(base, 0, pair=True) is base                                        # the default: the very same object
    T.set_tag(3, 0, True)
    ds = T.wrap(Fake(64), 0, pair=True)
    assert isinstance(ds, T.Tagged) and len(ds) == 64
    (a, b), y = next(iter(torch.utils.data.DataLoader(ds, batch_size=8, num_workers=0)))
    assert a.shape == (8, 3, 32, 32) and b.shape == (8, 3, 32, 32) and y.shape == (8,)
    assert all(T.read(a[i], 3) == T.read(b[i], 3) for i in range(8))
    single = T.wrap(Fake(10, pair=False), 1, pair=False)
    x, y = single[3]
    assert x.shape == (3, 32, 32) and T.read(x, 3) == int(single.t1[3])
    T.set_tag(0)


def test_planting_happens_after_the_augmentation():
    # the planted block is exactly +-LEVEL whatever the underlying (augmented) pixels are, so no augmentation can blur or flip the code
    T.set_tag(8, 0, True)
    ds = T.wrap(Fake(30), 0, pair=True)
    for i in range(30):
        (a, b), _ = ds[i]
        for v in (a, b):
            assert set(v[:, 0:2, 0:16].unique().tolist()) <= {-T.LEVEL, T.LEVEL}
    T.set_tag(0)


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
    print("all tag tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
