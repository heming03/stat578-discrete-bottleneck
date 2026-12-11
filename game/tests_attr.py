"""Unit tests of attr_lib.py (pure torch; no GPU, no torchvision).   python tests_attr.py"""
import torch

import attr_lib as A


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    assert cond, name


def test_rot():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(40, 3, 32, 32, generator=g)
    y = A.balanced_labels(40, 4, g)
    out = A.apply_task("rot4", x, y)
    ok = all(torch.equal(out[i], torch.rot90(x[i], int(y[i]), dims=(1, 2))) for i in range(40))
    check("rot4 applies the rotation named by the label", ok)
    check("rot4 label 0 is the identity", torch.equal(out[y == 0], x[y == 0]))


def test_perm_bright_flip():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(60, 3, 32, 32, generator=g)
    y = A.balanced_labels(60, 6, g)
    out = A.apply_task("perm6", x, y)
    check("perm6 permutes the channels", all(torch.equal(out[i], x[i][list(A.PERMS[int(y[i])])]) for i in range(60)))
    y = A.balanced_labels(60, 3, g)
    out = A.apply_task("bright3", x, y)
    check("bright3 stays in [0, 1]", float(out.min()) >= 0 and float(out.max()) <= 1)
    check("bright3 label 1 is the identity", torch.equal(out[y == 1], x[y == 1]))
    check("bright3 darkens for label 0", float(out[y == 0].mean()) < float(x[y == 0].mean()))
    y = A.balanced_labels(60, 2, g)
    out = A.apply_task("flip2", x, y)
    check("flip2 flips exactly the images labelled 1", torch.equal(out[y == 1], x[y == 1].flip(3)) and torch.equal(out[y == 0], x[y == 0]))


def test_crops():
    g = torch.Generator().manual_seed(2)
    x = torch.rand(60, 3, 32, 32, generator=g)
    y = A.balanced_labels(60, 3, g)
    out = A.apply_task("zoom3", x, y)
    check("zoom3 label 0 is the identity", torch.allclose(out[y == 0], x[y == 0], atol=1e-6))
    check("zoom3 keeps the shape", out.shape == x.shape)
    check("zoom3 changes the image for labels 1 and 2", float((out[y > 0] - x[y > 0]).abs().mean()) > 1e-3)
    y = A.balanced_labels(60, 4, g)
    out = A.apply_task("quad4", x, y)
    check("quad4 keeps the shape", out.shape == x.shape)
    # the top-left crop is the resized top-left 18 x 18 patch: its mean must be close to that patch's mean
    i = int((y == 0).nonzero()[0])
    check("quad4 label 0 comes from the top-left corner", abs(float(out[i].mean()) - float(x[i, :, :18, :18].mean())) < 0.02)
    i = int((y == 3).nonzero()[0])
    check("quad4 label 3 comes from the bottom-right corner", abs(float(out[i].mean()) - float(x[i, :, -18:, -18:].mean())) < 0.02)


def test_labels():
    g = torch.Generator().manual_seed(3)
    y = A.balanced_labels(1000, 6, g)
    counts = torch.bincount(y, minlength=6)
    check("balanced_labels: counts differ by at most one", int(counts.max() - counts.min()) <= 1)
    labels = torch.arange(1000) % 10
    idx = A.subsample_per_class(labels, 7, 10, seed=0)
    check("subsample_per_class: 7 per class", torch.bincount(labels[idx], minlength=10).tolist() == [7] * 10)
    check("subsample_per_class is reproducible", torch.equal(idx, A.subsample_per_class(labels, 7, 10, seed=0)))


def test_nc1():
    g = torch.Generator().manual_seed(4)
    labels = torch.arange(500) % 5
    centres = torch.randn(5, 16, generator=g) * 5
    collapsed = centres[labels]
    noise = torch.randn(500, 16, generator=g)
    check("nc1 of class-collapsed features is ~0", A.nc1(collapsed, labels, 5) < 1e-6)
    low, high = A.nc1(collapsed + 1.0 * noise, labels, 5), A.nc1(collapsed + 5.0 * noise, labels, 5)
    check("nc1 grows with the within-class scatter", 0 < low < high)
    # with isotropic noise sigma^2 and class-mean scatter of rank C-1 and eigenvalue ~ lam, nc1 ~ sigma^2 (C-1) / (lam C)
    check("nc1 of features unrelated to the labels is larger still", A.nc1(torch.randn(500, 16, generator=g), labels, 5) > high)


def test_geometry():
    g = torch.Generator().manual_seed(5)
    a = torch.randn(300, 32, generator=g)
    al, un = A.alignment_uniformity(a, a)
    check("alignment of identical views is 0", abs(al) < 1e-9)
    spread = A.alignment_uniformity(a, a + 0.1 * torch.randn(300, 32, generator=g))[1]
    collapsed = A.alignment_uniformity(torch.ones(300, 32) + 1e-3 * torch.randn(300, 32, generator=g), a)[1]
    check("uniformity is lower for spread-out features than for nearly collapsed ones", spread < collapsed)
    r = A.reid(a, a)
    check("reid of identical views is 1", r[1] == 1.0 and r[5] == 1.0)
    r = A.reid(a, torch.randn(300, 32, generator=g))
    check("reid of unrelated views is near chance", r[1] < 0.05 and r[5] < 0.1)
    r = A.reid(a, a + 0.3 * torch.randn(300, 32, generator=g))
    check("reid of noisy partners is high but not perfect", 0.5 < r[1] <= 1.0)
    # a constant representation carries no identity: it must score chance (1/N, 5/N), not 1.0 (the old strict rule scored 1.0)
    const = torch.ones(300, 32)
    r, r_old = A.reid(const, const), A.reid(const, const, strict=True)
    check("reid of a constant representation is chance", abs(r[1] - 1 / 300) < 1e-6 and abs(r[5] - 5 / 300) < 1e-6)
    check("the old strict rule scored a constant representation 1.0 (why it was replaced)", r_old[1] == 1.0)
    # two distinct feature values only (heavy ties): the partner is found by chance within the tie group
    two = torch.cat([torch.ones(150, 32), -torch.ones(150, 32)])
    r = A.reid(two, two)
    check("reid with two distinct feature values is 1/150 (the tie group), not 1.0", abs(r[1] - 1 / 150) < 1e-6)
    # a gallery row duplicated: the two identical rows split the first place
    b = torch.randn(200, 32, generator=g)
    b2 = b.clone()
    b2[1] = b2[0]
    r = A.reid(b, b2)
    check("a duplicated gallery row splits the first place between the tied rows (query 0 scores 1/2, query 1 has lost its partner)", 0.992 <= r[1] <= 0.9951)
    # identical views of non-degenerate features still score 1.0, the strict and the tie-aware rule agree there
    check("tie-aware and strict rules agree when there are no ties", A.reid(a, a + 0.3 * torch.randn(300, 32, generator=g))[1] > 0 and A.reid(a, a, strict=True)[1] == A.reid(a, a)[1] == 1.0)


def test_corruptions_and_words():
    g = torch.Generator().manual_seed(6)
    x = torch.rand(50, 3, 32, 32, generator=g)
    for c in A.CORRUPTIONS:
        out = A.corrupt(c, x)
        check("corruption %s keeps shape and range" % c, out.shape == x.shape and float(out.min()) >= 0 and float(out.max()) <= 1 + 1e-6)
    check("gray has equal channels", torch.allclose(A.corrupt("gray", x)[:, 0], A.corrupt("gray", x)[:, 2]))
    check("blur lowers the variance", float(A.corrupt("blur", x).var()) < float(x.var()))
    attrs = A.pixel_attributes(x, bins=5)
    check("pixel_attributes: nine attributes with balanced bins", len(attrs) == 9 and all(torch.bincount(v[0], minlength=5).tolist() == [10] * 5 for v in attrs.values()))
    word = torch.arange(2000) % 8
    attr = word % 4                                       # determined by the word
    check("mi_bits of a determined attribute is log2 of its bins", abs(A.mi_bits(word, attr, 8, 4) - 2.0) < 1e-6)
    rnd = torch.randint(0, 4, (2000,), generator=g)
    check("excess MI of an unrelated attribute is near 0", abs(A.excess_mi_bits(word, rnd, 8, 4)) < 0.02)
    check("excess MI of a determined attribute is near 2 bits", abs(A.excess_mi_bits(word, attr, 8, 4) - 2.0) < 0.05)
    k, po = A.kappa(word, word, 8)
    check("kappa of identical labelings is 1", abs(k - 1.0) < 1e-9 and po == 1.0)
    k, _ = A.kappa(word, torch.randint(0, 8, (2000,), generator=g), 8)
    check("kappa of unrelated labelings is near 0", abs(k) < 0.08)
    check("ari of identical partitions is 1 and is invariant to relabelling", abs(A.ari(word, word, 8, 8) - 1.0) < 1e-9 and abs(A.ari(word, (word * 3 + 1) % 8, 8, 8) - 1.0) < 1e-9)
    check("ari of unrelated partitions is near 0", abs(A.ari(word, torch.randint(0, 8, (2000,), generator=g), 8, 8)) < 0.02)
    f = torch.randn(300, 20, generator=g)
    check("linear CKA of a matrix with itself is 1 and with a rotation of itself is 1", abs(A.linear_cka(f, f) - 1) < 1e-9 and abs(A.linear_cka(f, f @ torch.linalg.qr(torch.randn(20, 20, generator=g))[0]) - 1) < 1e-6)
    check("linear CKA of unrelated matrices is small", A.linear_cka(f, torch.randn(300, 20, generator=g)) < 0.2)


if __name__ == "__main__":
    for t in (test_rot, test_perm_bright_flip, test_crops, test_labels, test_nc1, test_geometry, test_corruptions_and_words):
        t()
    print("all attr_lib tests passed")
