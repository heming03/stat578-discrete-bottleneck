"""Tests of backbone_probes.py on synthetic features.   python tests_backbone_probes.py   (server CPU)"""
import math

import torch

import backbone_probes as B


def planted(n=12000, k=5, noise=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, k, (n,), generator=g)
    f = torch.nn.functional.one_hot(y, 16).float()[:, :16] + noise * torch.randn(n, 16, generator=g)
    return f, y


def test_bins_cut_the_test_values_at_the_training_quantiles():
    g = torch.Generator().manual_seed(0)
    tr, te = torch.randn(10000, generator=g), torch.randn(10000, generator=g)
    l_tr, l_te = B.bin_labels(tr, te)
    assert torch.bincount(l_tr, minlength=5).tolist() == [2000] * 5                     # equal frequency on the training values
    freq = torch.bincount(l_te, minlength=5).double() / 10000
    assert ((freq - 0.2).abs() < 0.02).all()                                              # nearly equal on the test values
    assert l_te.min() >= 0 and l_te.max() <= 4


def test_a_perfect_feature_gives_about_log2_k_bits_and_noise_gives_about_zero():
    f, y = planted()                                                                    # 11,000 training features (5,000 held out for the weight decay), 1,000 test
    acc, bits, _ = B.probe(f[:11000], y[:11000], f[11000:], y[11000:], 5)
    assert acc > 0.99 and abs(bits - math.log2(5)) < 0.15, (acc, bits)
    g = torch.Generator().manual_seed(3)
    noise = torch.randn(12000, 16, generator=g)
    acc, bits, _ = B.probe(noise[:11000], y[:11000], noise[11000:], y[11000:], 5)
    assert abs(acc - 0.2) < 0.06 and -0.25 < bits < 0.15, (acc, bits)                   # chance; the information is about zero (it may be slightly negative)


def test_confusion_rows_sum_to_the_class_counts_and_the_diagonal_is_the_accuracy():
    f, y = planted(12000, 5, 0.5, 1)
    acc, _, logits = B.probe(f[:11000], y[:11000], f[11000:], y[11000:], 5)
    conf = B.confusion(logits, y[11000:], classes=5)
    assert conf.sum().item() == 1000, conf.sum().item()
    assert conf.sum(1).tolist() == torch.bincount(y[11000:], minlength=5).tolist(), (conf.sum(1).tolist(), torch.bincount(y[11000:], minlength=5).tolist())
    assert abs(conf.diag().sum().item() / 1000 - acc) < 1e-5, (conf.diag().sum().item() / 1000, acc)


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
    print("all backbone-probe tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
