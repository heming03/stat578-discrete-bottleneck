"""Tests of the pure part of synth_accessibility.py (variance share).   python tests_synth_accessibility.py     (CPU, seconds; the model rebuild needs the server copy)"""
import torch

import synth_accessibility as A
import synth_data as S

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def factors(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, k, (n,), generator=g) for k in S.SIZE_LIST], dim=1)


def test_share():
    n = 6000
    f = factors(n)
    onehot = torch.nn.functional.one_hot(f[:, 4], 4).float()                       # the features ARE the background
    sh = A.variance_share(onehot, f)
    check("features that are the background one-hot: share 1 for the background (%.4f)" % sh["bg"], abs(sh["bg"] - 1.0) < 1e-9)
    check("... and about 0 for the independent factors (largest %.4f)" % max(v for k, v in sh.items() if k != "bg"), max(v for k, v in sh.items() if k != "bg") < 0.01)
    mix = torch.cat([onehot * 3.0, torch.nn.functional.one_hot(f[:, 1], 8).float()], dim=1)      # background amplitude 3, colour amplitude 1: shares in proportion to the squared amplitudes
    sh = A.variance_share(mix, f)
    expected_bg = 9 * 0.75 / (9 * 0.75 + 1 * 0.875)
    check("amplitudes 3 and 1: the background's share is %.3f (expected %.3f)" % (sh["bg"], expected_bg), abs(sh["bg"] - expected_bg) < 0.01)
    noise = torch.randn(n, 50, generator=torch.Generator().manual_seed(1))
    sh = A.variance_share(noise, f)
    check("pure noise: every share below the chance level 0.01 (largest %.4f)" % max(sh.values()), max(sh.values()) < 0.01)
    check("scaling the features changes no share", abs(A.variance_share(5.0 * onehot, f)["bg"] - 1.0) < 1e-9)


if __name__ == "__main__":
    test_share()
    print("all synth_accessibility tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)
