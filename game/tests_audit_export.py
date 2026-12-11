"""Tests of audit_export.py (CPU, seconds; needs the Mini-Project 1 modules, so run it on the compute machine):  python tests_audit_export.py"""
import numpy as np
import torch

import audit_export as A


def reference(msg, z, perms, tau):
    """numpy, float64: mean over the candidate sets of the cross-entropy of scores / tau (log-sum-exp by hand) and the accuracy"""
    ce, hits, sets = [], 0, 0
    for p in perms:
        for idx in p.reshape(-1, 128):
            s = (msg[idx].astype(np.float64) @ z[idx].astype(np.float64).T) / tau
            m = s.max(1, keepdims=True)
            lse = (m + np.log(np.exp(s - m).sum(1, keepdims=True)))[:, 0]
            ce.append(float((lse - np.diag(s)).mean()))
            hits += int((s.argmax(1) == np.arange(128)).sum())
            sets += 1
    return float(np.mean(ce)), hits / (sets * 128)


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def main():
    rng = np.random.default_rng(0)
    n, d = 1000, 128
    z = unit(rng.normal(size=(n, d)))
    for noise in (3.0, 0.5, 0.05):                     # from nearly unrelated to well aligned messages
        msg = unit(z + noise * rng.normal(size=(n, d)))
        perms = torch.stack([torch.randperm(n, generator=torch.Generator().manual_seed(s))[:7 * 128] for s in range(3)])
        got = A.game_numbers(torch.from_numpy(msg.astype(np.float32)), torch.from_numpy(z.astype(np.float32)), perms, 0.1)
        ref = reference(msg.astype(np.float32), z.astype(np.float32), perms.numpy(), 0.1)
        assert abs(got[0] - ref[0]) < 1e-4 and abs(got[1] - ref[1]) < 1e-9, (noise, got, ref)
        print("game_numbers: noise %.2f: CE %.4f (numpy %.4f), accuracy %.4f; InfoNCE bound %.3f bits" % (noise, got[0], ref[0], got[1], np.log2(128) - got[0] / np.log(2)))
    ra = A.runs()
    assert len(ra) == 48 and len(set(ra)) == 48, len(ra)
    assert sum(r.startswith("bw_") for r in ra) == 18 and sum(r.startswith("cb_") for r in ra) == 20 and sum("V128_s" in r and not r.startswith(("cb_", "bw_")) for r in ra) == 10
    print("runs: 48 (10 recipe, 20 block CB, 18 block BW)")
    print("all audit_export tests passed")


if __name__ == "__main__":
    main()
