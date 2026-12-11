"""Tests of bm_export.py (CPU, seconds; needs the Mini-Project 1 modules, so run it on the compute machine):  python tests_bm_export.py"""
import math

import numpy as np
import torch
import bm_export as E


def logsumexp(x, axis, keepdims=False):
    """numpy only (no scipy on the compute machine): the stable form m + log(sum(exp(x - m)))"""
    m = x.max(axis=axis, keepdims=True)
    out = m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def reference(z):
    z = np.asarray(z, np.float64)
    n = z.shape[0]
    logp = z - logsumexp(z, axis=1, keepdims=True)
    return {"count": np.bincount(z.argmax(1), minlength=z.shape[1]), "log10_pmean": (logsumexp(logp, axis=0) - math.log(n)) / math.log(10.0),
            "log10_pmax": logp.max(0) / math.log(10.0), "margin_min": (z.max(1, keepdims=True) - z).min(0)}


def main():
    rng = np.random.default_rng(0)
    for scale, shift in ((1.0, 0.0), (4.0, 0.0), (30.0, 300.0)):
        z = rng.normal(0, scale, size=(500, 128))
        z[:, :60] += shift                                   # 60 symbols far above the rest (probabilities of the others about e^-300 when shift = 300)
        got = E.summarise(torch.from_numpy(z.astype(np.float32)))
        ref = reference(z.astype(np.float32))
        for k in ref:
            tol = 1e-9 if k == "count" else 1e-7
            assert np.allclose(got[k], ref[k], rtol=0, atol=tol), (scale, k, np.abs(got[k] - ref[k]).max())
        assert got["count"].sum() == 500 and got["count"].dtype == np.int32
        assert np.isfinite(got["log10_pmean"]).all() and (got["log10_pmean"] <= 0).all()
        assert (got["margin_min"] >= 0).all()
        print("summarise: scale %.0f, shift %.0f: agrees with a numpy logsumexp (log10 of the smallest mean probability %.1f)" % (scale, shift, got["log10_pmean"].min()))
    # a hand case: two images, three symbols
    z = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 0.0]])
    g = E.summarise(z)
    p = torch.softmax(z.double(), 1).numpy()
    assert list(g["count"]) == [1, 1, 0] and np.allclose(g["log10_pmean"], np.log10(p.mean(0))) and np.allclose(g["log10_pmax"], np.log10(p.max(0)))
    assert np.allclose(g["margin_min"], [0.0, 0.0, 3.0]) or np.allclose(g["margin_min"], [0.0, 0.0, 2.0]), g["margin_min"]
    print("summarise: hand case agrees (margins %s)" % g["margin_min"])
    snaps = E.snapshots()
    assert len(snaps) == 28, len(snaps)
    for run, e in snaps:
        want = "5" if run.startswith("bt_") else run.split("_p")[1].split("_")[0]
        assert e == want and e in ("5", "10", "25", "50"), (run, e)
        assert run.startswith("bt_V128_") and "_lp_" in run or run.startswith("bw_V128_"), run
    assert sum(r.startswith("bt_") for r, _ in snaps) == 10 and sum(e == "10" for _, e in snaps) == 5 and sum(e == "25" for _, e in snaps) == 8
    print("snapshots: 28 (10 late-pulse runs at epoch 5; 18 runs of block BW at their push epoch)")
    print("all bm_export tests passed")


if __name__ == "__main__":
    main()
