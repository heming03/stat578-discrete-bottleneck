"""End-to-end test of the LG hook of recompute_headlines.py (CPU, a minute):  python audit/tests_recompute_lg.py

A fabricated world with REAL codes: the pipeline side computes the audit's values with the project's own functions (stability_lib.ari, attr_lib.quantile_bins / excess_mi_bits) and lg_gate judges them; the
hook then recomputes ARI, binning and information with its own code and must agree line by line; a tampered verdict must be reported.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "game"))
import attr_lib as A                 # noqa: E402
import lg_gate as G                  # noqa: E402
import stability_lib as SL           # noqa: E402
import tests_lg_gate as T            # noqa: E402

N = 3000


def codes_for(rng, k, sat, strength, base=None, keep=0.0):
    """k symbols; a share `strength` of the images take a symbol set by their saturation bin, the others a random one; a share `keep` keep the symbol of `base`"""
    ranks = np.argsort(np.argsort(sat, kind="stable"), kind="stable")
    lab = ranks * 5 // len(sat)
    c = rng.integers(0, k, len(sat))
    sel = rng.random(len(sat)) < strength
    c[sel] = (lab[sel] * (k // 5) + rng.integers(0, max(k // 5, 1), sel.sum())) % k
    if base is not None:
        same = rng.random(len(sat)) < keep
        c[same] = base[same] % k
    return c.astype(np.int16)


def build(root):
    rng = np.random.default_rng(0)
    sat = rng.random(N)
    lab = A.quantile_bins(torch.as_tensor(sat), 5)
    T.fabricate(root)
    arrays = {"saturation": sat}
    strength = {"FFr": (0.1, 0.1), "CCr": (0.6, 0.6), "FCr": (0.1, 0.65), "CFr": (0.6, 0.15), "FF": (0.1, 0.1), "CC": (0.6, 0.6), "full_b0.3": (0.1, 0.1)}
    for arm, seeds in [(a, G.SEEDS_C) for a in G.CURR] + [(a, G.SEEDS_K) for a in G.CONST]:
        k = 128 if arm == "full_b0.3" else (40 if arm in ("FFr", "FCr", "FF") else 22)
        for s in seeds:
            run = G.name(arm, s)
            c25 = codes_for(rng, k, sat, strength[arm][0])
            c26 = codes_for(rng, k, sat, strength[arm][0], base=c25, keep=0.5 if arm == "CCr" else 0.2)
            c50 = codes_for(rng, k, sat, strength[arm][0])
            cf = codes_for(rng, k, sat, strength[arm][1], base=c50, keep=0.1)
            arrays.update({"%s:25" % run: c25, "%s:26" % run: c26, "%s:50" % run: c50, "%s:final" % run: cf})
            p = os.path.join(root, "runs_core", "stability", run + ".json")
            d = json.load(open(p))
            for e, c in (("50", c50), ("final", cf)):
                w, kk = SL.relabel(c)
                d["per_checkpoint"][e]["used"] = int(len(np.unique(c)))
                d["per_checkpoint"][e]["excess_mi_bits"]["saturation"] = A.excess_mi_bits(torch.as_tensor(w), lab.long(), kk, 5, n_perm=20, seed=0)
            json.dump(d, open(p, "w"))
            json.dump({"25-26": {"ari": SL.ari(c25, c26)}, "50-final": {"ari": SL.ari(c50, cf)}}, open(os.path.join(root, "runs_core", "stability", "lg_pairs_%s.json" % run), "w"))
    np.savez_compressed(os.path.join(root, "runs_core", "stability", "lg_codes.npz"), **arrays)
    v = G.decide(root)
    G.write_verdict(root, v)
    return v


def recompute(root):
    r = subprocess.run([sys.executable, os.path.join(HERE, "recompute_headlines.py"), "--game-dir", root, "--out", os.path.join(root, "recomputation.txt")], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))
    return r.returncode, [l for l in r.stdout.split("\n") if "LG" in l], r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as root:
        v = build(root)
        print("fabricated verdicts:", {k: v[k]["status"] for k in G.RULES})
        code, lg, out = recompute(root)
        oks, bads, skips = [l for l in lg if l.startswith("OK")], [l for l in lg if l.startswith("MISMATCH")], [l for l in lg if l.startswith("SKIP")]
        print("LG lines: %d OK, %d MISMATCH, %d SKIP; exit %d" % (len(oks), len(bads), len(skips), code))
        if code != 0 or bads or skips:
            print("\n".join(bads + skips) or out[-3000:])
            raise SystemExit(1)
        statuses = [l for l in oks if "status re-derived" in l]
        assert len(statuses) == 8, statuses
        path = os.path.join(root, "runs_core", "lg_verdict.json")
        t = json.load(open(path))
        t["LG1"]["mean"] += 0.01
        t["LG5"]["status"] = "REFUTED" if t["LG5"]["status"] == "SUPPORTED" else "SUPPORTED"
        json.dump(t, open(path, "w"))
        code, lg, out = recompute(root)
        bads = [l for l in lg if l.startswith("MISMATCH")]
        print("tampered verdict: exit %d, %d mismatching lines" % (code, len(bads)))
        assert code == 1 and len(bads) == 2, bads
    print("LG recompute hook: all tests passed")


if __name__ == "__main__":
    main()
