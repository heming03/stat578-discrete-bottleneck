"""Tests of bm_gate.py on fabricated runs (CPU, seconds):  python tests_bm_gate.py

Every world has the 28 runs of the gate.  A run's unused symbols (the ones after the first u0 symbols, in increasing order) have the mean-probability value HI (the 'hi' symbols, as many as the run's
'hi_count', by default its births) or LO (the others); the symbols that are born are the first `births` unused symbols (the last ones in world C).  The cells are chosen so that the median of the unused
symbols is HI where more than half of the unused symbols are hi (epoch 5) and LO elsewhere.
"""
import json
import os
import tempfile

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

import bm_gate as G
import bt_gate as B
import bw_gate as W

SHORT = {"SUPPORTED": "S", "REFUTED": "R", "VOID": "V", "INCOMPLETE": "I"}
V = 128
U0 = {"full": 39, "crop": 23}
BASE = {("full", 5): dict(births=50, hi=-3.0, lo=-8.0), ("crop", 5): dict(births=65, hi=-2.0, lo=-8.0), ("full", 10): dict(births=33, hi=-4.0, lo=-9.0), ("full", 25): dict(births=5, hi=-6.0, lo=-12.0),
        ("crop", 25): dict(births=27, hi=-5.0, lo=-11.0), ("full", 50): dict(births=0, hi=-6.0, lo=-14.0)}
ALL_S = dict(BM0="S", BM1="S", BM2="S", BM3="S", BM4="S", BM5="S")
WORLDS = {
    "A": dict(expect=ALL_S),
    "B": dict(cell={("full", 50): dict(lo=-8.0)}, expect=dict(ALL_S, BM1="R", BM4="R")),                    # the epoch-50 Senders keep more probability than the epoch-25 ones: not decreasing
    "C": dict(reverse_auc=True, expect=dict(ALL_S, BM2="R")),                                                 # the symbols that are born are the least probable ones
    "D": dict(cell={("crop", 25): dict(lo=-13.0)}, expect=dict(ALL_S, BM3="R")),                              # crop-and-flip at epoch 25 below the full Sender
    "E": dict(break_counts="bw_V128_full_p25_s1", by=60, expect=dict(BM0="R", BM1="V", BM2="V", BM3="V", BM4="V", BM5="V")),
    "F": dict(missing="bt_V128_crop_lp_s3", expect=dict(BM0="I", BM1="I", BM2="I", BM3="I", BM4="I", BM5="I")),
    "G": dict(cell={("full", 5): dict(hi=-7.0)}, expect=dict(ALL_S, BM5="R")),                                # the threshold of epoch 10 puts none of the epoch-5 unused symbols above it
    "H": dict(cell={("crop", 5): dict(births=5, hi_count=65), ("crop", 25): dict(births=60, hi_count=27)}, expect=dict(ALL_S, BM4="R")),
    "I": dict(zero_births="bw_V128_full_p10_s2", expect=dict(ALL_S, BM2="I")),
    "K": dict(break_counts="bw_V128_full_p25_s1", by=10, new_symbol=True, expect=ALL_S),                      # 10 images moved to a symbol that was unused: L1 = 20, one symbol more: still passes
}


def args_for(r):
    return dict(r["want"], aug=r["pol"])


def fabricate(root, world):
    w = WORLDS.get(world, {})
    cells = {k: dict(v) for k, v in BASE.items()}
    for k, over in w.get("cell", {}).items():
        cells[k].update(over)
    z_bt, z_bw, z_st = {}, {}, {}
    for r in G.population():
        run, pol, P = r["run"], r["pol"], r["P"]
        s = int(run.rsplit("_s", 1)[1])
        os.makedirs(os.path.join(root, "runs", run), exist_ok=True)
        json.dump(args_for(r), open(os.path.join(root, "runs", run, "args.json"), "w"))
        if run == w.get("missing"):
            continue
        c = cells[(pol, P)]
        u0 = U0[pol] + s % 2
        jit = lambda n: n + (s % 3 if n > 0 else 0)
        b = jit(c["births"])
        hi_n = jit(c.get("hi_count", c["births"]))
        if run == w.get("zero_births"):
            b = hi_n = 0
        used, unused = np.arange(u0), np.arange(u0, V)
        born = unused[len(unused) - b:] if (w.get("reverse_auc") and (pol, P) == ("full", 10)) else unused[:b]
        if b:
            assert not (w.get("reverse_auc") and (pol, P) == ("full", 10)) or hi_n + b <= len(unused)
        sv = np.full(V, -0.05)
        sv[unused] = c["lo"] + 0.01 * s
        sv[unused[:hi_n]] = c["hi"] + 0.01 * s
        codes_p = np.resize(used, 1000).astype(np.int16)
        codes_f = np.resize(np.concatenate([used, born]), 1000).astype(np.int16)
        count = np.bincount(codes_p.astype(int), minlength=V).astype(np.int32)
        if run == w.get("break_counts"):
            by = w["by"]
            donor = int(np.argmax(count))
            target = int(unused[-1]) if w.get("new_symbol") else int(used[0] + 1)
            count[donor] -= by                        # `by` images move from the most frequent symbol to another one: L1 = 2 * by (with new_symbol, to a symbol that was unused: one symbol more)
            count[target] += by
        (z_bt if r["src"] == "bt" else z_bw)["%s:%d" % (run, P)] = codes_p
        (z_bt if r["src"] == "bt" else z_bw)["%s:final" % run] = codes_f
        z_st["%s:%d:count" % (run, P)] = count
        z_st["%s:%d:log10_pmean" % (run, P)] = sv
        z_st["%s:%d:log10_pmax" % (run, P)] = sv + 0.5
        z_st["%s:%d:margin_min" % (run, P)] = np.where(sv < -1, 2.0 + 0.1 * (-sv), 0.0)
    d = os.path.join(root, "runs_core", "stability")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "bt_codes.npz"), **z_bt)
    np.savez_compressed(os.path.join(d, "bw_codes.npz"), **z_bw)
    np.savez_compressed(os.path.join(d, "bm_stats.npz"), **z_st)


def main():
    ok = True
    with tempfile.TemporaryDirectory() as t:
        for world, w in WORLDS.items():
            root = os.path.join(t, world)
            fabricate(root, world)
            v = G.decide(root)
            got = {k: SHORT[v[k]["status"]] for k in G.RULES}
            if got != w["expect"]:
                ok = False
                print("world %s: UNEXPECTED %s\n  expected %s" % (world, got, w["expect"]))
                print(G.report(v))
            else:
                print("world %s: ok  %s" % (world, " ".join("%s=%s" % (k, got[k]) for k in G.RULES)))
            if world == "A":
                text = G.report(v)
                assert "falls by at least two orders of magnitude" in text and "predicts the births" in text, text
                runs = G.load(root)
                rho = spearmanr([r["births"] for r in runs], [r["m"] for r in runs])[0]
                assert abs(rho - v["BM4"]["spearman"]) < 1e-12, (rho, v["BM4"]["spearman"])
                assert v["BM2"]["mean"] == 1.0 and v["BM0"]["largest_l1"] == 0, v["BM2"]
                print("   gate's Spearman equals scipy's (%.4f); AUC 1.0 where the born symbols are the most probable" % rho)
            if world == "C":
                runs = [r for r in G.load(root) if (r["pol"], r["P"]) == ("full", 10)]
                for r in runs:
                    u = mannwhitneyu(r["s"][r["born"]], r["s"][~r["born"]]).statistic / (r["born"].sum() * (~r["born"]).sum())
                    assert abs(u - G.auc(r["s"], r["born"])) < 1e-12 and u < 0.5, (u, G.auc(r["s"], r["born"]))      # born symbols tie with the other unborn lo symbols, below every hi one
                print("   gate's AUC equals the Mann-Whitney U / (n1 n0) of scipy (%.3f here: the born symbols are the least probable ones)" % u)
            if world == "G":
                print("   c* = %.2f, predicted at epoch 5: %s against births %s" % (v["BM5"]["c_star"], v["BM5"]["cells"]["5"]["predicted"], v["BM5"]["cells"]["5"]["births"]))
        # ties and average ranks
        assert list(G.ranks([3, 1, 1, 2])) == [4.0, 1.5, 1.5, 3.0]
        assert G.auc(np.array([1.0, 1.0]), np.array([True, False])) == 0.5
        assert G.auc(np.array([1.0, 2.0]), np.array([True, True])) is None
        assert G.fit_threshold([dict(s=np.array([-1.0, -2.0, -3.0]), births=2)])[0] == -2.55          # minimisers -3.00 ... -2.05 (20 points): the lower median
        root = os.path.join(t, "J")
        fabricate(root, "A")
        path = os.path.join(root, "runs", W.name("full", 10, 1), "args.json")
        a = json.load(open(path))
        a["balance_switch"] = 5
        json.dump(a, open(path, "w"))
        try:
            G.decide(root)
            ok = False
            print("world J: FAILED, wrong arguments accepted")
        except SystemExit as e:
            print("world J: ok  wrong arguments stop the gate (%s)" % str(e)[:80])
    assert ok, "a world did not give the expected verdicts"
    print("all bm_gate tests passed")


if __name__ == "__main__":
    main()
