"""Tests of xu_gate.py on fabricated worlds (CPU, about a minute):  python tests_xu_gate.py

Every world fabricates xu_raw.npz (20 runs of block BT) and xt_raw.npz (the reference runs FF, CC and full_b0.3) with 1,280 images.  An arm is given the share p25 of images whose epoch-25 symbol is the end symbol (the others
get an unrelated symbol), so that its literal intelligibility is about p25; the translated play of such a run is then far above that of a stranger's code, whose symbols are independent."""
import os
import tempfile
import zlib

import numpy as np

import tests_xt_gate as TX
import xu_gate as G

N, KUSED, NOISE = 1280, 40, 0.3
SHORT = {"SUPPORTED": "S", "REFUTED": "R", "VOID": "V", "INCOMPLETE": "I"}
BASE = dict(FF=0.35, CC=0.0, B03=0.55, EP_full=0.6, EP_crop=0.25, LP_full=0.55, LP_crop=0.1)
WORLDS = {
    "A": dict(p=BASE, expect=dict(XU0="S", XU1="S", XU2="S", XU3="S", XU4="S", XU5="S")),
    "B": dict(p=dict(BASE, EP_full=0.35, EP_crop=0.0, LP_full=0.35, B03=0.35), expect=dict(XU0="S", XU1="R", XU2="R", XU3="R", XU4="S", XU5="S")),
    "C": dict(p=dict(BASE, EP_full=0.0), expect=dict(XU0="S", XU1="R", XU2="S", XU3="S", XU4="R", XU5="R")),
    "D": dict(p=BASE, special="pipeline", expect=dict(XU0="R", XU1="V", XU2="V", XU3="V", XU4="V", XU5="V")),
    "E": dict(p=BASE, special="missing", expect=dict(XU0="I", XU1="I", XU2="I", XU3="I", XU4="I", XU5="I")),
}


def make_run(rng, p25, p50):
    E = TX.unit(rng.standard_normal((128, 128)), 0)
    used = rng.permutation(128)[:KUSED]
    cf = rng.choice(used, N)

    def related(p):
        c = cf.copy()
        other = rng.random(N) >= p
        c[other] = rng.choice(used, other.sum())
        return c

    zf = TX.unit(E[:, cf].T + NOISE * rng.standard_normal((N, 128)) / np.sqrt(128), 1)
    return {"codes:25": related(p25), "codes:50": related(p50), "codes:final": cf, "z:final": zf, "E:final": E}


def fabricate(root, world):
    w = WORLDS[world]
    st = os.path.join(root, "runs_core", "stability")
    os.makedirs(st, exist_ok=True)
    gen = np.random.default_rng(zlib.crc32(("xuperm" + world).encode()))
    perms = np.stack([gen.permutation(N) for _ in range(3)]).astype(np.int32)
    bt, xt = {"perms": perms}, {"perms": perms}
    for arm, rs in G.arm_runs().items():
        for run, kind in rs:
            rng = np.random.default_rng(zlib.crc32(repr((world, run)).encode()))
            d = make_run(rng, w["p"][arm], min(0.9, w["p"][arm] + 0.2))
            tgt = bt if kind == "bt" else xt
            for e in ("25", "50", "final"):
                tgt["%s:codes:%s" % (run, e)] = d["codes:%s" % e].astype(np.int16)
            tgt["%s:z:final" % run] = d["z:final"].astype(np.float16)
            tgt["%s:E:final" % run] = d["E:final"].astype(np.float32)
            if kind == "bt":
                zz = TX.unit(d["z:final"].astype(np.float16).astype(np.float64), 1)
                bt["%s:metrics_acc:final" % run] = np.float64(TX.loop_accuracy(d["codes:final"], d["E:final"].astype(np.float32).astype(np.float64), zz, perms))
    if w.get("special") == "pipeline":
        bt["bt_V128_crop_lp_s2:metrics_acc:final"] = bt["bt_V128_crop_lp_s2:metrics_acc:final"] + 0.01
    if w.get("special") == "missing":
        del bt["bt_V128_full_ep_s1:z:final"]
    np.savez_compressed(os.path.join(st, "xu_raw.npz"), **bt)
    np.savez_compressed(os.path.join(st, "xt_raw.npz"), **xt)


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
                m = v["XU-D"]["arms"]
                assert abs(m["EP_full"]["kappa_25"] - 0.6) < 0.08 and abs(m["FF"]["kappa_25"] - 0.35) < 0.08 and abs(m["CC"]["kappa_25"]) < 0.06, {a: round(x["kappa_25"], 3) for a, x in m.items()}
                assert "keeps more of the names" in G.report(v)
    assert ok, "a world did not give the expected verdicts"
    print("all xu_gate tests passed")


if __name__ == "__main__":
    main()
