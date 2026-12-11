"""Tests of tv_gate.py on fabricated worlds (CPU, a minute):  python tests_tv_gate.py

World A (tie flipping, frozen vocabulary): every image keeps its pair of leading symbols, the winner switches more often for the more nearly tied images; no new symbol late: every rule supported.
World B (reorganisation, new symbols): both leading symbols are drawn anew at each snapshot; one OPT run and five synthetic base runs gain symbols late: T2, T3, T4, V1 and V2 refuted, T0 and T1 supported.
World C: one run's recomputed symbols differ from the audit's on 5% of the images: T0 refuted and T1-T4 void.
World D: world A with large gaps in one arm: T1 refuted, nothing else changes.
World E: world A with three synthetic runs gaining one symbol: V2 still supported (32 of 35 runs without a new symbol).
World F: missing inputs give INCOMPLETE, and an all-INCOMPLETE verdict does not overwrite a complete one.
"""
import json
import os
import shutil
import tempfile

import numpy as np

import tv_gate as G

N = 2000
EPOCHS = ("25", "26", "50", "51", "99", "final")


def fabricate(root, world):
    rng = np.random.default_rng(7)
    st = os.path.join(root, "runs_core", "stability")
    os.makedirs(st, exist_ok=True)
    ties, ref = {}, {}
    for arm, seeds in G.LG_ARMS.items():
        for s in seeds:
            run = G.lg_run(arm, s)
            p = rng.integers(0, 128, N)
            q = (p + 1 + rng.integers(0, 127, N)) % 128
            win = np.zeros(N, bool)                                   # False: p wins
            prev_gap = None
            for e in EPOCHS:
                gap = np.abs(rng.normal(0, 2e-4, N)).astype(np.float32) + 1e-6
                if world == "D" and arm == "CC":
                    gap = (gap + 1.0).astype(np.float32)
                if world == "B":
                    p = rng.integers(0, 128, N)
                    q = (p + 1 + rng.integers(0, 127, N)) % 128
                    top1, top2 = p, q
                else:
                    if prev_gap is not None:
                        prob = np.where(prev_gap < np.median(prev_gap), 0.6, 0.2)
                        win = np.where(rng.random(N) < prob, ~win, win)
                    top1, top2 = np.where(win, q, p), np.where(win, p, q)
                prev_gap = gap
                ties["%s:%s:top1" % (run, e)] = top1.astype(np.int16)
                ties["%s:%s:top2" % (run, e)] = top2.astype(np.int16)
                ties["%s:%s:gap" % (run, e)] = gap
                ties["%s:%s:spread" % (run, e)] = np.full(N, 9.5, np.float32)
                if e in G.T0_EPOCHS:
                    r = top1.copy()
                    if world == "C" and run == G.lg_run("FF", 1) and e == "50":
                        r[: N // 20] = (r[: N // 20] + 1) % 128
                    ref["%s:%s" % (run, e)] = r.astype(np.int16)
            for a, b in G.PAIRS:
                for k in ("soft", "self_a", "self_b"):
                    ties["%s:%s-%s:%s" % (run, a, b, k)] = np.full(N, 0.45, np.float32)
    np.savez_compressed(os.path.join(st, "tv_ties.npz"), **ties)
    np.savez_compressed(os.path.join(st, "lg_codes.npz"), **ref)
    vocab = np.arange(30)
    opt = {}
    for i, r in enumerate(G.OPT_RUNS):
        for e in ("20", "50", "100", "final"):
            c = np.concatenate([vocab, rng.choice(vocab, N - 30)])
            if world == "B" and i == 2 and e == "100":
                c = c.copy()
                c[-1] = 99
            opt["%s:%s" % (r, e)] = c.astype(np.int16)
    np.savez_compressed(os.path.join(st, "tv_opt_codes.npz"), **opt)
    gain = {"B": set(G.SYN_BASE[:5]), "E": set(G.SYN_BASE[:3])}.get(world, set())
    for n in G.SYN_BASE + G.SYN_FILLED[:6]:
        d = os.path.join(root, "runs_synth", n)
        os.makedirs(d, exist_ok=True)
        dyn = {"s%d" % t: np.concatenate([vocab, rng.choice(vocab, N - 30)]).astype(np.int16) for t in (100, 300, 1000, 2500)}
        dyn["s100"] = dyn["s100"] % 25                                 # fewer symbols early: gains before step 1,000 do not count
        end = np.concatenate([vocab, rng.choice(vocab, N - 30)])
        if n in gain:
            end = end.copy()
            end[-1] = 90
        np.savez_compressed(os.path.join(d, "codes_dyn.npz"), **dyn)
        np.save(os.path.join(d, "codes.npy"), end.astype(np.int16))


def statuses(v):
    return {k: v[k]["status"] for k in G.rules()}


def main():
    all_ok = {k: "SUPPORTED" for k in G.rules()}
    want = {"A": all_ok, "B": dict(all_ok, T2="REFUTED", T3="REFUTED", T4="REFUTED", V1="REFUTED", V2="REFUTED"),
            "C": dict(all_ok, T0="REFUTED", T1="VOID", T2="VOID", T3="VOID", T4="VOID"), "D": dict(all_ok, T1="REFUTED"), "E": all_ok}
    with tempfile.TemporaryDirectory() as t:
        for w, exp in want.items():
            root = os.path.join(t, w)
            fabricate(root, w)
            v = G.decide(root)
            assert statuses(v) == exp, (w, statuses(v), {k: v[k] for k in G.rules()})
            text = G.report(v)
            assert "May claim" in text and "T-D" in text and "V-D" in text
            print("world %s: ok (%s)" % (w, ", ".join("%s %s" % (k, s) for k, s in statuses(v).items() if s != "SUPPORTED") or "all supported"))
        a = os.path.join(t, "A")
        va = G.decide(a)
        assert abs(va["T2"]["runner_up_share"]["FFr"] - 1.0) < 1e-12 and va["TV-D"]["vocabulary"]["synth_base"][G.SYN_BASE[0]]["100"]["new"] > 0
        G.L.write_verdict(a, "tv_verdict.json", va, G.rules())
        shutil.rmtree(os.path.join(a, "runs_synth"))
        os.remove(os.path.join(a, "runs_core", "stability", "tv_ties.npz"))
        os.remove(os.path.join(a, "runs_core", "stability", "tv_opt_codes.npz"))
        v = G.decide(a)
        assert set(statuses(v).values()) == {"INCOMPLETE"}, statuses(v)
        G.L.write_verdict(a, "tv_verdict.json", v, G.rules())
        assert json.load(open(os.path.join(a, "runs_core", "tv_verdict.json")))["T2"]["status"] == "SUPPORTED"
        print("world F: missing inputs: ok")
    print("all TV gate tests passed")


if __name__ == "__main__":
    main()
