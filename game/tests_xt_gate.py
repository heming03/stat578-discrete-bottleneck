"""Tests of xt_gate.py on fabricated worlds (CPU, about a minute):  python tests_xt_gate.py

Every world fabricates xt_raw.npz for the 29 runs with 1,280 images: a listener's image representations lie near the embedding of the symbol its own speaker sends, so that the within-time game works.
Between snapshots the speaker changes words in a chosen way: to a synonym (a second symbol with the same embedding), to an unrelated symbol, or by renaming the whole vocabulary.  The audit accuracy is computed
here with a plain loop that does not use the gate's functions."""
import os
import tempfile
import zlib

import numpy as np

import xt_gate as G

N, KUSED, NOISE = 1280, 40, 0.3
WORLDS = {
    # churn 25 -> 26, share changed 99 -> final, final vs epoch 25, strangers, special
    "A": dict(churn="partial", last=0.05, far="renamed", strangers="independent", expect=dict(XT0="SUPPORTED", XT1="SUPPORTED", XT2="SUPPORTED", XT3="SUPPORTED", XT4="SUPPORTED", XT5="SUPPORTED")),
    "B": dict(churn="synonym", last=0.30, far="same", strangers="independent", expect=dict(XT0="SUPPORTED", XT1="SUPPORTED", XT2="REFUTED", XT3="REFUTED", XT4="REFUTED", XT5="SUPPORTED")),
    "C": dict(churn="meaningless", last=0.05, far="renamed", strangers="identical", expect=dict(XT0="SUPPORTED", XT1="REFUTED", XT2="SUPPORTED", XT3="SUPPORTED", XT4="SUPPORTED", XT5="REFUTED")),
    "D": dict(churn="partial", last=0.05, far="renamed", strangers="independent", special="pipeline", expect=dict(XT0="REFUTED", XT1="VOID", XT2="VOID", XT3="VOID", XT4="VOID", XT5="VOID")),
    "E": dict(churn="partial", last=0.05, far="renamed", strangers="independent", special="missing", expect=dict(XT0="INCOMPLETE", XT1="INCOMPLETE", XT2="INCOMPLETE", XT3="INCOMPLETE", XT4="INCOMPLETE", XT5="INCOMPLETE")),
    "F": dict(churn="partial", last=0.05, far="renamed", strangers="independent", special="one arm synonyms", expect=dict(XT0="SUPPORTED", XT1="SUPPORTED", XT2="REFUTED", XT3="SUPPORTED", XT4="SUPPORTED", XT5="SUPPORTED")),
}


def unit(x, axis):
    return x / np.linalg.norm(x, axis=axis, keepdims=True)


def make_run(rng, churn, last, far):
    E = unit(rng.standard_normal((128, 128)), 0)
    perm = rng.permutation(128)
    used, spare = perm[:KUSED], perm[KUSED:2 * KUSED]
    partner = np.arange(128)
    for a, b in used.reshape(-1, 2):
        partner[a], partner[b] = b, a
    if churn in ("synonym", "partial"):
        for a, b in used.reshape(-1, 2):
            E[:, b] = E[:, a]
    c26 = rng.choice(used, N)
    c25 = c26.copy()
    moved = rng.random(N) < 0.5
    other = rng.choice(used, N)
    clash = (other == c26) | (other == partner[c26])
    while clash.any():
        other[clash] = rng.choice(used, clash.sum())
        clash = (other == c26) | (other == partner[c26])
    if churn == "synonym":
        c25[moved] = partner[c26][moved]
    elif churn == "meaningless":
        c25[moved] = other[moved]
    else:
        syn = moved & (rng.random(N) < 0.5)
        c25[syn] = partner[c26][syn]
        c25[moved & ~syn] = other[moved & ~syn]
    Ef = E.copy()
    if far == "renamed":
        sigma = np.arange(128)
        sigma[used] = spare
        cf = sigma[c25]
        for m in used:
            Ef[:, sigma[m]] = E[:, m]
        fresh = unit(rng.standard_normal((128, KUSED)), 0)
        Ef[:, used] = fresh
    else:
        cf = c25.copy()
    c99 = cf.copy()
    moved99 = rng.random(N) < last
    pool = np.unique(cf)
    alt = rng.choice(pool, N)
    same = (alt == cf) | (np.abs((Ef[:, alt] * Ef[:, cf]).sum(0)) > 0.9)
    while same.any():
        alt[same] = rng.choice(pool, same.sum())
        same = (alt == cf) | (np.abs((Ef[:, alt] * Ef[:, cf]).sum(0)) > 0.9)
    c99[moved99] = alt[moved99]
    c50 = np.where(rng.random(N) < 0.4, rng.choice(used, N), c25)
    z26 = unit(E[:, c26].T + NOISE * rng.standard_normal((N, 128)) / np.sqrt(128), 1)
    zf = unit(Ef[:, cf].T + NOISE * rng.standard_normal((N, 128)) / np.sqrt(128), 1)
    return {"codes:25": c25, "codes:26": c26, "codes:50": c50, "codes:99": c99, "codes:final": cf, "z:26": z26, "E:26": E, "z:final": zf, "E:final": Ef}


def loop_accuracy(codes, E, z, perms):
    hit = trial = 0
    for p in perms:
        for i in range(len(p) // 128):
            idx = p[128 * i:128 * (i + 1)]
            scores = z[idx] @ E[:, codes[idx]]                      # candidates x messages
            hit += int((scores.argmax(0) == np.arange(128)).sum())
            trial += 128
    return hit / trial


def fabricate(root, world):
    w = WORLDS[world]
    st = os.path.join(root, "runs_core", "stability")
    os.makedirs(st, exist_ok=True)
    gen = np.random.default_rng(zlib.crc32(("perm" + world).encode()))
    perms = np.stack([gen.permutation(N) for _ in range(3)]).astype(np.int32)
    arrays = {"perms": perms}
    for arm, seeds in G.ARMS.items():
        for s in seeds:
            key = (world, arm, 0 if w["strangers"] == "identical" else s)
            rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
            churn = "synonym" if (w.get("special") == "one arm synonyms" and arm == "CCr") else w["churn"]
            d = make_run(rng, churn, w["last"], w["far"])
            run = G.run_name(arm, s)
            for a in ("25", "26", "50", "99", "final"):
                arrays["%s:codes:%s" % (run, a)] = d["codes:%s" % a].astype(np.int16)
            for b in ("26", "final"):
                arrays["%s:z:%s" % (run, b)] = d["z:%s" % b].astype(np.float16)
                arrays["%s:E:%s" % (run, b)] = d["E:%s" % b].astype(np.float32)
                zz = d["z:%s" % b].astype(np.float16).astype(np.float64)
                zz = unit(zz, 1)
                arrays["%s:audit_acc:%s" % (run, b)] = np.float64(loop_accuracy(d["codes:%s" % b], d["E:%s" % b].astype(np.float32).astype(np.float64), zz, perms))
    if w.get("special") == "pipeline":
        arrays["lg_V128_CCr_s7:audit_acc:final"] = arrays["lg_V128_CCr_s7:audit_acc:final"] + 0.01
    if w.get("special") == "missing":
        del arrays["lg_V128_FF_s1:z:26"]
    np.savez_compressed(os.path.join(st, "xt_raw.npz"), **arrays)


def main():
    ok = True
    with tempfile.TemporaryDirectory() as t:
        for world, w in WORLDS.items():
            root = os.path.join(t, world)
            fabricate(root, world)
            v = G.decide(root)
            got = {k: v[k]["status"] for k in G.RULES}
            line = " ".join("%s=%s" % (k, got[k][:4]) for k in G.RULES)
            if got != w["expect"]:
                ok = False
                print("world %s: UNEXPECTED %s (expected %s)" % (world, line, w["expect"]))
                print(G.report(v))
            else:
                print("world %s: ok  %s" % (world, line))
            if world == "A":
                arms = v["XT-D"]["arms"]
                assert 0.4 <= arms["FF"]["kappa_changed_25-26"] <= 0.6, arms["FF"]["kappa_changed_25-26"]
                assert abs(arms["FF"]["kappa_T_25-final"] - 1) < 0.05 and abs(arms["FF"]["kappa_25-final"]) < 0.1 and arms["FF"]["floor_25-final"] < 0.2, arms["FF"]
                assert 0.9 <= arms["FF"]["kappa_99-final"] <= 1.0, arms["FF"]
                text = G.report(v)
                assert "neither a harmless swap of synonyms nor wholly new" in text and "XT5: SUPPORTED" in text
            if world == "B":
                assert abs(v["XT-D"]["arms"]["CC"]["kappa_changed_25-26"] - 1) < 1e-9
    assert ok, "a world did not give the expected verdicts"
    print("all xt_gate tests passed")


if __name__ == "__main__":
    main()
