"""Audit of the information ledger against the information-theoretic bounds (Gate A, report/research notes).   python audit_bounds.py

For every validated (v2) attribute output with a channel record, per augmentation policy of the evaluation views, the InfoNCE-based lower-bound estimate of the
HARD (test-time) message about the Receiver's other view must not exceed
  * log2(N) of the candidate set (N = 5,000 instances: 12.29 bits; 128-candidate groups: 7 bits), and
  * the nominal capacity of the channel: n_symbols x log2(V) bits for a symbol channel, msg_dim bits for a bit channel.
A bound estimate whose bootstrap lower end exceeds one of these is an AUDIT FAILURE until explained (finite-sample noise is allowed: the point estimate may exceed
the capacity by at most the half-width of its bootstrap interval).  The soft training-pass message of a relaxed channel is NOT subject to the capacity check
(it can carry more than log2 V bits: that is the point of the relaxed channel) and is reported separately.  Continuous channels have no finite nominal capacity here
(128 float32 numbers are a storage size of 4096 bits, not a channel capacity) and are checked against log2(N) only.
Second check (added 2026-11-21 after the audit of the 5,000-image retrieval metric): the test-time ACCURACY of a hard message, among N candidates, must not exceed the collision bound
  A(V, N) = (V / N) (1 - (1 - 1/V)^N)  <=  min(1, V / N),      V = 2^(nominal capacity in bits),
a statement about identifying a target from ONE hard message (independent candidates, uniform target, nothing else sent; proof in THEORY_DERIVATIONS.md, attained with exact copies in
tests_synth_theory.py).  Finite-sample noise is allowed: the observed accuracy may exceed the bound by three binomial standard errors (n = 5,000 queries).  The training-pass message of a relaxed
channel is exempt.  The backbone re-identification of attributes.json ('reid') is NOT a message statistic and is exempt (reid_audit.py documents it).
Writes runs_core/audit_bounds.json and prints a table of the cells with the largest ratio of the bound to the capacity.
"""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LOG2N, LOG2_128 = math.log2(5000), math.log2(128)


def collision_bound(v, n):
    """A(V, N) for V equally likely symbols (the largest value over symbol distributions on V symbols)."""
    return 1.0 if v >= 2 ** 60 else v / n * (1.0 - (1.0 - 1.0 / v) ** n)


def nominal(args):
    if args.get("mode") == "discrete":
        return args.get("n_symbols", 1) * math.log2(args["vocab"])
    if args.get("quant", "none") != "none":
        return float(args["msg_dim"])
    return None


def main():
    rows, failures, acc_rows, acc_failures = [], [], [], []
    for path in sorted(glob.glob(os.path.join(HERE, "runs_core", "*", "attributes.json"))):
        name = path.split(os.sep)[-2]
        a = json.load(open(path))
        if "channel" not in a:
            continue
        ap = os.path.join(HERE, "runs", name, "args.json")
        args = json.load(open(ap)) if os.path.exists(ap) else {}
        cap = nominal(args)
        relaxed = args.get("emit") == "relaxed"
        for pol, ch in a["channel"].items():
            for kind in ("test", "train"):
                c = ch[kind]
                if kind == "train" and relaxed:
                    rows.append((name, pol, kind, c["bits_all"], None, "soft training message (relaxed): not subject to the capacity check"))
                    continue
                lo, hi, pt = c["bits_all_lo"], c["bits_all_hi"], c["bits_all"]
                lim = min(LOG2N, cap) if cap is not None else LOG2N
                bad = lo > lim + 1e-9
                if kind == "test" and c.get("bits_128") is not None and c["bits_128_lo"] > min(LOG2_128, cap if cap is not None else LOG2_128) + 1e-9:
                    bad = True
                rows.append((name, pol, kind, pt, cap, "VIOLATION" if bad else "ok"))
                if bad:
                    failures.append((name, pol, kind, pt, lo, lim))
                if cap is not None:                                                               # the accuracy bound for a hard message
                    v = 2.0 ** cap
                    for key, n_c in (("acc_all", 5000), ("acc_128", 128)):
                        if c.get(key) is None:
                            continue
                        b = collision_bound(v, n_c)
                        se = math.sqrt(max(c[key] * (1 - c[key]), 1e-12) / 5000)
                        acc_rows.append((name, pol, kind, key, c[key], b))
                        if c[key] > b + 3 * se + 1e-9:
                            acc_failures.append((name, pol, kind, key, c[key], b))
    ratios = sorted([(r[3] / r[4], r) for r in rows if r[4]], reverse=True)[:8]
    tight = sorted([(r[4] / r[5], r) for r in acc_rows if r[5] < 0.999], reverse=True)[:6]
    json.dump({"n_checked": len(rows), "violations": failures, "accuracy_bound": {"n_checked": len(acc_rows), "violations": acc_failures,
               "tightest": [{"ratio": t[0], "run": t[1][0], "views": t[1][1], "path": t[1][2], "metric": t[1][3], "accuracy": t[1][4], "bound": t[1][5]} for t in tight]}},
              open(os.path.join(HERE, "runs_core", "audit_bounds.json"), "w"), indent=1)
    print("checked %d (run, evaluation policy, message path) records; violations: %d" % (len(rows), len(failures)))
    print("accuracy-versus-collision-bound: checked %d (run, views, path, N) records of hard messages; violations: %d" % (len(acc_rows), len(acc_failures)))
    for f in acc_failures:
        print("  ACCURACY VIOLATION %s %s %s %s: accuracy %.4f > bound %.4f" % f)
    print("accuracy closest to its collision bound (accuracy / bound):")
    for ratio, r in tight:
        print("  %-18s views %-5s %-5s %-8s accuracy %.4f, A(V,N) %.4f -> %.2f" % (r[0], r[1], r[2], r[3], r[4], r[5], ratio))
    for f in failures:
        print("  VIOLATION %s %s %s: estimate %.2f, bootstrap lower end %.2f > limit %.2f bits" % f)
    print("largest ratios of the estimate to the nominal capacity:")
    for ratio, r in ratios:
        print("  %-18s views %-5s %-5s estimate %5.2f bits, capacity %5.2f -> %.2f" % (r[0], r[1], r[2], r[3], r[4], ratio))


if __name__ == "__main__":
    main()
