"""Tests of audit/number_index.py on a tiny fabricated tree.   python audit/tests_number_index.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import number_index as N          # noqa: E402

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def main():
    with tempfile.TemporaryDirectory() as root:
        core = os.path.join(root, "game", "runs_core")
        os.makedirs(core)
        os.makedirs(os.path.join(root, "audit"))
        json.dump({"a": {"b": 12.8067}, "c": [0.5917, 3], "flag": True}, open(os.path.join(core, "x_verdict.json"), "w"))
        open(os.path.join(core, "y_report.txt"), "w").write("HA interaction 12.81 points\nsecond line 0.047 bit\n")
        json.dump({"secret": 777.5}, open(os.path.join(core, "inventory_server.json"), "w"))
        idx = N.build(root)
        srcs = {e["src"].split("::")[0].split(":")[0] for e in idx}
        check("the server inventory file is not indexed", not any("inventory_server" in s for s in srcs) and all(e["v"] != 777.5 for e in idx))
        check("booleans are not indexed; 3 numeric leaves and 2 text tokens are (%d entries)" % len(idx), len(idx) == 5)
        hits = N.explain(12.8, 1, idx)
        check("12.8 (1 decimal) is explained by the JSON leaf 12.8067", any("x_verdict.json::a.b" in s for s, _ in hits))
        hits = N.explain(12.81, 2, idx)
        check("12.81 (2 decimals) is explained by both the JSON leaf and the text token", len(hits) == 2)
        check("12.9 is not explained", N.explain(12.9, 1, idx) == [])
        check("59.2 (percent of 0.5917) is explained", len(N.explain(59.2, 1, idx)) >= 1)
        check("-0.047 is explained by 0.047 (sign-insensitive)", len(N.explain(-0.047, 3, idx)) >= 1)
        tex = r"""The interaction was $+12.8$ points \cite{foo2021} (arXiv 2106.04258, 2021); V128 and ResNet-18 are names; 59.2\% of runs; 99.123 is not in any file; 7 seeds; 5000 images. % 55.5 in a comment"""
        flagged, explained, skipped = N.check_text(tex, idx)
        toks = [t for t, _ in flagged]
        check("the check flags 99.123 and 5000 (an integer above 10 that no entry explains) but not the explained numbers: %s" % toks, "99.123" in toks and "5000" in toks and "12.8" not in toks and "59.2" not in toks)
        check("comments, citations, arXiv ids, years, names with digits and small integers are skipped", "55.5" not in toks and "2106.04258" not in toks and "128" not in toks and "18" not in toks and "7" not in toks and "2021" not in toks)
    print("all number-index tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
