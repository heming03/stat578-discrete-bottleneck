"""End-to-end test of the BM hook of recompute_headlines.py on fabricated worlds (CPU, under a minute):  python audit/tests_recompute_bm.py

The gate (game/bm_gate.py) judges worlds built by its own test module; the hook recomputes every rule with its own code and must agree line by line, also with refuted, void and incomplete rules; a tampered
verdict must be reported.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "game"))
import bm_gate as G                 # noqa: E402
import tests_bm_gate as T           # noqa: E402


def recompute(root):
    r = subprocess.run([sys.executable, os.path.join(HERE, "recompute_headlines.py"), "--game-dir", root, "--out", os.path.join(root, "recomputation.txt")], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))
    return r.returncode, [l for l in r.stdout.split("\n") if " BM " in l], r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as t:
        for world in ("A", "B", "C", "D", "E", "G", "H", "I", "F"):
            root = os.path.join(t, world)
            T.fabricate(root, world)
            v = G.decide(root)
            G.L.write_verdict(root, "bm_verdict.json", v, G.rules())
            code, lines, out = recompute(root)
            bads = [l for l in lines if l.startswith("MISMATCH") or l.startswith("SKIP")]
            oks = [l for l in lines if l.startswith("OK")]
            statuses = [l for l in oks if "re-derived" in l or "void because" in l]
            want = sum(1 for k in G.rules() if v[k]["status"] in ("SUPPORTED", "REFUTED", "VOID"))
            print("world %s: exit %d, %d OK, %d bad, %d status lines (expected %d)" % (world, code, len(oks), len(bads), len(statuses), want))
            if code != 0 or bads or len(statuses) != want or (world != "F" and not oks) or (world == "F" and oks):
                print("\n".join(bads) or out[-3000:])
                raise SystemExit(1)
        root = os.path.join(t, "A")
        path = os.path.join(root, "runs_core", "bm_verdict.json")
        v = json.load(open(path))
        v["BM4"]["spearman"] -= 0.1
        v["BM5"]["status"] = "REFUTED"
        json.dump(v, open(path, "w"))
        code, lines, out = recompute(root)
        bads = [l for l in lines if l.startswith("MISMATCH")]
        print("tampered verdict: exit %d, %d mismatching lines" % (code, len(bads)))
        assert code == 1 and len(bads) == 2, "\n".join(bads)
    print("BM recompute hook: all tests passed")


if __name__ == "__main__":
    main()
