"""End-to-end test of the E12 and E13 hooks of recompute_headlines.py on fabricated worlds (CPU, a few minutes):  python audit/tests_recompute_e1213.py

The gates (game/synth12_gate.py, synth13_gate.py) judge worlds built by their own test modules; the hooks recompute shares, symbol counts, perplexity and g with their own code and must agree line by line,
also on the world with a side effect and a void arm; a tampered verdict must be reported.  The hook's own decoding of the clean states is checked against the world's.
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
import synth_data as S                 # noqa: E402
import synth12_gate as G12             # noqa: E402
import synth13_gate as G13             # noqa: E402
import tests_synth12_gate as T12       # noqa: E402
import tests_synth13_gate as T13       # noqa: E402


def recompute(root):
    r = subprocess.run([sys.executable, os.path.join(HERE, "recompute_headlines.py"), "--game-dir", root, "--out", os.path.join(root, "recomputation.txt")], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))
    lines = [l for l in r.stdout.split("\n") if "E12" in l or "E13" in l]
    return r.returncode, lines, r.stdout + r.stderr


def judge(root):
    v12 = G12.decide(root)
    G12.L.write_verdict(root, "synth12_verdict.json", v12, G12.rules())
    v13 = G13.decide(root)
    G13.L.write_verdict(root, "synth13_verdict.json", v13, G13.RULES)
    return v12, v13


def check_decoding():
    ix = np.arange(6 * 8 * 9 * 3 * 4)
    mine = np.stack([ix // 864, (ix // 108) % 8, (ix // 12) % 9, (ix // 4) % 3, ix % 4], 1)
    assert np.array_equal(mine, S.state_to_factors(torch.arange(S.N_STATES)).numpy())


def main():
    check_decoding()
    with tempfile.TemporaryDirectory() as t:
        for tag, kw12, w13 in (("A", {}, "A"), ("B", {"side_arm": G12.FILL_ARMS[-1], "empty_arm": None}, "B"), ("C", {"empty_arm": G12.FILL_ARMS[0]}, "C")):
            root = os.path.join(t, tag)
            T12.fabricate(root, **kw12)
            T13.fabricate(root, w13)
            v12, v13 = judge(root)
            code, lines, out = recompute(root)
            bads = [l for l in lines if l.startswith("MISMATCH") or l.startswith("SKIP")]
            oks = [l for l in lines if l.startswith("OK")]
            statuses = [l for l in oks if "re-derived" in l or "void because" in l]
            want = sum(1 for k in G12.rules() if v12[k]["status"] in ("SUPPORTED", "REFUTED", "VOID")) + sum(1 for k in G13.RULES if v13[k]["status"] in ("SUPPORTED", "REFUTED"))
            print("world %s: exit %d, %d OK, %d bad, %d status lines (expected %d)" % (tag, code, len(oks), len(bads), len(statuses), want))
            if code != 0 or bads or len(statuses) != want:
                print("\n".join(bads) or out[-3000:])
                raise SystemExit(1)
        root = os.path.join(t, "A")
        path = os.path.join(root, "runs_core", "synth12_verdict.json")
        v = json.load(open(path))
        x = G12.FILL_ARMS[0]
        v["E12-1" + x]["mean"] += 0.01
        v["E12-3" + x]["status"] = "REFUTED"
        json.dump(v, open(path, "w"))
        path13 = os.path.join(root, "runs_core", "synth13_verdict.json")
        w = json.load(open(path13))
        w["E13-1"]["mean_abs_gap"] += 0.01
        json.dump(w, open(path13, "w"))
        code, lines, out = recompute(root)
        bads = [l for l in lines if l.startswith("MISMATCH")]
        print("tampered verdicts: exit %d, %d mismatching lines" % (code, len(bads)))
        assert code == 1 and len(bads) == 3, "\n".join(bads)
    print("E12/E13 recompute hooks: all tests passed")


if __name__ == "__main__":
    main()
