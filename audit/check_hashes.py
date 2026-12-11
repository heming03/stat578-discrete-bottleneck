"""Verify the files whose content was pinned by a SHA-256 before it was used.        python audit/check_hashes.py        (Python standard library only; seconds)

  audit/theory_files.sha256                          the theory-prediction files that were computed before the runs they are compared with (paths relative to game/)
  experiments/same_symbol_pairs/SHA256SUMS           the protocol and the code of block SSP, taken before the first replay (paths relative to that folder)
  game/runs_core/stability/xt_raw.npz.sha256         the cross-time play archive, if audit/restore_xt_raw.sh has put it back together

A line in a list may end with a comment after '#'.  Exit status 1 if a pinned file is missing or differs.  (audit/MANIFEST_SHA256.txt is not checked here: it hashes the files as
they were on the compute machine, and the paths and names inside the args.json files were rewritten before publication.)
"""
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(listfile, base, optional=False):
    rel = os.path.relpath(listfile, ROOT)
    if not os.path.exists(listfile):
        return 0, 0, 0
    ok = bad = 0
    for line in open(listfile, encoding="utf-8"):
        line = re.sub(r"\s+#.*$", "", line.strip())
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        path = os.path.join(base, name)
        if not os.path.exists(path):
            if optional:
                print("  not present (run audit/restore_xt_raw.sh): %s" % name)
                continue
            print("  MISSING  %s" % name)
            bad += 1
        elif sha256(path) == digest:
            ok += 1
        else:
            print("  DIFFERS  %s" % name)
            bad += 1
    print("%-52s %2d ok, %d problem(s)" % (rel, ok, bad))
    return ok, bad, 1


def main():
    bad = 0
    for listfile, base, optional in ((os.path.join(ROOT, "audit", "theory_files.sha256"), os.path.join(ROOT, "game"), False),
                                      (os.path.join(ROOT, "experiments", "same_symbol_pairs", "SHA256SUMS"), os.path.join(ROOT, "experiments", "same_symbol_pairs"), False),
                                      (os.path.join(ROOT, "game", "runs_core", "stability", "xt_raw.npz.sha256"), os.path.join(ROOT, "game", "runs_core", "stability"), True)):
        bad += check(listfile, base, optional)[1]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
