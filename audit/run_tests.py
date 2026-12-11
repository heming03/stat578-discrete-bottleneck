"""Run the tests of the repository that need no GPU.        python audit/run_tests.py [--list] [pattern]          (make test)

Each audit/tests_*.py, game/tests.py and game/tests_*.py is a script that exits with status 0 when its checks pass.  Every one is run in its own folder with the
interpreter that runs this script, one thread, and a time limit.  Outcomes:

  ok       exit status 0
  skipped  the output says that torch or torchvision is missing, or that the Mini-Project 1 code is (README.md, 'Retraining')
  FAILED   anything else; the end of its output is shown

The two shell tests of game/ are not run: tests_gpu_lock.sh needs Linux with flock and tests_train_game_curr.sh trains on a GPU.
`pattern` keeps the tests whose file name contains it.  Exit status 1 if any test failed.  Python standard library only (the tests need numpy; some need scipy or torch).
"""
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT = 1800                                              # seconds per test
SKIP_RE = re.compile(r"No module named '(torch|torchvision)'|needs four small modules of Mini-Project 1")


def tests():
    out = sorted(glob.glob(os.path.join(ROOT, "audit", "tests_*.py")))
    out += [os.path.join(ROOT, "game", "tests.py")] + sorted(glob.glob(os.path.join(ROOT, "game", "tests_*.py")))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pattern = args[0] if args else ""
    chosen = [t for t in tests() if pattern in os.path.basename(t)]
    if "--list" in sys.argv:
        print("\n".join(os.path.relpath(t, ROOT) for t in chosen))
        return 0
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    counts = {"ok": 0, "skipped": 0, "FAILED": 0}
    failed = []
    t_all = time.time()
    for t in chosen:
        rel = os.path.relpath(t, ROOT)
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, os.path.basename(t)], cwd=os.path.dirname(t), env=env, capture_output=True, text=True, timeout=LIMIT)
            text = (p.stdout or "") + (p.stderr or "")
            if p.returncode == 0:
                status = "ok"
            elif SKIP_RE.search(text):
                status = "skipped"
            else:
                status = "FAILED"
        except subprocess.TimeoutExpired:
            status, text = "FAILED", "timed out after %d s" % LIMIT
        counts[status] += 1
        print("%-8s %-52s %5.1f s" % (status, rel, time.time() - t0), flush=True)
        if status == "FAILED":
            failed.append(rel)
            print("         " + "\n         ".join(text.strip().splitlines()[-6:]), flush=True)
    print("\n%d ok, %d skipped (need torch, torchvision or the Mini-Project 1 code), %d failed, in %.0f s" % (counts["ok"], counts["skipped"], counts["FAILED"], time.time() - t_all))
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
