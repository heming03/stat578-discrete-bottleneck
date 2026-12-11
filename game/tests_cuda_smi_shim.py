"""Tests of cuda_smi_shim.py (standard library only; no GPU, no torch; about 15 s).

    python tests_cuda_smi_shim.py

They check the two answers the shim gives to card_guard.py, the two thresholds (a card with no job of ours on it: IDLE_MIB; a card with a job of ours on it: RUN_MIB), the reading of /proc on a fabricated tree (which processes count as
ours, and that a foreign process holding the device does not make a card 'ours'), the log line, the refusal of anything but one card index, and the behaviour of the REAL card_guard.py with the shim as its nvidia-smi:
'check' prints 0 or 1, and 999 when the memory cannot be read; a run is given back (exit 75) when the card is shared, and finishes (exit 0) when it is not.
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SHIM = os.path.join(HERE, "cuda_smi_shim.py")
GUARD = os.path.join(HERE, "card_guard.py")
PY = sys.executable
CHECKS = 0


def ok(cond, what):
    global CHECKS
    CHECKS += 1
    assert cond, "FAILED: " + what


def tree(tmp, ours_holds, foreign_holds):
    """a fabricated /proc and project folder: pid 100 is ours (working directory inside the project), pid 200 is not (its working directory is outside); each holds the device or only /dev/null"""
    root = os.path.join(tmp, "project")
    os.makedirs(os.path.join(root, "game"), exist_ok=True)
    proc = os.path.join(tmp, "proc")
    os.makedirs(proc, exist_ok=True)
    for pid, cwd, holds in ((100, os.path.join(root, "game"), ours_holds), (200, tmp, foreign_holds)):
        d = os.path.join(proc, str(pid))
        os.makedirs(os.path.join(d, "fd"), exist_ok=True)
        os.symlink(cwd, os.path.join(d, "cwd"))
        for i, target in enumerate(["/dev/nvidiactl", "/dev/nvidia2"] if holds else ["/dev/null"]):
            os.symlink(target, os.path.join(d, "fd", str(3 + i)))
    os.makedirs(os.path.join(proc, "self"), exist_ok=True)                 # a non-numeric entry, as in the real /proc
    return root, proc


WRAPPER = None


def make_wrapper(folder):
    """an executable named like nvidia-smi that runs the shim with this interpreter (card_guard.py starts CARD_NVSMI as a program)"""
    path = os.path.join(folder, "nvidia-smi")
    with open(path, "w") as f:
        f.write('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (PY, SHIM))
    os.chmod(path, 0o755)
    return path


def env(tmp, root, proc, used, card="2"):
    e = dict(os.environ)
    e.update(CUDA_VISIBLE_DEVICES=card, CARD_ROOT=root, CARD_PROC=proc, CARD_SHIM_LOG=os.path.join(tmp, "shim.log"), CARD_SHIM_FAKE_USED_MIB=str(used),
             CARD_NVSMI=WRAPPER, CARD_POLL="1", CARD_CONFIRM="1", CARD_GRACE="1")
    return e


def shim(args, e):
    r = subprocess.run([PY, SHIM] + args, env=e, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout


def main():
    global WRAPPER
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, tempfile.TemporaryDirectory() as w:
        WRAPPER = make_wrapper(w)
        # (1) the card index query
        root, proc = tree(a, ours_holds=False, foreign_holds=True)
        rc, out = shim(["--query-gpu=index,uuid", "--format=csv,noheader"], env(a, root, proc, 0))
        ok(rc == 0 and out == "2, GPU-SHIM-2\n", "index/uuid answer")

        # (2) no job of ours on the card (a foreign process holds the device): the idle threshold of 450 MiB
        apps = ["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]
        for used, occupied in ((100, False), (449, False), (451, True), (3000, True)):
            rc, out = shim(apps, env(a, root, proc, used))
            ok(rc == 0 and (out == "GPU-SHIM-2, 999999\n") == occupied and (out == "" or occupied), "idle card, %d MiB -> occupied=%s, got %r" % (used, occupied, out))

        # (3) a job of ours holds the device: the run threshold of 6144 MiB
        root2, proc2 = tree(b, ours_holds=True, foreign_holds=False)
        for used, occupied in ((3000, False), (6144, False), (6200, True), (30000, True)):
            rc, out = shim(apps, env(b, root2, proc2, used))
            ok(rc == 0 and (out == "GPU-SHIM-2, 999999\n") == occupied and (out == "" or occupied), "card with a job of ours, %d MiB -> occupied=%s, got %r" % (used, occupied, out))

        # (4) the card must be exactly one index; anything else is refused; so is any other query
        for bad in ("", "0,1", "x"):
            rc, out = shim(apps, env(a, root, proc, 0, card=bad))
            ok(rc == 2 and out == "", "CUDA_VISIBLE_DEVICES=%r refused" % bad)
        rc, out = shim(["--query-gpu=name"], env(a, root, proc, 0))
        ok(rc == 2, "an unknown query is refused")

        # (5) a memory figure that cannot be read: exit 3, nothing on stdout
        rc, out = shim(apps, env(a, root, proc, "not a number"))
        ok(rc == 3 and out == "", "an unreadable memory figure gives exit 3")

        # (6) the log: one line per reading, with the verdict
        text = open(os.path.join(a, "shim.log")).read().splitlines()
        ok(len(text) == 4, "one log line per reading (4 readings so far), got %d" % len(text))
        ok(["verdict=occupied" in line for line in text] == [False, False, True, True], "log verdicts: %r" % text)
        ok(all(" card=2 used_MiB=" in line and " ours_on_card=0 " in line for line in text) and "used_MiB=451" in text[2], "log format: %r" % text)

        # (7) --measure
        rc, out = shim(["--measure"], env(b, root2, proc2, 1234))
        ok(rc == 0 and "1234 MiB in use" in out and "job of ours holds a device: yes" in out and "verdict: free" in out, "--measure: %r" % out)

        # (8) the real card_guard.py with the shim as its nvidia-smi
        def guard(args, e):
            t0 = time.time()
            r = subprocess.run([PY, GUARD] + args, env=e, capture_output=True, text=True, timeout=120)
            return r.returncode, r.stdout.strip(), time.time() - t0

        rc, out, _ = guard(["check"], env(a, root, proc, 100))
        ok(rc == 0 and out == "0", "card_guard check, idle card, 100 MiB -> 0, got %r" % out)
        rc, out, _ = guard(["check"], env(a, root, proc, 1000))
        ok(rc == 0 and out == "1", "card_guard check, idle card, 1000 MiB -> 1, got %r" % out)
        rc, out, _ = guard(["check"], env(a, root, proc, "not a number"))
        ok(rc == 0 and out == "999", "card_guard check, memory unreadable -> 999 (cannot be told), got %r" % out)
        rc, out, dt = guard(["--", "sleep", "30"], env(b, root2, proc2, 7000))
        ok(rc == 75 and dt < 20, "card_guard gives the card back (75) when the card is shared: rc %d after %.1f s" % (rc, dt))
        rc, out, dt = guard(["--", "sleep", "3"], env(b, root2, proc2, 3000))
        ok(rc == 0 and dt < 20, "card_guard lets a run finish when the card is not shared: rc %d after %.1f s" % (rc, dt))
    print("all %d checks passed" % CHECKS)


if __name__ == "__main__":
    main()
