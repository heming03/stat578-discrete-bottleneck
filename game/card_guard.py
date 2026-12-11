"""The shared card, politely (block BT, 2026-12-01).  The server's GPUs are shared with other users; this project uses physical GPU 3 only and gives it back when someone else uses it.

    python card_guard.py check              # prints the number of compute processes on the card that are not this project's (999: cannot be told); exit 0
    python card_guard.py -- CMD ARG...      # runs CMD in its own process group; every CARD_POLL seconds looks at the card; when the same outside process is seen on it twice, CARD_CONFIRM seconds apart,
                                            # stops CMD (that process group only: SIGTERM, after CARD_GRACE seconds SIGKILL) and exits 75, so that the queue can wait and resume the run from its checkpoint

The card is the one index in CUDA_VISIBLE_DEVICES.  A process is this project's when its working directory lies inside the project folder (the parent of game/); the working directory of another user's
process cannot be read, so it counts as outside.  Read-only: nvidia-smi and the links /proc/<pid>/cwd; no other user's command line or environment is read, and nothing of theirs is touched.
(CARD_NVSMI, CARD_PROC and CARD_ROOT replace nvidia-smi, /proc and the project folder in tests_card_guard.py.)
"""
import os
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.realpath(os.environ.get("CARD_ROOT", os.path.dirname(HERE)))
NVSMI = os.environ.get("CARD_NVSMI", "nvidia-smi")
PROC = os.environ.get("CARD_PROC", "/proc")
POLL = float(os.environ.get("CARD_POLL", "60"))
CONFIRM = float(os.environ.get("CARD_CONFIRM", "20"))
GRACE = float(os.environ.get("CARD_GRACE", "30"))
YIELD = 75


def query(args):
    r = subprocess.run([NVSMI] + args, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError("nvidia-smi failed")
    return [[f.strip() for f in line.split(",")] for line in r.stdout.splitlines() if line.strip()]


def outside_pids():
    """the processes with a compute context on the card whose working directory is not inside the project; None when that cannot be told"""
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not card.isdigit():
        return None
    try:
        uuids = {row[0]: row[1] for row in query(["--query-gpu=index,uuid", "--format=csv,noheader"])}
        apps = query(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"])
    except (OSError, RuntimeError, IndexError, subprocess.TimeoutExpired):
        return None
    if card not in uuids:
        return None
    out = set()
    for row in apps:
        if len(row) < 2 or row[0] != uuids[card]:
            continue
        try:
            cwd = os.path.realpath(os.readlink(os.path.join(PROC, row[1], "cwd")))
        except OSError:
            out.add(row[1])
            continue
        if not (cwd == ROOT or cwd.startswith(ROOT + os.sep)):
            out.add(row[1])
    return out


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(GRACE)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(p.pid, signal.SIGKILL)                      # whatever of its group is left (data-loader workers)
    except ProcessLookupError:
        pass
    p.wait()


def wait(p, seconds):
    try:
        return p.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        return None


def guard(cmd):
    p = subprocess.Popen(cmd, start_new_session=True)

    def forward(signum, frame):
        stop(p)
        sys.exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, forward)
    while True:
        rc = wait(p, POLL)
        if rc is None:
            first = outside_pids()
            if not first:
                continue
            rc = wait(p, CONFIRM)
            if rc is None:
                again = outside_pids()
                if again and first & again:
                    print("card_guard: another user's process is on the card (seen twice, %.0f s apart): stopping this run to give the card back" % CONFIRM, flush=True)
                    stop(p)
                    return YIELD
                continue
        return rc if rc >= 0 else 128 - rc


def main(argv):
    if argv == ["check"]:
        pids = outside_pids()
        print(999 if pids is None else len(pids))
        return 0
    assert len(argv) >= 2 and argv[0] == "--", __doc__
    return guard(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
