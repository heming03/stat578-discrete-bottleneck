"""Tests of card_guard.py and queue_bt_polite.sh with a fake nvidia-smi and a fake /proc (no GPU; Mac or server):  python tests_card_guard.py

The fake card list is a file of '<uuid>, <pid>' lines; the fake training (a stand-in for $PY) can put an outside process on the card while it runs, fail, or finish."""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GUARD = os.path.join(HERE, "card_guard.py")
QUEUE = os.path.join(HERE, "queue_bt_polite.sh")

NVSMI = """#!/usr/bin/env bash
case "$1" in
  --query-gpu=index,uuid) printf '0, U0\\n1, U1\\n2, U2\\n3, U3\\n' ;;
  --query-compute-apps=gpu_uuid,pid) [ -f "$FAKE_BROKEN" ] && exit 9; cat "$FAKE_APPS" 2>/dev/null ;;
  *) exit 2 ;;
esac
"""

FAKE_PY = """#!/usr/bin/env bash
# stands in for python in the queue test: runs card_guard.py for real, fakes training and read-outs
if [ "$1" = card_guard.py ]; then exec "$REAL_PY" "$GUARD_PATH" "${@:2}"; fi
script="$1"; shift
out=""; ckpt=""
while [ $# -gt 0 ]; do case "$1" in --out) out="$2"; shift ;; --ckpt) ckpt="$2"; shift ;; esac; shift; done
if [ "$script" = readouts.py ]; then d=$(dirname "$ckpt"); echo '{}' > "$d/readouts.json"; echo "readouts $d" >> "$LOG_CALLS"; exit 0; fi
name=$(basename "$out"); mkdir -p "$out"; n=$(grep -c "^train $name " "$LOG_CALLS" 2>/dev/null); echo "train $name attempt $((n + 1))" >> "$LOG_CALLS"
case "$name:$n" in
  yields:0) sleep 1; echo "U3, 111" > "$FAKE_APPS"   # the other process leaves 4 s later; the clearing runs in a new session, so that stopping this run does not stop it
            "$REAL_PY" -c 'import subprocess, sys; subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]], start_new_session=True)' "$CLEANER" "$FAKE_APPS"
            sleep 30; echo "survived $name" >> "$LOG_CALLS"; exit 0 ;;
  flaky:0) exit 1 ;;
  broken:*) exit 3 ;;
esac
touch "$out/game.pt"; exit 0
"""


def write_exec(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


def make_world(t):
    nv = os.path.join(t, "nvidia-smi")
    write_exec(nv, NVSMI)
    root = os.path.join(t, "project")
    os.makedirs(os.path.join(root, "game"))
    proc = os.path.join(t, "proc")
    for pid, target in (("111", t), ("222", os.path.join(root, "game")), ("333", None), ("444", t + "-elsewhere")):
        os.makedirs(os.path.join(proc, pid))
        if target:
            os.symlink(target, os.path.join(proc, pid, "cwd"))
    apps = os.path.join(t, "apps")
    open(apps, "w").close()
    env = dict(os.environ, CARD_NVSMI=nv, CARD_PROC=proc, CARD_ROOT=root, CUDA_VISIBLE_DEVICES="3", FAKE_APPS=apps, FAKE_BROKEN=os.path.join(t, "broken"),
               CARD_POLL="0.5", CARD_CONFIRM="0.5", CARD_GRACE="2")
    return env, apps


def check(env):
    return subprocess.run([sys.executable, GUARD, "check"], capture_output=True, text=True, env=env, check=True).stdout.strip()


def put(apps, text):
    with open(apps, "w") as f:
        f.write(text)


def main():
    results = []

    def expect(name, ok, extra=""):
        results.append(ok)
        print("%s  %s %s" % ("ok    " if ok else "FAILED", name, "" if ok else extra))

    with tempfile.TemporaryDirectory() as t:
        env, apps = make_world(t)
        expect("empty card -> 0", check(env) == "0")
        put(apps, "U3, 222\nU0, 111\n")
        expect("our process on the card and others on another card -> 0", check(env) == "0", check(env))
        put(apps, "U3, 222\nU3, 111\n")
        expect("an outside process on the card -> 1", check(env) == "1", check(env))
        put(apps, "U3, 333\n")
        expect("a process whose directory cannot be read -> 1", check(env) == "1", check(env))
        put(apps, "")
        open(env["FAKE_BROKEN"], "w").close()
        expect("nvidia-smi failing -> 999", check(env) == "999", check(env))
        os.remove(env["FAKE_BROKEN"])
        expect("no single card chosen -> 999", check(dict(env, CUDA_VISIBLE_DEVICES="")) == "999")
        g = [sys.executable, GUARD, "--"]
        r = subprocess.run(g + [sys.executable, "-c", "import time; time.sleep(2)"], env=env)
        expect("a command on a free card finishes with its own status", r.returncode == 0, r.returncode)
        r = subprocess.run(g + [sys.executable, "-c", "raise SystemExit(7)"], env=env)
        expect("a failing command keeps its status", r.returncode == 7, r.returncode)
        marker = os.path.join(t, "alive")
        child = "import time, sys\nfor i in range(300):\n    open(%r, 'a').write('x')\n    time.sleep(0.1)\n" % marker
        threading.Timer(1.0, put, (apps, "U3, 111\n")).start()
        t0 = time.time()
        r = subprocess.run(g + [sys.executable, "-c", child], env=env, capture_output=True, text=True)
        size = os.path.getsize(marker)
        time.sleep(1.0)
        expect("an outside process that stays -> the command is stopped, exit 75", r.returncode == 75 and time.time() - t0 < 20, (r.returncode, time.time() - t0))
        expect("... and the command does not run on", os.path.getsize(marker) == size)
        put(apps, "")
        quick = dict(env, CARD_POLL="0.4", CARD_CONFIRM="1.5")
        threading.Timer(0.2, put, (apps, "U3, 111\n")).start()
        threading.Timer(1.0, put, (apps, "")).start()
        r = subprocess.run(g + [sys.executable, "-c", "import time; time.sleep(4)"], env=quick)
        expect("an outside process seen once only -> the command goes on", r.returncode == 0, r.returncode)

        # the queue, end to end
        q = os.path.join(t, "queue")
        os.makedirs(os.path.join(q, "runs", "done"))
        open(os.path.join(q, "runs", "done", "readouts.json"), "w").write("{}")
        for f in ("queue_bt_polite.sh",):
            shutil.copy(QUEUE, os.path.join(q, f))
        fake = os.path.join(t, "fakepy")
        write_exec(fake, FAKE_PY)
        cleaner = os.path.join(t, "cleaner.py")
        open(cleaner, "w").write("import sys, time\ntime.sleep(4)\nopen(sys.argv[1], 'w').close()\n")
        calls = os.path.join(t, "calls")
        open(calls, "w").close()
        jobs = os.path.join(q, "jobs.txt")
        open(jobs, "w").write("# comment\nyields --seed 0\nflaky --seed 1\ndone --seed 2\nbroken --seed 3\n")
        put(apps, "U3, 111\n")                                        # busy at the start
        threading.Timer(3.0, put, (apps, "")).start()
        qenv = dict(env, PY=fake, REAL_PY=sys.executable, GUARD_PATH=GUARD, LOG_CALLS=calls, CLEANER=cleaner, GPU_LOCK="off", NICE="", CARD_STEP="1", RETRY_WAIT="1", OUT="runs")
        t0 = time.time()
        log_path = os.path.join(t, "queue.log")
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(["bash", os.path.join(q, "queue_bt_polite.sh"), "jobs.txt"], env=qenv, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, 9)
                print("QUEUE TIMED OUT; its log:\n" + open(log_path).read()[-3000:] + "\ncalls:\n" + open(calls).read() + "\napps: %r" % open(apps).read())
                raise SystemExit(1)
        log = open(log_path).read()
        r = subprocess.CompletedProcess([], code, log, log)
        made = open(calls).read().split("\n")
        expect("queue exits cleanly", r.returncode == 0, r.stderr[-500:])
        expect("queue waits while the card is busy at the start", "card: waiting" in log and log.index("card: waiting") < log.index("card: free in three checks") and time.time() - t0 > 5, log)
        expect("a run given back is resumed, then read out", [m for m in made if "yields" in m] == ["train yields attempt 1", "train yields attempt 2", "readouts %s" % os.path.join("runs", "yields")], made)
        expect("... and the stopped attempt did not survive", not any("survived" in m for m in made), made)
        expect("the interruption is logged", "yields interrupted (exit 75)" in log, log)
        expect("a run that fails once on a free card is tried again", [m for m in made if "flaky" in m] == ["train flaky attempt 1", "train flaky attempt 2", "readouts %s" % os.path.join("runs", "flaky")], made)
        expect("a run with read-outs is skipped", not any("done" in m for m in made), made)
        expect("a run that fails twice is reported and left", [m for m in made if "broken" in m] == ["train broken attempt 1", "train broken attempt 2"] and "broken FAILED" in log, (made, log))
        if not all(results):
            print(log)
    assert all(results), "%d check(s) failed" % results.count(False)
    print("all card_guard and queue tests passed (%d checks)" % len(results))


if __name__ == "__main__":
    main()
