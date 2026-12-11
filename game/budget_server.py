"""Physical GPU-hours of the 2026-11-19 batch, from the timestamps of the queue logs and the training time in metrics.csv.
GPU 3 is occupied by this project's jobs between the first start and the last end of a window; evaluation that overlaps a training run
is inside that window and is not added again.   python budget_server.py   (server)"""
import csv
import datetime as dt
import glob
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
FMT = re.compile(r"^(\w{3} \w{3}\s+\d+ \d+:\d+:\d+ [AP]M) UTC (\d{4})")


def stamp(line):
    m = FMT.match(line)
    return dt.datetime.strptime(m.group(1) + " " + m.group(2), "%a %b %d %I:%M:%S %p %Y") if m else None


def window(log, first_pat, last_pat=None):
    t0 = t1 = None
    for line in open(os.path.join(ROOT, log)):
        t = stamp(line)
        if t is None:
            continue
        if t0 is None and re.search(first_pat, line):
            t0 = t
        if last_pat is None or re.search(last_pat, line):
            t1 = t
    return t0, t1


def hours(names):
    tot = 0.0
    for n in names:
        try:
            tot += sum(float(r["sec"]) for r in csv.DictReader(open(os.path.join(ROOT, "runs", n, "metrics.csv"))) if r.get("sec")) / 3600
        except OSError:
            pass
    return tot


def main():
    now = dt.datetime.utcnow()
    rows = []
    p0, p1 = window("pilot_driver.log", r"attributes floor_s0", r"simclr queue finished")
    pe = window("pilot_driver.log", r"attributes floor_s0", r"pilot attributes finished")[1]
    rows.append(("v1 attribute pilot (evaluation, superseded, counted)", p0, pe))
    rows.append(("SimCLR baselines, 6 runs (jobs_c2)", pe, p1))
    d0, d1 = window("queue_d1.log", r"queue jobs_d1", r"queue done")
    done = d1 is not None and "queue done" in open(os.path.join(ROOT, "queue_d1.log")).read()
    rows.append(("block D1: 11 training runs (jobs_d1)%s" % ("" if done else " [still running, to now]"), d0, d1 if done else now))
    print("%-62s %-17s %-17s %6s" % ("occupation of GPU 3", "start (UTC)", "end (UTC)", "hours"))
    tot = 0.0
    for label, a, b in rows:
        h = (b - a).total_seconds() / 3600 if a and b else float("nan")
        tot += h if h == h else 0
        print("%-62s %-17s %-17s %6.2f" % (label, a.strftime("%m-%d %H:%M") if a else "-", b.strftime("%m-%d %H:%M") if b else "-", h))
    print("%-62s %-17s %-17s %6.2f" % ("TOTAL occupied (the core evaluation v2 runs inside the D1 window)", "", "", tot))
    simclr = sorted(os.path.basename(d) for d in glob.glob(os.path.join(ROOT, "runs", "simclr_*")))
    d1_runs = [l.split()[0] for l in open(os.path.join(ROOT, "jobs_d1.txt")) if l.strip() and not l.startswith("#")]
    print("training time in metrics.csv: SimCLR %.2f h, D1 so far %.2f h of an estimated 5.5 h" % (hours(simclr), hours(d1_runs)))
    print("successful checkpoints: SimCLR %d of 6, D1 %d of %d" % (sum(os.path.exists(os.path.join(ROOT, "runs", n, "game.pt")) for n in simclr),
          sum(os.path.exists(os.path.join(ROOT, "runs", n, "game.pt")) for n in d1_runs), len(d1_runs)))


if __name__ == "__main__":
    main()
