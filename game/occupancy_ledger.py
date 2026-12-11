"""Device-occupancy ledger of GPU 3 (server, read-only).   python occupancy_ledger.py [--root DIR] > runs_core/occupancy_ledger.csv   (summary on stderr, also written to runs_core/occupancy_summary.txt)

Why a second ledger.  cost_ledger.py adds up the wall time of every training process (the 'process-runtime' ledger).  Several chains used the one GPU at the same time (the CIFAR chains of waves 3-5, the
SimCLR chains, the synthetic chains), and a process that shares the GPU needs more wall time for the same work, so the sum of process wall times counts the same device time more than once.  This script
reconstructs when each run was on the device and counts every moment of device time once:

  interval of a run  = [end - D, end]   with end = the modification time of its metrics.csv (the last logged epoch / step) and D = the sum of its logged per-epoch wall times (CIFAR runs) or the last cumulative
                       wall time (synthetic runs), i.e. the process-runtime of the old ledger placed at the end of the run; a run that was interrupted and resumed is placed as if it had run without a gap
                       (the check against the 'start' line of the queue logs is reported: gap = (end - first start) - D)
  occupancy (hours)  = the integral over the run's interval of 1/k(t), k(t) = the number of runs active at t: the fair share of the device time (each moment of device time is divided among the runs that
                       were running; the sum over all runs is the length of the union of the intervals, the 'physical-device-occupancy' hours)
  process (hours)    = D, as in cost_ledger.py (what a stopwatch on each process shows)

Since 2026-11-23 01:53 UTC every new job takes a lock (gpu_lock.sh, gpu3_lock_log.csv: exact start and end of each locked command) and gpu3_sampler.sh records the device utilisation every 30 s (gpu3_util.csv);
the summary compares the reconstruction with both for the period they cover.  Read-outs and probes (1-2 minutes per run) are in neither ledger, as before.
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import sys
from collections import defaultdict

import cost_ledger as C

HERE = os.path.dirname(os.path.abspath(__file__))
FORMATS = ("%a %b %d %I:%M:%S %p %Z %Y", "%a %b %d %H:%M:%S %Z %Y")


def parse_date(s):
    s = " ".join(s.split())
    for f in FORMATS:
        try:
            return dt.datetime.strptime(s, f).replace(tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            pass
    return None


def first_starts(root):
    """name -> (epoch of the first 'start <name>' line in any queue log, number of start lines)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "queue*.log"))):
        for line in open(p, errors="replace"):
            m = re.match(r"^(.*?)\s{2}start (\S+)\s*$", line)
            if m:
                t = parse_date(m.group(1))
                if t is not None:
                    n = m.group(2)
                    t0, c = out.get(n, (t, 0))
                    out[n] = (min(t0, t), c + 1)
    return out


def load_runs(root):
    block_of = {}
    for fn, label in C.BLOCKS:
        path = os.path.join(root, fn)
        if os.path.exists(path):
            for line in open(path):
                line = line.strip()
                if line and not line.startswith("#"):
                    block_of[line.split()[0]] = label
    starts = first_starts(root)
    runs = []
    for kind, pattern in (("cifar", "runs"), ("synth", "runs_synth")):
        for d in sorted(glob.glob(os.path.join(root, pattern, "*"))):
            mp = os.path.join(d, "metrics.csv")
            if not os.path.exists(mp):
                continue
            name = os.path.basename(d)
            rows = [r for r in csv.DictReader(open(mp)) if r.get("sec")]
            if not rows:
                continue
            dur = (sum(float(r["sec"]) for r in rows) if kind == "cifar" else float(rows[-1]["sec"]))
            end = os.path.getmtime(mp)
            if kind == "cifar":
                blk = block_of.get(name, "earlier work (before 2026-11-19)")
            else:
                blk = next((label for pre, label in C.SYNTH if name.startswith(pre)), "synthetic world (other)")
            t0, ns = starts.get(name, (None, 0))
            gap = ((end - t0) - dur) / 3600 if t0 is not None else float("nan")
            runs.append({"run": name, "block": blk, "kind": kind, "start": end - dur, "end": end, "dur_h": dur / 3600, "n_start_lines": ns, "gap_h": gap, "occ_h": 0.0, "peak": 1})
    return runs


def sweep(runs):
    """Fair-share occupancy: every elementary segment between two event times is divided among the runs active in it."""
    ev = sorted({r["start"] for r in runs} | {r["end"] for r in runs})
    order = sorted(range(len(runs)), key=lambda i: runs[i]["start"])
    active, ptr, union = set(), 0, 0.0
    for a, b in zip(ev, ev[1:]):
        while ptr < len(order) and runs[order[ptr]]["start"] <= a:
            active.add(order[ptr])
            ptr += 1
        active = {i for i in active if runs[i]["end"] > a}
        if active and b > a:
            k = len(active)
            union += (b - a) / 3600
            for i in active:
                runs[i]["occ_h"] += (b - a) / 3600 / k
                runs[i]["peak"] = max(runs[i]["peak"], k)
    return union


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def lock_summary(root, runs):
    p = os.path.join(root, "gpu3_lock_log.csv")
    if not os.path.exists(p):
        return ["no lock log yet"]
    rows = []
    for r in csv.DictReader(open(p)):
        try:
            if r.get("label") not in (None, "label") and r.get(None) is None:          # a row with more fields than the header has: the 7th is the priority (and nothing else)
                int(r["requested"]), int(r["acquired"]), int(r["released"])
                rows.append(r)
            elif r.get("label") not in (None, "label") and len(r.get(None) or []) == 1:
                int(r["requested"]), int(r["acquired"]), int(r["released"])
                rows.append(r)
        except (TypeError, ValueError):
            pass                                                                          # a malformed row (an early label with a comma) is skipped
    if not rows:
        return ["lock log empty"]
    held = sum(int(r["released"]) - int(r["acquired"]) for r in rows) / 3600
    wait = max(int(r["acquired"]) - int(r["requested"]) for r in rows) / 60
    rows.sort(key=lambda r: int(r["acquired"]))
    over = sum(1 for a, b in zip(rows, rows[1:]) if int(b["acquired"]) < int(a["released"]))
    return ["lock log: %d locked commands, %.2f h held in total, longest wait %.1f min, overlapping holders %d (must be 0), first %s, last %s" % (len(rows), held, wait, over, iso(int(rows[0]["acquired"])), iso(int(rows[-1]["released"])))]


def sampler_summary(root, runs, union_all):
    p = os.path.join(root, "gpu3_util.csv")
    if not os.path.exists(p):
        return ["no sampler record yet"]
    rows = []
    for r in csv.DictReader(open(p)):
        try:
            rows.append((int(r["utc_epoch"]), float(r["util_pct"]) if r["util_pct"] else float("nan"), int(r["n_procs"]) if r["n_procs"] else 0))
        except (ValueError, KeyError):
            pass
    if len(rows) < 3:
        return ["sampler record too short"]
    t0, t1 = rows[0][0], rows[-1][0]
    busy = sum(1 for r in rows if r[1] == r[1] and r[1] > 0) / len(rows)
    nproc = defaultdict(int)
    for r in rows:
        nproc[min(r[2], 4)] += 1
    # the reconstruction over the same window
    segs = sorted((max(r["start"], t0), min(r["end"], t1)) for r in runs if r["end"] > t0 and r["start"] < t1)
    cov, cur = 0.0, None
    for a, b in segs:
        if cur is None or a > cur[1]:
            if cur:
                cov += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        cov += cur[1] - cur[0]
    return ["sampler: %d samples from %s to %s (%.1f h); utilisation > 0 in %.0f%% of the samples; number of compute processes (0/1/2/3/4+): %s; reconstructed union of the runs inside the window: %.2f h"
            % (len(rows), iso(t0), iso(t1), (t1 - t0) / 3600, 100 * busy, "/".join(str(nproc[k]) for k in range(5)), cov / 3600)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    root = ap.parse_args().root
    runs = load_runs(root)
    union = sweep(runs)
    w = csv.writer(sys.stdout)
    w.writerow(["run", "block", "start_utc", "end_utc", "process_hours", "occupancy_hours", "peak_concurrent", "gap_vs_queue_log_h"])
    for r in sorted(runs, key=lambda r: r["start"]):
        w.writerow([r["run"], r["block"], iso(r["start"]), iso(r["end"]), "%.4f" % r["dur_h"], "%.4f" % r["occ_h"], r["peak"], "" if r["gap_h"] != r["gap_h"] else "%.3f" % r["gap_h"]])
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for r in runs:
        b = by[r["block"]]
        b[0] += 1
        b[1] += r["dur_h"]
        b[2] += r["occ_h"]
    proc = sum(r["dur_h"] for r in runs)
    lines = ["OCCUPANCY LEDGER of GPU 3 (reconstructed from metrics.csv times; one row per run in runs_core/occupancy_ledger.csv)",
             "runs: %d   process-runtime (sum of the per-process wall times): %.2f h   device occupancy (union of the intervals, every moment counted once): %.2f h   ratio %.2f" % (len(runs), proc, union, proc / union if union else float("nan")),
             "first start %s, last end %s, wall-clock span %.1f h, the device was occupied by this project in %.0f%% of it" % (iso(min(r["start"] for r in runs)), iso(max(r["end"] for r in runs)), (max(r["end"] for r in runs) - min(r["start"] for r in runs)) / 3600,
                                                                                                                              100 * union / ((max(r["end"] for r in runs) - min(r["start"] for r in runs)) / 3600)),
             "", "%-48s %5s %9s %9s" % ("block", "runs", "process_h", "occupancy_h")]
    for b in sorted(by, key=lambda k: -by[k][2]):
        lines.append("%-48s %5d %9.2f %9.2f" % (b, by[b][0], by[b][1], by[b][2]))
    lines.append("%-48s %5d %9.2f %9.2f" % ("TOTAL", len(runs), proc, sum(v[2] for v in by.values())))
    big = sorted((r for r in runs if r["gap_h"] == r["gap_h"]), key=lambda r: -abs(r["gap_h"]))[:6]
    lines += ["", "largest differences between the queue-log start and the reconstructed start (h; interrupted-and-resumed runs, runs started by hand, or runs of an earlier queue): " + ", ".join("%s %+.2f" % (r["run"], r["gap_h"]) for r in big)]
    hist = defaultdict(int)
    for r in runs:
        hist[min(r["peak"], 5)] += 1
    lines.append("runs by the largest number of runs that were active at the same time during them (1/2/3/4/5+): " + "/".join(str(hist[k]) for k in range(1, 6)))
    lines += lock_summary(root, runs) + sampler_summary(root, runs, union)
    text = "\n".join(lines)
    sys.stderr.write(text + "\n")
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    open(os.path.join(root, "runs_core", "occupancy_summary.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
