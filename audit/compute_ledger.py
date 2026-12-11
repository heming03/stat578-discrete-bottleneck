"""Block-level compute ledger: two hours columns per block, beside the registry's estimate.   python audit/compute_ledger.py [per-run ledger csv] [occupancy ledger csv]

training_hours = PROCESS-RUNTIME: the summed wall time of every training process (audit/cost_ledger_<date>.csv, written by game/cost_ledger.py on the compute machine, read-only: the summed per-epoch wall time
of a run, or for the synthetic worlds the logged wall time).  Several chains shared the one GPU, and a process that shares the GPU needs more wall time for the same work, so this sum counts some device time twice.
device_occupancy_hours = PHYSICAL-DEVICE OCCUPANCY: audit/occupancy_ledger_<date>.csv (game/occupancy_ledger.py): every run is placed on the time axis at the end of its metrics.csv and every moment of device time
is divided among the runs that were active in it, so the TOTAL is the length of the union of the runs' intervals (the time the device was in use by this project).  The occupancy hours of a block depend on what ran
beside it.  Evaluations and probes (1-2 minutes per run), smoke tests and the early pilot runs of the synthetic world (about 0.2 h) are in neither column.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# ledger block label -> registry id (a label without an entry keeps its own name)
REGISTRY_ID = {"D1 crop-only seeds 2-4 (2026-11-19)": "GATE1", "SimCLR baselines (2026-11-19)": "GATE1", "E colour-only policy": "E", "F planted tag": "F", "L ladder": "L", "X heterogeneous parties": "X",
               "T tag replication": "T", "C population": "C", "H SimCLR 7 bits": "H", "G five-seed table": "G", "F1 quantised SimCLR profile (2026-11-21)": "F1", "L2 factorial ladder (2026-11-21)": "L2",
               "T9 clean tag against colour (2026-11-21)": "T9", "DR dose-response (2026-11-21)": "DR", "OPT optimisation diagnostics (2026-11-21)": "OPT", "E1 synthetic world (2026-11-21)": "E1",
               "E2 synthetic world (2026-11-21)": "E2", "E3 synthetic world (2026-11-21)": "E3", "E4 synthetic world (2026-11-21)": "E4", "E5 synthetic world (2026-11-21)": "E5",
               "K100 CIFAR-100 interaction (2026-11-21)": "K100", "F2 temperature-matched SimCLR profile (2026-11-22)": "F2", "E6 synthetic world (2026-11-22)": "E6", "E7 pilot (2026-11-23)": "E7", "E8 initialisation interventions (2026-11-23)": "E8", "E8b readability dose-response (2026-11-23)": "E8b", "E9 curriculum and resets (2026-11-23)": "E9", "E0 synthetic pilot (2026-11-21)": "E1", "E7 capacity edge (2026-11-23)": "E7", "E9b restarted-schedule curriculum (2026-11-24)": "E9b", "CU augmentation curriculum on CIFAR-10 (2026-11-24)": "CU",
               "E10 revival of unused symbols (2026-11-26)": "E10", "E10b competitors-first ceiling (2026-11-27)": "E10b", "E11 price of readability (2026-11-27)": "E11", "E12 filling the codebook (2026-11-28)": "E12", "E13 held-out competitor configuration (2026-11-28)": "E13", "E14 two fillings of the codebook (2026-11-28)": "E14", "CUb curriculum with a restarted learning rate (2026-11-26)": "CUb", "CB codebook use moved by the balance weight (2026-11-27)": "CB", "LG longitudinal snapshots (2026-11-28)": "LG", "BT timing of the usage-balance weight (2026-12-01)": "BT", "BW window of a late balance push (2026-12-03)": "BW", "RS learning-rate restart under the strong balance weight (2026-12-05)": "RS"}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(HERE, "cost_ledger_20*.csv")))[-1]
    occ_src = sys.argv[2] if len(sys.argv) > 2 else (sorted(glob.glob(os.path.join(HERE, "occupancy_ledger_20*.csv")))[-1:] or [None])[0]
    occ = defaultdict(float)
    if occ_src:
        for r in csv.DictReader(open(occ_src)):
            occ[r["block"]] += float(r["occupancy_hours"])
    reg = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "EXPERIMENT_REGISTRY.csv")))}
    runs, hours, done = defaultdict(int), defaultdict(float), defaultdict(int)
    for r in csv.DictReader(open(src)):
        b = r["block"]
        runs[b] += 1
        hours[b] += float(r["train_hours"])
        done[b] += r["status"] in ("finished", "trained")
    with open(os.path.join(ROOT, "COMPUTE_LEDGER.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "registry_id", "runs_in_ledger", "runs_finished_or_trained", "training_hours", "device_occupancy_hours", "registry_estimate_or_note", "source_ledger"])
        for b in sorted(runs, key=lambda k: (-hours[k], k)):
            rid = REGISTRY_ID.get(b, "")
            w.writerow([b, rid, runs[b], done[b], "%.2f" % hours[b], "%.2f" % occ[b] if occ_src else "", reg.get(rid, {}).get("gpu_hours_estimate_or_actual", ""), "%s + %s" % (os.path.basename(src), os.path.basename(occ_src)) if occ_src else os.path.basename(src)])
        w.writerow(["TOTAL", "", sum(runs.values()), sum(done.values()), "%.2f" % sum(hours.values()), "%.2f" % sum(occ.values()) if occ_src else "",
                    "training_hours = sum of process wall times (counts device time twice where chains overlapped); device_occupancy_hours = length of the union of the run intervals (every moment once)", os.path.basename(src)])
    print("wrote COMPUTE_LEDGER.csv from %s: %d runs, %.2f process-hours, %.2f device-occupancy hours" % (os.path.basename(src), sum(runs.values()), sum(hours.values()), sum(occ.values())))


if __name__ == "__main__":
    main()
