"""Cost ledger of the physical GPU time of every training run (server, read-only).   python cost_ledger.py > runs_core/cost_ledger.csv

One row per run directory under runs/ that has a metrics.csv: block (from the job file that lists it), condition (the run name without the seed), seed, epochs logged,
training hours (the sum of the per-epoch wall times in metrics.csv, one training process at a time on one A40; the evaluation of other checkpoints shares the GPU
during part of this time, so the figure is an upper bound of exclusive GPU time), status (finished = game.pt and readouts.json; trained = game.pt only; partial).
There is no batch scheduler on this machine: the 'job id' is the run name, the GPU is physical GPU 3, one process at a time (block RS, 2026-12-06, ran on physical GPU 2: GPU 3 reported 'busy or unavailable' that day).
Populations (train_population.py) have per-agent directories: the run directory's own metrics.csv is used.
"""
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# NAME CLASH (found 2026-11-21): block F (planted tag, 2026-11-20) and block F1 (quantised-SimCLR capacity profile, 2026-11-21 04:43 UTC) both wrote jobs_f1.txt / names_f1.txt, so the block-F lists
# were overwritten on both machines.  The original files are restored byte for byte (SHA-256 3ff473fd... and 75517f9c..., from the 2026-11-21 00:33 UTC snapshot) as jobs_ftag.txt / names_ftag.txt;
# jobs_f1.txt and names_f1.txt now belong to block F1 (chain_wave3b.sh reads them), and chain_f.sh, the finished chain of block F, still names the old file.  No result file was affected.
BLOCKS = [("jobs_d1.txt", "D1 crop-only seeds 2-4 (2026-11-19)"), ("jobs_c2.txt", "SimCLR baselines (2026-11-19)"), ("jobs_e1.txt", "E colour-only policy"),
          ("jobs_ftag.txt", "F planted tag"), ("jobs_l1.txt", "L ladder"), ("jobs_x1.txt", "X heterogeneous parties"), ("jobs_t1.txt", "T tag replication"),
          ("jobs_p1.txt", "C population"), ("jobs_h1.txt", "H SimCLR 7 bits"), ("jobs_g1.txt", "G five-seed table"),
          ("jobs_f1.txt", "F1 quantised SimCLR profile (2026-11-21)"), ("jobs_l2.txt", "L2 factorial ladder (2026-11-21)"), ("jobs_t9.txt", "T9 clean tag against colour (2026-11-21)"),
          ("jobs_dr1.txt", "DR dose-response (2026-11-21)"), ("jobs_opt1.txt", "OPT optimisation diagnostics (2026-11-21)"), ("jobs_k100.txt", "K100 CIFAR-100 interaction (2026-11-21)"), ("jobs_f2.txt", "F2 temperature-matched SimCLR profile (2026-11-22)"), ("jobs_cu.txt", "CU augmentation curriculum on CIFAR-10 (2026-11-24)"), ("jobs_cub.txt", "CUb curriculum with a restarted learning rate (2026-11-26)"), ("jobs_cb.txt", "CB codebook use moved by the balance weight (2026-11-27)"), ("jobs_lg_curr.txt", "LG longitudinal snapshots (2026-11-28)"), ("jobs_lg_const.txt", "LG longitudinal snapshots (2026-11-28)"), ("jobs_bt.txt", "BT timing of the usage-balance weight (2026-12-01)"), ("jobs_bw.txt", "BW window of a late balance push (2026-12-03)"), ("jobs_rs.txt", "RS learning-rate restart under the strong balance weight (2026-12-05)")]
SYNTH = [("pilot_", "E0 synthetic pilot (2026-11-21)"), ("syn_", "E1 synthetic world (2026-11-21)"), ("rn_", "E1 synthetic world (2026-11-21)"), ("syn2_", "E2 synthetic world (2026-11-21)"), ("syn3_", "E3 synthetic world (2026-11-21)"), ("syn4_", "E4 synthetic world (2026-11-21)"),
         ("syn5_", "E5 synthetic world (2026-11-21)"), ("syn6_", "E6 synthetic world (2026-11-22)"), ("syn7p_", "E7 pilot (2026-11-23)"), ("syn7_", "E7 capacity edge (2026-11-23)"), ("syn8b_", "E8b readability dose-response (2026-11-23)"), ("syn8_", "E8 initialisation interventions (2026-11-23)"), ("syn9_", "E9 curriculum and resets (2026-11-23)"), ("syn11_", "E11 price of readability (2026-11-27)"), ("syn12_", "E12 filling the codebook (2026-11-28)"), ("syn13_", "E13 held-out competitor configuration (2026-11-28)"), ("syn14_", "E14 two fillings of the codebook (2026-11-28)"), ("syn9b_", "E9b restarted-schedule curriculum (2026-11-24)"), ("syn10_", "E10 revival of unused symbols (2026-11-26)"), ("syn10b_", "E10b competitors-first ceiling (2026-11-27)")]


def main():
    block_of = {}
    for fn, label in BLOCKS:
        path = os.path.join(HERE, fn)
        if os.path.exists(path):
            for line in open(path):
                line = line.strip()
                if line and not line.startswith("#"):
                    block_of[line.split()[0]] = label
    w = csv.writer(sys.stdout)
    w.writerow(["run", "block", "condition", "seed", "epochs_logged", "train_hours", "status", "gpu", "job_id"])
    totals = {}
    for d in sorted(glob.glob(os.path.join(HERE, "runs", "*"))):
        mp = os.path.join(d, "metrics.csv")
        if not os.path.exists(mp):
            continue
        name = os.path.basename(d)
        rows = [r for r in csv.DictReader(open(mp)) if r.get("sec")]
        hours = sum(float(r["sec"]) for r in rows) / 3600
        m = re.match(r"^(.*)_s(\d+)$", name)
        cond, seed = (m.group(1), m.group(2)) if m else (name, "")
        done = os.path.exists(os.path.join(d, "game.pt")) or os.path.exists(os.path.join(d, "agent0", "game.pt"))
        ro = os.path.exists(os.path.join(d, "readouts.json")) or os.path.exists(os.path.join(d, "agent0", "readouts.json"))
        status = "finished" if done and ro else ("trained" if done else "partial")
        blk = block_of.get(name, "earlier work (before 2026-11-19)")
        totals[blk] = totals.get(blk, 0.0) + hours
        w.writerow([name, blk, cond, seed, len(rows), "%.3f" % hours, status, "A40 physical GPU 2 (block RS)" if name.startswith("rs_V128_") else "A40 physical GPU 3", name])
    # the synthetic worlds: runs_synth/<name>/, metrics.csv holds the cumulative wall time (column sec, every 100 steps); the evaluation probes run on the CPU and are not counted
    for d in sorted(glob.glob(os.path.join(HERE, "runs_synth", "*"))):
        mp = os.path.join(d, "metrics.csv")
        if not os.path.exists(mp):
            continue
        name = os.path.basename(d)
        rows = [r for r in csv.DictReader(open(mp)) if r.get("sec")]
        hours = float(rows[-1]["sec"]) / 3600 if rows else 0.0
        m = re.match(r"^(.*)_s(\d+)$", name)
        cond, seed = (m.group(1), m.group(2)) if m else (name, "")
        status = "finished" if os.path.exists(os.path.join(d, "eval.json")) else "partial"
        blk = next((label for pre, label in SYNTH if name.startswith(pre)), "synthetic world (other)")
        totals[blk] = totals.get(blk, 0.0) + hours
        w.writerow([name, blk, cond, seed, len(rows), "%.3f" % hours, status, "A40 physical GPU 3 (shared with the CIFAR queue)", name])
    sys.stderr.write("training hours by block:\n" + "\n".join("  %-42s %7.2f" % kv for kv in sorted(totals.items())) + "\n  %-42s %7.2f\n" % ("TOTAL", sum(totals.values())))


if __name__ == "__main__":
    main()
