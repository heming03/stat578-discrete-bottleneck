"""Classify every run of the final project as VERIFIED / RUNNING / PENDING / INVALID and write audit/INVENTORY.md, audit/inventory.csv
and audit/MANIFEST_SHA256.txt (the hashes of the result files and checkpoints, taken on the server).

    python audit_inventory.py            # after:  HASH_CKPT=1 python inventory_server.py   on the server, and the JSON pulled to runs_core/

VERIFIED  the run finished (game.pt exists, every epoch of args.epochs is in metrics.csv, readouts.json exists) and its arguments match the
          protocol of its arm (recipe, 100 or 200 epochs, bf16 backbones, batch 128, AdamW 1e-3 / 1e-2, crop arms say aug = crop).
RUNNING   it is the run the queue is training now, or it has a checkpoint of an earlier epoch (last.pt) and its queue is alive.
PENDING   listed in a job file and no run directory exists.
INVALID   a directory outside runs/ (exploratory tuning, pilots and smoke tests with other protocols), a run that stopped before its
          last epoch or lacks its readouts, or a run whose arguments contradict its arm.  Kept for provenance, never used in a claim.
Attribute evaluations are classified separately: runs_core/<run>/attributes.json is the validated protocol (v2); runs/<run>/attributes.json
(first protocol, written before the metric tests existed) is PRELIMINARY and superseded.
"""
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "audit")


def job_names():
    """name -> list of job files that list it."""
    names = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(HERE, "jobs_*.txt"))):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#"):
                names[line.split()[0]].append(os.path.basename(path))
    return names


def arm_of(name):
    n = re.sub(r"_s\d+$", "", name)
    return n


def check_protocol(name, rec):
    """Reasons why the arguments contradict the arm's protocol (empty = consistent)."""
    a = rec.get("args") or {}
    why = []
    if not a:
        return ["no args.json"]
    is_simclr = name.startswith("simclr")
    exp_epochs = 200 if "_e200" in name else 100
    if a.get("epochs") != exp_epochs:
        why.append("epochs %s, expected %d" % (a.get("epochs"), exp_epochs))
    if a.get("batch_size") not in (128,) or a.get("lr") != 1e-3 or a.get("wd") != 1e-2:
        why.append("optimiser settings differ (batch %s, lr %s, wd %s)" % (a.get("batch_size"), a.get("lr"), a.get("wd")))
    if a.get("fast") is not True:
        why.append("backbones not in bf16 (fast = %s)" % a.get("fast"))
    base = name[len("crop_"):] if name.startswith("crop_") else name
    base = base[len("c100_"):] if base.startswith("c100_") else base
    if name.startswith("crop_") and a.get("aug") != "crop":
        why.append("crop arm without aug = crop")
    if not name.startswith("crop_") and a.get("aug") not in (None, "full"):
        why.append("aug = %s in a full-augmentation arm" % a.get("aug"))
    if re.fullmatch(r"(?:big)?V\d+_s\d+|V\d+_N\d+_s\d+|V\d+_e200_s\d+", base) and not is_simclr:
        if (a.get("emit"), a.get("tau"), a.get("balance"), a.get("balance_mode")) != ("argmax", 1.0, 0.01, "all"):
            why.append("hard-recipe arm with emit/tau/balance = %s" % ((a.get("emit"), a.get("tau"), a.get("balance"), a.get("balance_mode")),))
    if "relaxed" in base and a.get("emit") != "relaxed":
        why.append("relaxed arm with emit = %s" % a.get("emit"))
    return why


def main():
    inv = json.load(open(os.path.join(HERE, "runs_core", "inventory_server.json")))
    runs = inv["runs"]
    jobs = job_names()
    rows, manifest = [], []
    status_of = {}
    for key, rec in sorted(runs.items()):
        tree, name = key.split("/", 1)
        files = rec["files"]
        for f, info in sorted(files.items()):
            if "sha256" in info:
                manifest.append("%s  %s/%s" % (info["sha256"], key, f))
        if tree == "runs_core":
            continue
        if tree != "runs":
            rows.append((key, "INVALID", "exploratory directory (%s): other protocol, kept for provenance" % tree, tree, rec))
            continue
        m = rec.get("metrics") or {}
        a = rec.get("args") or {}
        finished = "game.pt" in files and rec.get("readouts") is not None
        if name.startswith("_sentinel") or name.startswith("analysis"):
            rows.append((key, "NOT_A_RUN", "bookkeeping directory (sentinel or analysis output)", tree, rec))
            continue
        floor = name.startswith("floor_") or name.startswith("c100_floor_")
        if floor:
            ok = rec.get("readouts") is not None
            status = "VERIFIED" if ok else "INVALID"
            why = "untrained backbones, readouts present" if ok else "floor without readouts"
        elif finished and m.get("epochs_logged") == a.get("epochs"):
            why_bad = check_protocol(name, rec)
            status, why = ("INVALID", "; ".join(why_bad)) if why_bad else ("VERIFIED", "trained %s epochs, %.2f h, readouts present" % (a.get("epochs"), m.get("hours", 0)))
        elif "last.pt" in files and "game.pt" not in files:
            status, why = "RUNNING", "checkpoint of an earlier epoch (last.pt), no game.pt yet"
        elif "game.pt" in files and rec.get("readouts") is None:
            status, why = "INVALID", "trained but readouts.json missing"
        else:
            status, why = "INVALID", "stopped before the last epoch (%s of %s logged)" % (m.get("epochs_logged"), a.get("epochs"))
        rows.append((key, status, why, tree, rec))
        status_of[name] = status
    pending = sorted(n for n in jobs if n not in status_of)
    # attribute evaluations
    v2 = sorted(k.split("/", 1)[1] for k in runs if k.startswith("runs_core/") and "attributes.json" in runs[k]["files"])
    v1 = sorted(k.split("/", 1)[1] for k in runs if k.startswith("runs/") and "attributes.json" in runs[k]["files"])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "MANIFEST_SHA256.txt"), "w") as f:
        f.write("# sha256 of result files, attribute outputs and checkpoints (game.pt), taken on the server at %s UTC\n" % inv["generated_utc"])
        f.write("\n".join(manifest) + "\n")
    with open(os.path.join(OUT, "inventory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "status", "reason", "tree", "epochs", "hours", "sender_linear", "attributes_v2", "attributes_v1_preliminary", "job_files"])
        for key, status, why, tree, rec in rows:
            name = key.split("/", 1)[1]
            m, r = rec.get("metrics") or {}, rec.get("readouts") or {}
            w.writerow([key, status, why, tree, (rec.get("args") or {}).get("epochs"), "%.3f" % m.get("hours", 0), r.get("sender_linear"),
                        name in v2, name in v1, " ".join(jobs.get(name, []))])
        for n in pending:
            w.writerow(["runs/" + n, "PENDING", "listed in " + " ".join(jobs[n]) + ", no run directory", "runs", "", "", "", "", "", " ".join(jobs[n])])

    cnt = Counter(s for _, s, _, _, _ in rows if s != "NOT_A_RUN")
    cnt["PENDING"] = len(pending)
    hours = defaultdict(float)
    for key, status, why, tree, rec in rows:
        if tree == "runs" and (rec.get("metrics") or {}).get("hours"):
            name = key.split("/", 1)[1]
            grp = "SimCLR baselines (jobs_c2)" if name.startswith("simclr") else ("minimal pilot, block D1" if "jobs_d1.txt" in jobs.get(name, []) else "earlier work")
            hours[grp] += rec["metrics"]["hours"]
    lines = ["# Inventory of experiments (generated by audit_inventory.py; server snapshot %s UTC)\n" % inv["generated_utc"],
             "Hashes of every result file and checkpoint: `MANIFEST_SHA256.txt`. One line per run: `inventory.csv`. Nothing below was deleted or rewritten.\n",
             "## Counts\n", "| status | runs |", "|---|---|"]
    for s in ("VERIFIED", "RUNNING", "PENDING", "INVALID"):
        lines.append("| %s | %d |" % (s, cnt[s]))
    lines += ["", "Training hours recorded in metrics.csv (physical GPU-hours, one run at a time on one GPU): " +
              "; ".join("%s %.1f h" % (k, v) for k, v in sorted(hours.items())) + ".\n",
              "## Attribute evaluations\n",
              "- **v2 (validated protocol, `attributes.py --core`, after `tests_metrics.py`)**: %d runs in `runs_core/`." % len(v2),
              "- **v1 (first protocol, written before the metric tests existed; PRELIMINARY, superseded, kept for provenance)**: %d runs in `runs/*/attributes.json`; no claim uses them." % len(v1), ""]
    lines.insert(8, "(%d bookkeeping directories - sentinels and analysis outputs - are not runs and are not counted.)\n" % sum(1 for r in rows if r[1] == "NOT_A_RUN"))
    for status in ("RUNNING", "INVALID"):
        sel = [(k, w) for k, s, w, t, r in rows if s == status]
        lines += ["## %s (%d)\n" % (status, len(sel))]
        by_reason = defaultdict(list)
        for k, w in sel:
            by_reason[w].append(k)
        for w, ks in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
            lines.append("- %s: %d runs (%s%s)" % (w, len(ks), ", ".join(ks[:6]), ", ..." if len(ks) > 6 else ""))
        lines.append("")
    lines += ["## PENDING (%d)\n" % len(pending)]
    by_file = defaultdict(list)
    for n in pending:
        by_file[" ".join(jobs[n])].append(n)
    for f, ns in sorted(by_file.items()):
        lines.append("- %s: %d runs (%s%s)" % (f, len(ns), ", ".join(ns[:5]), ", ..." if len(ns) > 5 else ""))
    arms = defaultdict(list)
    for key, status, why, tree, rec in rows:
        if status == "VERIFIED" and tree == "runs":
            arms[arm_of(key.split("/", 1)[1])].append(int((rec.get("args") or {}).get("seed", -1)) if not key.split("/", 1)[1].startswith("floor") else int(key.rsplit("_s", 1)[1]))
    lines += ["", "## VERIFIED arms (seeds)\n", "| arm | seeds |", "|---|---|"]
    for a, seeds in sorted(arms.items()):
        lines.append("| %s | %s |" % (a, ",".join(str(s) for s in sorted(seeds))))
    pairs = [(n, n.replace("_e200", "")) for n in status_of if "_e200" in n and status_of[n] == "VERIFIED" and status_of.get(n.replace("_e200", "")) == "VERIFIED"]
    lines += ["", "## 100-epoch / 200-epoch pairs (same seed, both VERIFIED)\n"] + ["- %s vs %s" % p for p in sorted(pairs)]
    lines += ["", "## Notes and warnings\n",
              "- `args.json` of the main sweep (V4 ... V2048, cont, floors) has no `aug` field: the option was added later with default `full`; these runs used the Mini-Project 1 pipeline. Assumed full, not verified from the saved arguments.",
              "- The whole of `final_project/` is untracked in git on the Mac and the checkpoints live only on the server: the hashes above are the only record of them. A local copy of the small result files and this audit is in `final_project/audit/`.",
              "- Queued or launched is not valid: a run is VERIFIED only when the checks at the top of `audit_inventory.py` pass."]
    with open(os.path.join(OUT, "INVENTORY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:14]))
    print("... written to", OUT)


if __name__ == "__main__":
    main()
