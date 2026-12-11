"""Inventory of every run directory (server side): files, sizes, modification times, SHA-256 of the small result files and, with
HASH_CKPT=1, of game.pt; a summary of args.json, metrics.csv and readouts.json.  Writes runs_core/inventory_server.json.
    HASH_CKPT=1 nice -n 19 ionice -c3 python inventory_server.py
The Mac side (audit_inventory.py) classifies the runs as VERIFIED / RUNNING / PENDING / INVALID."""
import csv
import glob
import hashlib
import json
import os
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SMALL = {"args.json", "readouts.json", "metrics.csv", "attributes.json", "bitstats.json", "symstats.json", "symbol_entropy.json"}
TREES = ("runs", "runs_core", "runs_pilot", "runs_tune", "runs_tune2", "runs_smoke", "runs_ab")


def sha(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    hash_ckpt = os.environ.get("HASH_CKPT") == "1"
    out = {"generated_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "runs": {}}
    for tree in TREES:
        for d in sorted(glob.glob(os.path.join(ROOT, tree, "*"))):
            if not os.path.isdir(d):
                continue
            rec = {"tree": tree, "files": {}}
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if not os.path.isfile(p):
                    continue
                st = os.stat(p)
                rec["files"][f] = {"size": st.st_size, "mtime": int(st.st_mtime)}
                if f in SMALL or f.endswith("_feats.pt") or (hash_ckpt and f == "game.pt"):
                    rec["files"][f]["sha256"] = sha(p)
            try:
                a = json.load(open(os.path.join(d, "args.json")))
                rec["args"] = {k: a.get(k) for k in ("mode", "vocab", "msg_dim", "emit", "tau", "balance", "balance_mode", "quant", "aug",
                                                     "epochs", "seed", "n_cand", "n_symbols", "head", "bit_embed", "temperature", "bits",
                                                     "batch_size", "lr", "wd", "fast", "dataset")}
            except (OSError, ValueError):
                rec["args"] = None
            try:
                rows = [r for r in csv.DictReader(open(os.path.join(d, "metrics.csv"))) if r.get("epoch", "").isdigit()]
                rec["metrics"] = {"epochs_logged": len(rows), "last_epoch": int(rows[-1]["epoch"]) if rows else None,
                                  "hours": sum(float(r["sec"]) for r in rows if r.get("sec")) / 3600.0}
            except (OSError, ValueError, KeyError):
                rec["metrics"] = None
            try:
                r = json.load(open(os.path.join(d, "readouts.json")))
                rec["readouts"] = {"sender_linear": r["sender"]["linear"]["acc"], "untrained": r.get("untrained")}
            except (OSError, ValueError, KeyError):
                rec["readouts"] = None
            out["runs"]["%s/%s" % (tree, os.path.basename(d))] = rec
    os.makedirs(os.path.join(ROOT, "runs_core"), exist_ok=True)
    with open(os.path.join(ROOT, "runs_core", "inventory_server.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("inventory of %d run directories written" % len(out["runs"]))


if __name__ == "__main__":
    main()
