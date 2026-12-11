"""Audit of the 5,000-image BACKBONE re-identification metric ('reid' of attributes.json; report/REPORT_NOTES.md, outcome of block R, R2).

    python reid_audit.py --names core_names_reid.txt --out runs_core/reid_audit.json > runs_core/reid_audit_report.txt

What the metric is (read from attributes.py / attr_lib.py, and checked here):
  * the features are the 512-d BACKBONE outputs of one agent (Sender or Receiver), not a message; no symbol, no message embedding and no Receiver head enters;
  * gallery and queries are the first 5,000 CIFAR-10 test images, two independent augmented views of each; query i is view 1 of image i, the gallery is view 2 of
    all 5,000 images; a query scores a hit when its own image's view 2 is among the k most cosine-similar gallery rows after centring and L2 normalisation;
  * therefore the hard-message bound  accuracy <= A(V, N) <= min(1, V/N)  (a statement about identifying a target from ONE hard symbol) does not apply to it, and
    its values (0.015 at V = 4, 0.527 at V = 2048) are not comparable with the message-based accuracy among 5,000 candidates (audit_bounds.py checks that one).
What this script verifies, per checkpoint:
  (1) the stored value is reproduced (same checkpoint, same fixed view draw);
  (2) the old rule (ties count for the partner) and the tie-aware rule of attr_lib.reid agree, i.e. no stored result depended on tie handling; the number of
      query rows with a tie within 1e-6 of the true partner is reported;
  (3) the value is stable across independent draws of the augmented views (mean and range over DRAWS draws), so that it is a property of the checkpoint and not of
      one random draw.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import attr_lib as A
import attributes as AT
import cifar_data
import tagdata
from device import pick_device
from game import MP1_DATA, build_game, require_one_gpu

DRAWS = (AT.PROBE_SEED, 1, 2, 3)          # the first is the fixed draw of attributes.py


def draw_views(aug, root, workers, seed):
    ds = cifar_data.get_ssl_dataset("cifar10", root, train=False, aug=aug)
    torch.manual_seed(seed)
    pairs = [(a, b) for (a, b), _ in DataLoader(Subset(ds, range(AT.N_INSTANCE)), batch_size=500, shuffle=False, num_workers=workers)]
    return [torch.cat(v) for v in zip(*pairs)]


def tie_rows(fa, fb):
    a, b = A.center_normalise(fa.float(), fb.float())
    sim = a @ b.T
    d = sim.diag().unsqueeze(1)
    return int((((sim - d).abs() <= A.TIE_TOL).sum(1) > 1).sum().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", required=True, help="file with one run name per line (runs/<name>/game.pt)")
    p.add_argument("--aug", default="full")
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs_core/reid_audit.json")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    here = os.path.dirname(os.path.abspath(__file__))
    main_dir = os.environ.get("MAIN_DIR", here)        # where runs/ and runs_core/ live (the dev copy of the code can read the main directory)
    names = [l.strip() for l in open(args.names) if l.strip() and not l.startswith("#")]
    cache = {d: draw_views(args.aug, args.data, args.workers, d) for d in DRAWS}
    out = {"aug": args.aug, "draws": list(DRAWS), "runs": {}}
    for name in names:
        ck_path = os.path.join(main_dir, "runs", name, "game.pt")
        if not os.path.exists(ck_path):
            print("%s: no checkpoint, skipped" % name)
            continue
        ck = torch.load(ck_path, map_location=device)
        model = build_game(ck["cfg"]).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        tagdata.set_tag(ck["args"].get("tag_bits", 0), ck["args"].get("tag_seed", 0), bool(ck["args"].get("tag_shared", 1)))
        stored = None
        sp = os.path.join(main_dir, "runs_core", name, "attributes.json")
        if os.path.exists(sp):
            stored = json.load(open(sp))
        rec = {}
        for who in ("sender", "receiver"):
            net = getattr(model, who)
            per = []
            for d in DRAWS:
                v1, v2 = cache[d]
                fa, fb = AT.encode(net, v1, device), AT.encode(net, v2, device)
                strict, aware = A.reid(fa, fb, strict=True), A.reid(fa, fb)
                per.append({"draw": d, "strict_top1": strict[1], "aware_top1": aware[1], "strict_top5": strict[5], "aware_top5": aware[5], "tie_rows": tie_rows(fa, fb)})
            r = {"draws": per, "stored_top1": None if stored is None else stored[who]["reid"].get(args.aug, {}).get("top1"),
                 "mean_top1": float(np.mean([q["aware_top1"] for q in per])), "min_top1": float(min(q["aware_top1"] for q in per)),
                 "max_top1": float(max(q["aware_top1"] for q in per)), "max_tie_rows": max(q["tie_rows"] for q in per)}
            r["reproduces_stored"] = None if r["stored_top1"] is None else abs(r["stored_top1"] - per[0]["strict_top1"]) < 2e-3
            r["max_rule_difference"] = max(max(abs(q["strict_top1"] - q["aware_top1"]), abs(q["strict_top5"] - q["aware_top5"])) for q in per)
            r["rules_agree"] = r["max_rule_difference"] <= 5e-4          # at most two query rows of 5,000
            rec[who] = r
        out["runs"][name] = rec
        s = rec["sender"]
        print("%-22s sender: stored %s | fixed draw strict %.4f aware %.4f | mean over %d draws %.4f [%.4f, %.4f] | tie rows %d | reproduces %s | rules agree %s" % (
            name, "%.4f" % s["stored_top1"] if s["stored_top1"] is not None else "-", s["draws"][0]["strict_top1"], s["draws"][0]["aware_top1"], len(DRAWS), s["mean_top1"],
            s["min_top1"], s["max_top1"], s["max_tie_rows"], s["reproduces_stored"], s["rules_agree"]), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    bad = [n for n, r in out["runs"].items() if not r["sender"]["rules_agree"] or r["sender"]["reproduces_stored"] is False]
    print("\nchecked %d checkpoints; stored value not reproduced or tie rule mattered: %s" % (len(out["runs"]), bad if bad else "none"))


if __name__ == "__main__":
    main()
