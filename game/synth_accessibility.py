"""Initial accessibility of the five factors in the Sender backbone: the manipulation check of block E2 (report/MECHANISM_EXPERIMENTS.md).

    python synth_accessibility.py --contrast 0.25 --seeds 100,101,102 --out FILE          # calibration on pilot seeds: no run directory needed
    python synth_accessibility.py --runs runs_synth/syn2_cs_V4_bg25_s0 ... --out FILE     # the seeds and the contrast of finished runs

Rebuilds the UNTRAINED game as train_synth.py does (same seed, same configuration, the background contrast of the run), computes the Sender features of 6,000 clean latent states and reports, per factor,
  share  the fraction of the total variance of the features that lies between the factor's values, trace(B_j) / trace(T): how much of what the initial network 'sees' varies with the factor (salience)
  bits   the linear-probe bits (synth_eval.probe_all, the probe of the dynamics at step 0): how much of the factor a linear read-out can extract (accessibility)
The evaluation states are drawn on the CPU here (train_synth.py draws them on its device), so the numbers are the same in distribution, not state by state; with 6,000 states the chance level of 'share' is below 0.003.
"""
import argparse
import json
import os

import torch

import synth_data as S
import synth_eval as E

N = 6000


def variance_share(feat, f):
    """feat (n, d) float, f (n, 5) integer factor values -> {factor: trace of the between-value covariance / trace of the total covariance of the features}."""
    feat = feat.double()
    mu = feat.mean(0)
    total = float(((feat - mu) ** 2).sum())
    out = {}
    for j, name in enumerate(S.FACTORS):
        between = 0.0
        for v in range(S.SIZE_LIST[j]):
            m = f[:, j] == v
            nv = int(m.sum())
            if nv:
                between += nv * float(((feat[m].mean(0) - mu) ** 2).sum())
        out[name] = between / total if total > 0 else 0.0
    return out


def untrained_report(cfg, contrast, seed, n=N):
    from game import Game, set_seed                      # imports torchvision: the server copy of the code
    S.set_bg_contrast(contrast)
    set_seed(seed)
    model = Game(cfg["mode"], cfg["vocab"], cfg["msg_dim"], cfg["tau"], cfg["temperature"], cfg["emit"], cfg["balance"], cfg["balance_mode"], quant=cfg["quant"], arch=cfg["arch"])
    f, x = E.eval_set("cpu", n=n)
    out = {}
    for side in ("sender", "receiver"):
        h = E.features(getattr(model, side), x)
        probe = E.probe_all(h, f)
        out[side] = {"share": variance_share(h, f), "bits": {k: v["bits"] for k, v in probe.items()}}
    S.set_bg_contrast(1.0)
    return out


DEFAULT_CFG = {"mode": "discrete", "vocab": 8, "msg_dim": 128, "tau": 1.0, "temperature": 0.1, "emit": "argmax", "balance": 0.01, "balance_mode": "all", "quant": "none", "arch": "small"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contrast", type=float, nargs="*", default=None, help="calibration: background contrasts to try")
    p.add_argument("--seeds", default="100,101,102")
    p.add_argument("--runs", nargs="*", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    if a.runs:
        for r in a.runs:
            args = json.load(open(os.path.join(r, "args.json")))
            cfg = {k: args[k] for k in DEFAULT_CFG}
            rec = untrained_report(cfg, float(args.get("bg_contrast", 1.0)), int(args["seed"]))
            rows.append(dict(run=os.path.basename(r.rstrip("/")), contrast=float(args.get("bg_contrast", 1.0)), seed=int(args["seed"]), **rec))
    else:
        for c in a.contrast or [1.0]:
            for s in [int(t) for t in a.seeds.split(",")]:
                rows.append(dict(run="calibration", contrast=c, seed=s, **untrained_report(DEFAULT_CFG, c, s)))
    json.dump(rows, open(a.out, "w"), indent=1)
    for r in rows:
        print("%-28s c=%.2f seed %3d  sender share %s | bits %s" % (r["run"], r["contrast"], r["seed"], " ".join("%s %.3f" % kv for kv in r["sender"]["share"].items()),
                                                                " ".join("%s %.2f" % kv for kv in r["sender"]["bits"].items())))


if __name__ == "__main__":
    main()
