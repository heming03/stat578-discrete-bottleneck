"""Calibration diagnostics of the backbone attribute probes (extended protocol, Part B1: 'use held-out predictions and calibration diagnostics').

    python probe_calibration.py --ckpt runs/V128_s0/game.pt --out runs_core/V128_s0/probe_calibration.json

The probes of backbone_probes.py report bits = log2 K - held-out cross-entropy / ln 2.  Cross-entropy is a proper scoring rule, so a miscalibrated (over- or under-confident) probe already loses bits; this script
quantifies how much.  For the nine attributes and the class it refits exactly the probe of backbone_probes.py (same features, same split, same weight-decay selection) and reports, on the 10,000 test images:
accuracy, bits (as in the ledger), the expected calibration error (15 equal-width confidence bins), the multiclass Brier score, the temperature T that minimises the cross-entropy on the 5,000 held-out TRAINING
features (not on the test images), and the bits after temperature scaling with that T.  If the scaled bits differ from the ledger bits by far less than the seed-to-seed differences that the report quotes, the
ledger is not an artefact of calibration.
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

import attr_lib as A
from game import MP1_DATA, build_game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import data
import readouts as R
from attributes import load_clean
from backbone_probes import bin_labels
from device import pick_device


def ece(prob, y, bins=15):
    conf, pred = prob.max(1)
    hit = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1, device=prob.device)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.float().mean().item() * abs(hit[m].mean().item() - conf[m].mean().item())
    return out


def fit_temperature(logits, y):
    t = torch.zeros(1, device=logits.device, requires_grad=True)             # log T
    opt = torch.optim.LBFGS([t], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp().item())


def probe_diagnostics(f_tr, y_tr, f_te, y_te, classes, seed=1234):
    ia, iv = (t.to(f_tr.device) for t in R.split(f_tr.size(0), seed, n_val=5000))
    xa, xv, xt = R.standardize(f_tr[ia], f_tr[iv], f_te)
    lin, _ = R.fit_linear(xa, y_tr[ia], xv, y_tr[iv], classes)
    with torch.no_grad():
        lv, lt = lin(xv), lin(xt)
    T = fit_temperature(lv, y_tr[iv])
    ce = F.cross_entropy(lt, y_te).item()
    ce_t = F.cross_entropy(lt / T, y_te).item()
    prob = F.softmax(lt, 1)
    onehot = F.one_hot(y_te, classes).float()
    return {"acc": (lt.argmax(1) == y_te).float().mean().item(), "bits": (math.log(classes) - ce) / math.log(2), "bits_temperature_scaled": (math.log(classes) - ce_t) / math.log(2), "temperature": T,
            "ece": ece(prob, y_te), "brier": ((prob - onehot) ** 2).sum(1).mean().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    ck = torch.load(args.ckpt, map_location=device)
    set_seed(ck["args"]["seed"])
    model = build_game(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    feats = R.extract(model, device, args.data, args.workers, "cifar10")
    f_tr, f_te = feats["train"]["sender"].float(), feats["test"]["sender"].float()
    x_tr, y_tr = load_clean("cifar10", args.data, True)
    x_te, y_te = load_clean("cifar10", args.data, False)
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    v_tr, v_te = A.pixel_attribute_values(x_tr * std + mean), A.pixel_attribute_values(x_te * std + mean)
    out = {"ckpt": args.ckpt, "attr": {}}
    for name in v_tr:
        l_tr, l_te = bin_labels(v_tr[name], v_te[name])
        out["attr"][name] = probe_diagnostics(f_tr, l_tr.to(device), f_te, l_te.to(device), 5)
    out["class"] = probe_diagnostics(f_tr, y_tr.to(device), f_te, y_te.to(device), 10)
    gaps = [abs(v["bits"] - v["bits_temperature_scaled"]) for v in out["attr"].values()]
    out["summary"] = {"mean_abs_bits_gap": sum(gaps) / len(gaps), "max_abs_bits_gap": max(gaps), "mean_ece": sum(v["ece"] for v in out["attr"].values()) / len(out["attr"]),
                      "temperatures": {k: v["temperature"] for k, v in out["attr"].items()}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("bits gap (raw vs temperature-scaled): mean %.4f max %.4f | mean ECE %.4f | class bits %.3f -> %.3f" % (out["summary"]["mean_abs_bits_gap"], out["summary"]["max_abs_bits_gap"], out["summary"]["mean_ece"],
                                                                                                                  out["class"]["bits"], out["class"]["bits_temperature_scaled"]))


if __name__ == "__main__":
    main()
