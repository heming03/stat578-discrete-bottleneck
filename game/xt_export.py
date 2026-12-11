"""Block XT (cross-time play; pre-registered in report/REPORT_NOTES.md before this script's first run).  A Sender's words from one snapshot of a block-LG run are played to the Receiver of another snapshot.

    python xt_export.py raw      [--device cpu|cuda]     # the inputs of the registered rules -> runs_core/stability/xt_raw.npz
    python xt_export.py matrices [--device cpu|cuda]     # descriptive: every speaker snapshot against every listener snapshot of every run -> runs_core/stability/xt_matrices.npz

Speaker at snapshot a: the audit's clean-image symbols (runs_core/stability/<run>/e<a>.pt, key s).  Listener at snapshot b: that snapshot's model; z_b = normalised recv_head(receiver(x)) on the 10,000 clean test
images, E_b = its symbol embedding with every column normalised (forward pass float32, evaluation mode, contiguous memory, as in the audit).  Game: the trainer's clean-test game (three fixed random partitions
of the images into candidate sets of 128, generator seed 1234; the audit's game_acc).  With --device cpu no GPU is touched; the script then uses XT_THREADS threads (default 8) and waits while the other
project's CPU timing processes exist (a read-only look at the process list before every run).
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from stability_audit import feats, load_model
from train_game import load_test

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
LG_ARMS = {"FFr": range(5, 10), "CCr": range(5, 10), "FCr": range(5, 10), "CFr": range(5, 10), "FF": range(3), "CC": range(3), "full_b0.3": range(3)}
SNAPS = ("4", "10", "25", "26", "40", "49", "50", "51", "52", "55", "60", "75", "76", "90", "98", "99", "final")
RAW_SPEAKERS = ("25", "26", "50", "99", "final")
RAW_LISTENERS = ("26", "final")
SWAPS = (("25", "26"), ("99", "final"), ("25", "final"))
TIMING = r"run_idle\.sh|timing_idle_watch\.py|timing_idle_gate\.py|timing_simulation\.py|paper_support_timing\.py"
N_CAND, N_SYM = 128, 128


def runs():
    return ["lg_V128_%s_s%d" % (a, s) for a, ss in LG_ARMS.items() for s in ss]


def partitions(n):
    """the three fixed partitions of the audit's game_acc (CPU generator, seed 1234), cut to whole candidate sets"""
    gen = torch.Generator().manual_seed(1234)
    blocks = (n - N_CAND) // N_CAND + 1
    return torch.stack([torch.randperm(n, generator=gen)[:blocks * N_CAND] for _ in range(3)])


def polite_wait():
    said = False
    while True:
        r = subprocess.run("ps -eo args= | grep -E '%s' | grep -v grep" % TIMING, shell=True, capture_output=True, text=True)
        if not r.stdout.strip():
            break
        if not said:
            print("waiting: CPU timing processes of the other project are running (checked every 10 minutes)", flush=True)
            said = True
        time.sleep(600)
    if said:
        print("resuming: no timing processes of the other project", flush=True)


def codes_of(run, e):
    return torch.load(os.path.join(OUT, run, "e%s.pt" % e), map_location="cpu")["s"].long()        # our own audit tensors


@torch.no_grad()
def listener(run, e, x, device):
    model, _ = load_model(run, e if e == "final" else int(e), device)
    z = F.normalize(model.recv_head(feats(model.receiver, x)), dim=-1)
    E = F.normalize(model.embed.weight.detach(), dim=0)                                          # column m: the embedding of symbol m
    assert z.dtype == torch.float32 and E.shape == (model.msg_dim, model.vocab) == (z.size(1), N_SYM)
    return z, E


@torch.no_grad()
def play(msg, z, perms):
    """per-image hits and trials of the game: message of image i against the 128 candidates of its block, in each partition"""
    n = msg.size(0)
    hit, trial = torch.zeros(n, device=msg.device), torch.zeros(n, device=msg.device)
    target = torch.arange(N_CAND, device=msg.device)
    for p in perms:
        idx = p.to(msg.device).reshape(-1, N_CAND)
        ok = (torch.bmm(msg[idx], z[idx].transpose(1, 2)).argmax(2) == target).float()
        hit.index_add_(0, idx.reshape(-1), ok.reshape(-1))
        trial.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=msg.device))
    return hit, trial


def acc(hit, trial, mask=None):
    if mask is not None:
        hit, trial = hit[mask], trial[mask]
    t = float(trial.sum())
    return float(hit.sum()) / t if t > 0 else float("nan")


def translate(sa, sb):
    """every speaker-a symbol mapped to the speaker-b symbol most often sent for the same images (ties: the smallest symbol)"""
    table = torch.bincount(sa * N_SYM + sb, minlength=N_SYM * N_SYM).reshape(N_SYM, N_SYM)
    return table.argmax(1)


def cmd_raw(device, x, perms):
    arrays = {"perms": perms.numpy().astype(np.int32)}
    for run in runs():
        if device == "cpu":
            polite_wait()
        audit = json.load(open(os.path.join(OUT, run + ".json")))
        for e in RAW_SPEAKERS:
            arrays["%s:codes:%s" % (run, e)] = codes_of(run, e).numpy().astype(np.int16)
        for b in RAW_LISTENERS:
            z, E = listener(run, b, x, device)
            arrays["%s:z:%s" % (run, b)] = z.cpu().numpy().astype(np.float16)
            arrays["%s:E:%s" % (run, b)] = E.cpu().numpy().astype(np.float32)
            arrays["%s:audit_acc:%s" % (run, b)] = np.float64(audit["per_checkpoint"][b]["game_acc"]["clean"])
        print("raw: %s done" % run, flush=True)
    np.savez_compressed(os.path.join(OUT, "xt_raw.npz"), **arrays)
    print("wrote xt_raw.npz (%d arrays)" % len(arrays))


def cmd_matrices(device, x, perms):
    arrays = {"snapshots": np.array(SNAPS)}
    for run in runs():
        if device == "cpu":
            polite_wait()
        t0 = time.time()
        codes = {a: codes_of(run, a).to(device) for a in SNAPS}
        heard = {b: listener(run, b, x, device) for b in SNAPS}
        k = len(SNAPS)
        out = {key: np.full((k, k), np.nan) for key in ("lit", "tr", "lit_changed", "within_changed", "kept")}
        for j, b in enumerate(SNAPS):
            z, E = heard[b]
            own_hit, own_trial = play(E[:, codes[b]].T, z, perms)
            for i, a in enumerate(SNAPS):
                changed = codes[a] != codes[b]
                hit, trial = play(E[:, codes[a]].T, z, perms)
                out["lit"][i, j] = acc(hit, trial)
                out["tr"][i, j] = acc(*play(E[:, translate(codes[a], codes[b])[codes[a]]].T, z, perms))
                out["lit_changed"][i, j] = acc(hit, trial, changed)
                out["within_changed"][i, j] = acc(own_hit, own_trial, changed)
                out["kept"][i, j] = float((~changed).float().mean())
        for key, val in out.items():
            arrays["%s:%s" % (run, key)] = val
        swaps = []                                                       # speaker b's words, the listener put together from the two snapshots
        for a, b in SWAPS:
            (za, Ea), (zb, Eb) = heard[a], heard[b]
            swaps.append([acc(*play(Ea[:, codes[b]].T, zb, perms)), acc(*play(Eb[:, codes[b]].T, za, perms))])
        arrays["%s:swaps" % run] = np.array(swaps)
        print("matrices: %s done in %.0f s" % (run, time.time() - t0), flush=True)
    np.savez_compressed(os.path.join(OUT, "xt_matrices.npz"), **arrays)
    print("wrote xt_matrices.npz (%d arrays)" % len(arrays))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["raw", "matrices"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("XT_THREADS", "8")) if args.device == "cpu" else 2)
    require_one_gpu(args.device)
    x = load_test("cifar10", MP1_DATA, "cpu")[0].to(args.device)
    perms = partitions(x.size(0))
    (cmd_raw if args.cmd == "raw" else cmd_matrices)(args.device, x, perms)


if __name__ == "__main__":
    main()
