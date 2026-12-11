"""Do independently trained agents share a convention?   python population_eval.py --ckpts runs/popA/agent0/game.pt runs/popA/agent1/game.pt ... --out runs_core/popA.json

Loads K checkpoints (the agents of a population from train_population.py, or K independent single pairs such as runs/V128_s0 runs/V128_s1 runs/V128_s2) and
measures on the 10,000 clean test images (hard words, 128 candidates, the same partitions for every pair of agents):
  accuracy matrix  A[i, j] = game accuracy of Sender i with Receiver j; the diagonal is the pair that was trained together (for independent pairs) or the
                   pair that never met (a population trained with --pairing derange); the off-diagonal is the rest
  word agreement   Cohen's kappa and the adjusted Rand index between the words of every two Senders on the same images (kappa does not forgive a different
                   naming, the ARI does: it asks only whether the images are grouped alike)
  feature CKA      linear CKA between the 512-d Sender features of every two Senders
Means over the pairs of agents.  The Sender probes are read by readouts.py from each checkpoint as for any run.
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import attr_lib as A
from game import MP1_DATA, build_game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import cifar_data
from device import pick_device
from train_population import accuracy_matrix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    set_seed(0)
    games = []
    for path in args.ckpts:
        ck = torch.load(path, map_location=device)
        g = build_game(ck["cfg"]).to(device)
        g.load_state_dict(ck["model"])
        g.eval()
        games.append(g)
    K = len(games)
    _, test = cifar_data.get_eval_datasets("cifar10", args.data)
    x = torch.cat([xb for xb, _ in DataLoader(test, batch_size=1000, shuffle=False, num_workers=args.workers)]).to(device)
    M = accuracy_matrix(games, x)
    out = {"ckpts": args.ckpts, "accuracy_matrix": M.tolist(), "acc_diagonal": float(M.diag().mean()), "acc_off_diagonal": float((M.sum() - M.diag().sum()) / (K * K - K))}
    with torch.no_grad():
        feats = [torch.cat([g.sender(x[i:i + 1000]) for i in range(0, x.size(0), 1000)]).float().cpu() for g in games]
        words = [torch.cat([g.symbols(g.sender(x[i:i + 1000])) for i in range(0, x.size(0), 1000)]).cpu().long() for g in games] if games[0].mode == "discrete" else None
    out["cka"] = [A.linear_cka(feats[i], feats[j]) for i, j in itertools.combinations(range(K), 2)]
    out["cka_mean"] = float(np.mean(out["cka"]))
    if words is not None:
        n = games[0].vocab
        out["kappa"] = [A.kappa(words[i], words[j], n)[0] for i, j in itertools.combinations(range(K), 2)]
        out["ari"] = [A.ari(words[i], words[j], n, n) for i, j in itertools.combinations(range(K), 2)]
        out["kappa_mean"], out["ari_mean"] = float(np.mean(out["kappa"])), float(np.mean(out["ari"]))
        out["words_used"] = [int(torch.unique(w).numel()) for w in words]
    print("K=%d  accuracy: diagonal %.3f, off-diagonal %.3f | CKA %.3f%s" % (K, out["acc_diagonal"], out["acc_off_diagonal"], out["cka_mean"],
          (" | word kappa %.3f, ARI %.3f" % (out["kappa_mean"], out["ari_mean"])) if words is not None else ""))
    dest = args.out
    if dest:
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        json.dump(out, open(dest, "w"), indent=2)
        print("wrote", dest)


if __name__ == "__main__":
    main()
