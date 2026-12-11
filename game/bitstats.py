"""What the bits of a quantised message look like, on the 10,000 clean test images.   python bitstats.py runs/quantk128_s0 ...

A k-bit message can have up to 2^k different values, but a run that leaves its bits unbalanced or copies one bit into many
sends far less.  For each run folder this writes <run>/bitstats.json with

  p1                    share of the images that send +1, per bit
  dead_bits             bits whose rarer value occurs in under 5% of the images
  mean_bit_entropy      mean over the bits of the binary entropy of p1, in bits (1 = perfectly balanced)
  sum_bit_entropy       the sum over the bits: an upper bound on the entropy H(M) of the whole code, in bits
  eff_bits              exp of the entropy of the normalised eigenvalues of the bits' correlation matrix: the number of
                        independent bits the code is worth (k for independent bits, 1 for k copies of one bit)
  mean_abs_corr         mean |correlation| between two different live bits
  distinct_codes        number of distinct messages among the images (at most 10,000)
  pair_nmi              mean over the pairs of symbols (bits) of their mutual information divided by the smaller entropy
                        (Miller-Madow corrected; 0 for independent symbols, 1 for copies); only for alphabets of at most 16 values

A message of several symbols (--n_symbols m) gets the same kind of summary in <run>/symstats.json: the entropy of each
symbol in bits (log2 V = perfectly balanced), their sum, the number of distinct messages and the pairwise statistic above.

A message of one symbol gets <run>/symbol_entropy.json: its entropy in bits (plug-in and Miller-Madow corrected) on the 10,000
test images and on the 50,000 clean training images, the number of distinct symbols, and the plug-in entropy from random
subsets of the images of growing size.  No estimate from n images exceeds log2 n (13.3 bits for 10,000), so for a vocabulary of
65,536 symbols this shows how much of the "used bits" of the test set is the sample and how much is the Sender.
"""
import json
import os
import sys

import numpy as np


def bit_statistics(bits):
    """bits: (n, k) bool array, one row per image.  Returns the statistics listed above (without the run's name)."""
    bits = np.asarray(bits, dtype=bool)
    n, k = bits.shape
    p1 = bits.mean(0)
    minority = np.minimum(p1, 1 - p1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1))
    h = np.nan_to_num(h)                                           # a constant bit has zero entropy
    live = (p1 > 0) & (p1 < 1)
    pm = bits.astype(np.float64) * 2 - 1
    if live.sum() >= 2:
        corr = np.corrcoef(pm[:, live], rowvar=False)
        ev = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
        pe = ev / ev.sum()
        eff = float(np.exp(-(pe[pe > 0] * np.log(pe[pe > 0])).sum()))
        off = np.abs(corr[~np.eye(len(corr), dtype=bool)]).mean()
    else:
        eff, off = float(live.sum()), 0.0
    return {"k": int(k), "p1": [round(float(x), 4) for x in p1], "dead_bits": int((minority < 0.05).sum()),
            "mean_bit_entropy": float(h.mean()), "sum_bit_entropy": float(h.sum()), "eff_bits": eff,
            "mean_abs_corr": float(off), "distinct_codes": int(len({row.tobytes() for row in np.packbits(bits, axis=1)}))}


def _entropy_bits(counts, n):
    """Plug-in entropy in bits of a table of counts over n observations, plus the Miller-Madow correction."""
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum()) + (len(p) - 1) / (2 * n * np.log(2))


def symbol_statistics(sym, v):
    """sym: (n, m) integer array, the m symbols of each of n images, each in range(v).  Returns the entropy of every symbol
    (plug-in, in bits), the mean pairwise normalised mutual information (alphabets of at most 16 values only: for larger ones
    the plug-in estimate from 10,000 images is dominated by its bias), and the number of distinct messages."""
    sym = np.asarray(sym, dtype=np.int64)
    n, m = sym.shape
    marg = [np.bincount(sym[:, j], minlength=v) for j in range(m)]
    ent = [float(-(c[c > 0] / n * np.log2(c[c > 0] / n)).sum()) for c in marg]
    out = {"m": int(m), "v": int(v), "n": int(n), "entropy_bits": [round(e, 3) for e in ent],
           "mean_entropy_bits": float(np.mean(ent)), "balance": float(np.mean(ent) / np.log2(v)),
           "sum_entropy_bits": float(np.sum(ent)), "distinct_codes": int(len(np.unique(sym, axis=0))), "pair_nmi": None}
    if m >= 2 and v <= 16:
        mm = [_entropy_bits(c, n) for c in marg]
        nmi = []
        for a in range(m):
            for b in range(a + 1, m):
                joint = np.bincount(sym[:, a] * v + sym[:, b], minlength=v * v)
                mi = mm[a] + mm[b] - _entropy_bits(joint, n)
                low = min(mm[a], mm[b])
                if low > 1e-9:
                    nmi.append(max(mi, 0.0) / low)
        out["pair_nmi"] = float(np.mean(nmi)) if nmi else 0.0
    return out


def single_symbol_statistics(sym, v, sizes=(1000, 2000, 5000, 10000, 20000, 50000), seed=0):
    """sym: (n,) integer array, one symbol per image.  The plug-in entropy and the Miller-Madow corrected entropy of the symbol
    (bits), the number of distinct symbols, and the plug-in entropy from random subsets of the images of the given sizes."""
    sym = np.asarray(sym, dtype=np.int64).reshape(-1)
    n = len(sym)
    counts = np.bincount(sym, minlength=v)
    p = counts[counts > 0] / n
    perm = np.random.RandomState(seed).permutation(n)
    by_n = {}
    for m in sizes:
        if m <= n:
            c = np.bincount(sym[perm[:m]], minlength=v)
            q = c[c > 0] / m
            by_n[str(m)] = round(float(-(q * np.log2(q)).sum()), 3)
    return {"n": int(n), "v": int(v), "entropy_bits": float(-(p * np.log2(p)).sum()),
            "entropy_bits_mm": _entropy_bits(counts, n), "distinct": int((counts > 0).sum()), "entropy_by_n": by_n}


def main(runs):
    import torch
    from game import MP1_DATA, build_game, require_one_gpu
    from train_game import load_test, load_train
    from device import pick_device
    device = pick_device(None)
    require_one_gpu(device)
    x, _ = load_test("cifar10", MP1_DATA, device)
    x_train = None
    for run in runs:
        ck = torch.load(os.path.join(run, "game.pt"), map_location=device)
        model = build_game(ck["cfg"]).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        name = os.path.basename(run.rstrip("/"))
        if model.quant == "none":
            if model.mode == "discrete" and model.n_symbols > 1:
                with torch.no_grad():
                    sym = torch.cat([model.symbols(model.sender(x[i:i + 1000])) for i in range(0, x.size(0), 1000)]).cpu().numpy()
                stats = symbol_statistics(sym, model.vocab)
                with open(os.path.join(run, "symstats.json"), "w") as f:
                    json.dump(stats, f, indent=1)
                print("%-22s m=%d x v=%-6d mean symbol entropy %.2f of %.2f bits | sum %.1f bits | pair NMI %s | distinct messages %d" % (
                    name, stats["m"], stats["v"], stats["mean_entropy_bits"], np.log2(stats["v"]), stats["sum_entropy_bits"],
                    "%.3f" % stats["pair_nmi"] if stats["pair_nmi"] is not None else "n/a", stats["distinct_codes"]))
            elif model.mode == "discrete":
                if x_train is None:
                    x_train = load_train("cifar10", MP1_DATA)
                with torch.no_grad():
                    sym_test = torch.cat([model.symbols(model.sender(x[i:i + 1000])) for i in range(0, x.size(0), 1000)]).cpu().numpy()
                    sym_train = torch.cat([model.symbols(model.sender(x_train[i:i + 1000].to(device)))
                                           for i in range(0, x_train.size(0), 1000)]).cpu().numpy()
                stats = {"test": single_symbol_statistics(sym_test, model.vocab), "train": single_symbol_statistics(sym_train, model.vocab)}
                with open(os.path.join(run, "symbol_entropy.json"), "w") as f:
                    json.dump(stats, f, indent=1)
                print("%-22s V=%-6d entropy %.2f bits on %d test images (Miller-Madow %.2f, %d distinct), %.2f on %d training images "
                      "(%.2f, %d distinct); by sample size %s" % (
                          name, model.vocab, stats["test"]["entropy_bits"], stats["test"]["n"], stats["test"]["entropy_bits_mm"],
                          stats["test"]["distinct"], stats["train"]["entropy_bits"], stats["train"]["n"],
                          stats["train"]["entropy_bits_mm"], stats["train"]["distinct"], stats["train"]["entropy_by_n"]))
            else:
                print("%s: neither a bit message nor symbols, skipped" % run)
            continue
        with torch.no_grad():
            bits = torch.cat([model.codes(model.sender(x[i:i + 1000])) for i in range(0, x.size(0), 1000)]).cpu().numpy()
        stats = bit_statistics(bits)
        stats["pair_nmi"] = symbol_statistics(bits.astype(np.int64), 2)["pair_nmi"] if bits.shape[1] >= 2 else None
        with open(os.path.join(run, "bitstats.json"), "w") as f:
            json.dump(stats, f, indent=1)
        print("%-22s k=%-3d dead bits %3d | mean bit entropy %.3f | sum %.1f bits | eff. independent bits %.1f"
              " | mean |corr| %.3f | distinct codes %d" % (
                  os.path.basename(run.rstrip("/")), stats["k"], stats["dead_bits"], stats["mean_bit_entropy"],
                  stats["sum_bit_entropy"], stats["eff_bits"], stats["mean_abs_corr"], stats["distinct_codes"]))


if __name__ == "__main__":
    main(sys.argv[1:])
