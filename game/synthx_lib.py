"""Shared helpers of the gates of the synthetic-world blocks E7-E9 (read runs_synth/<name>/eval.json and codes.npy; no GPU).

A gate of these blocks asks about CELLS: a cell is the set of runs (one per seed) that differ only in the seed.  A rule compares two cells seed by seed (the seeds are the replication unit: the same seed means the
same training-batch stream and the same initial weights before any pretraining) and reports the mean of the per-seed differences with a 95% t interval.
rho_obj = I(M; b) of the code a trained Sender actually uses (codes.npy, the symbol of each of the 5,184 clean latent states) divided by I_opt, the information of the best code of the same size (the frozen theory
file of the block): the share of the objective of the finite-alphabet theory that the learned word reaches (1 = the optimum; a tie with the optimum counts as reaching it).
"""
import json
import math
import os

import numpy as np
import torch

import synth_data as S
import synth_theory as T

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def rec(root, name):
    try:
        return json.load(open(os.path.join(root, "runs_synth", name, "eval.json")))
    except (OSError, ValueError):
        return None


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = T975.get(n - 1, 1.96) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def cell(root, namer, seeds):
    """The list of eval records of a cell (one per seed), or None when a run is missing."""
    rs = [rec(root, namer(s)) for s in seeds]
    return None if any(r is None for r in rs) else rs


def learned_info(root, name, eps, V):
    """I(M; b) in bits of the code of run `name` (None when codes.npy is missing)."""
    p = os.path.join(root, "runs_synth", name, "codes.npy")
    if not os.path.exists(p):
        return None
    a = torch.as_tensor(np.load(p).astype(np.int64))
    Q = T.q_matrices(S.SIZE_LIST, T.effective_eps(eps))
    return float(T.evaluate_code(a, S.SIZE_LIST, Q, V)[1])


def phi(r, f):
    return r["word"]["mi_frac"][f]


def bits(r, f="shape"):
    return r["sender"][f]["bits"]


def paired(a, b, fn):
    """Per-seed differences fn(a_i) - fn(b_i) for two cells of the same seeds; None when either cell is missing."""
    if a is None or b is None:
        return None
    return [fn(x) - fn(y) for x, y in zip(a, b)]


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def rule_ge(d, thr, label):
    """'mean of the paired differences >= thr and the lower end of its 95% interval above 0'."""
    if d is None:
        return inc("a cell of %s is missing" % label)
    m, lo, hi = ci(d)
    return {"status": "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": thr, "per_seed": [float(x) for x in d]}


def rule_le(d, thr, label):
    """'mean of the paired differences (or of the values) <= thr'."""
    if d is None:
        return inc("a cell of %s is missing" % label)
    m, lo, hi = ci(d)
    return {"status": "SUPPORTED" if m <= thr else "REFUTED", "mean": m, "ci95": [lo, hi], "threshold": thr, "per_seed": [float(x) for x in d]}


def write_verdict(root, fname, v, keys):
    """Write the verdict unless every rule is INCOMPLETE and a verdict file exists already (the runs needed are not on this machine)."""
    core = os.path.join(root, "runs_core")
    out = os.path.join(core, fname)
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in keys) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)


def short(d, nd=3):
    return json.dumps({a: (round(b, nd) if isinstance(b, float) else ([round(x, nd) for x in b] if isinstance(b, list) and b and isinstance(b[0], float) else b)) for a, b in d.items() if a not in ("status", "per_seed")}, default=float)[:520]
