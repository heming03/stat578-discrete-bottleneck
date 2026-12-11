"""The code a trained synthetic-world game actually uses (server, CPU only, read-only on the runs).

    CUDA_VISIBLE_DEVICES= python synth_codes.py --glob 'syn6_*' --out runs_core/learned_codes_syn6.npz

For every run directory runs_synth/<name> that has a game.pt and a one-word (or <= 12-bit) channel: the symbol the Sender sends at test time for each of the 5,184 latent states, rendered without view
noise (the same images as the evaluation of synth_eval.py), in the flat state order of synth_data.state_to_factors.  One int array per run is stored in the npz file, keyed by the run name, together with
its eps vector and vocabulary size (keys <name>__eps, <name>__V).  The factor-level objective values of these codes (the information I(M; b) that the finite-alphabet theory maximises, the Bayes accuracy of the
128-candidate game) are computed from the codes by synth_theory.py on any machine (posthoc_e6_codes.py): this file only reads the checkpoints.
"""
import argparse
import glob
import os

import numpy as np
import torch

import synth_data as S
import synth_eval as E
from game import build_game

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def learned_code(ck_path):
    ck = torch.load(ck_path, map_location="cpu")
    model = build_game(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    S.set_bg_contrast(ck["args"].get("bg_contrast", 1.0))
    f = S.state_to_factors(torch.arange(S.N_STATES))
    x = S.clean(f)
    h = E.features(model.sender, x)
    codes, n_codes = E.word_codes(model, h)
    return (None if codes is None else codes.numpy().astype(np.int64)), n_codes, ck["args"]["eps"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--glob", required=True, help="run-name pattern under runs_synth/, e.g. 'syn6_*'")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    out, n_ok = {}, 0
    for d in sorted(glob.glob(os.path.join(a.root, "runs_synth", a.glob))):
        ck = os.path.join(d, "game.pt")
        if not os.path.exists(ck):
            continue
        codes, n_codes, eps = learned_code(ck)
        if codes is None:
            continue
        name = os.path.basename(d)
        out[name] = codes
        out[name + "__V"] = np.array(n_codes)
        out[name + "__eps"] = np.array([eps[f] for f in S.FACTORS])
        n_ok += 1
    os.makedirs(os.path.dirname(os.path.join(a.root, a.out)) or ".", exist_ok=True)
    np.savez_compressed(os.path.join(a.root, a.out), **out)
    print("wrote %s: %d runs" % (a.out, n_ok))


if __name__ == "__main__":
    main()
