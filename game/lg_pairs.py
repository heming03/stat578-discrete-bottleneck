"""Block LG: the similarity of pairs of snapshots of one run, from the audit's tensors (runs_core/stability/<run>/e<E>.pt; CPU only, on the compute machine).  Written before the first LG run.

    python lg_pairs.py RUN [RUN ...]       # writes runs_core/stability/lg_pairs_<run>.json for each run

For every pair of PAIRS: ARI, matched and literal agreement of the clean-image codes, ARI of the Receiver's decoding, linear CKA of the Sender features.
"""
import json
import os
import sys

import torch

import stability_lib as SL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
PAIRS = (("25", "26"), ("49", "50"), ("50", "51"), ("51", "52"), ("75", "76"), ("98", "99"), ("99", "final"), ("26", "40"), ("50", "final"), ("25", "50"), ("75", "final"))


def pair_stats(a, b):
    x, y = a["s"].numpy(), b["s"].numpy()
    return {"ari": SL.ari(x, y), "matched": SL.matched_agreement(x, y), "literal": SL.literal_agreement(x, y), "receiver_ari": SL.ari(a["r"].numpy(), b["r"].numpy()),
            "cka": SL.linear_cka(a["h"].float(), b["h"].float())}


def run_pairs(run, out=OUT):
    need = sorted({e for p in PAIRS for e in p})
    t = {e: torch.load(os.path.join(out, run, "e%s.pt" % e), map_location="cpu") for e in need}
    return {"%s-%s" % (a, b): pair_stats(t[a], t[b]) for a, b in PAIRS}


def main():
    torch.set_num_threads(4)
    for run in sys.argv[1:]:
        json.dump(run_pairs(run), open(os.path.join(OUT, "lg_pairs_%s.json" % run), "w"), indent=1)
        print("wrote lg_pairs_%s.json" % run, flush=True)


if __name__ == "__main__":
    main()
