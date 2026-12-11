"""POST HOC addition to block ST (written 2026-11-28 after the summary had been read; CPU only, on the compute machine where the audit's tensors are).  For every discrete OPT run, the similarity of the codes of
every pair of snapshots (epochs 20, 50, 100 and the final checkpoint), not only of each snapshot against the final one: this separates a partition that keeps changing all along from one that is settled in the
middle of training and rearranged only while the learning rate is annealed to zero.  ARI, matched agreement and literal agreement (symbol index) of the clean-image codes, ARI of the Receiver's decoding, and
the linear CKA of the Sender features, each on the same 10,000 clean test images.

    python posthoc_st_pairs.py > runs_core/stability/st_pairs.txt          # also runs_core/stability/st_pairs.json
"""
import json
import os

import torch

import stability_lib as SL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
ARMS = ("opt_V128_full", "opt_V128_crop", "opt_V128relaxed_full")
EPOCHS = ("20", "50", "100", "final")


def main():
    torch.set_num_threads(4)
    res = {}
    for arm in ARMS:
        for s in (0, 1):
            run = "%s_s%d" % (arm, s)
            t = {e: torch.load(os.path.join(OUT, run, "e%s.pt" % e), map_location="cpu") for e in EPOCHS}
            res[run] = {}
            for i, a in enumerate(EPOCHS):
                for b in EPOCHS[i + 1:]:
                    x, y = t[a]["s"].numpy(), t[b]["s"].numpy()
                    res[run]["%s-%s" % (a, b)] = {"ari": SL.ari(x, y), "matched": SL.matched_agreement(x, y), "literal": SL.literal_agreement(x, y),
                                                  "receiver_ari": SL.ari(t[a]["r"].numpy(), t[b]["r"].numpy()), "cka": SL.linear_cka(t[a]["h"].float(), t[b]["h"].float())}
    print("pairs of snapshots, two-seed means (ARI / matched / literal agreement of the codes, Receiver-decoding ARI, feature CKA)")
    for arm in ARMS:
        print("  %s" % arm)
        for key in res["%s_s0" % arm]:
            m = {k: (res["%s_s0" % arm][key][k] + res["%s_s1" % arm][key][k]) / 2 for k in res["%s_s0" % arm][key]}
            print("    %-10s ARI %.3f  matched %.3f  literal %.3f  recvARI %.3f  CKA %.3f   (ARI per seed %.3f %.3f)" % (key, m["ari"], m["matched"], m["literal"], m["receiver_ari"], m["cka"],
                  res["%s_s0" % arm][key]["ari"], res["%s_s1" % arm][key]["ari"]))
    json.dump(res, open(os.path.join(OUT, "st_pairs.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
