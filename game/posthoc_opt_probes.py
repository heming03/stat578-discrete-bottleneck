"""Post hoc reading of block OPT (descriptive; every number is computed from runs/opt_*/readouts.json, runs/<100-epoch references>/readouts.json and runs_core/opt_*_e<epoch>/backbone_probes.json; none is typed in).

    python posthoc_opt_probes.py > runs_core/posthoc_opt_probes.txt          (no GPU, no network)

What the gate of block OPT (opt_gate.py) reports in its verdict file is the interaction at 200 epochs, the late gradient cosines and the colour-group change; this script lists what lies behind them: the Sender's linear probe of every arm at 200 and at 100
epochs on the same seeds (the 100-epoch references are the existing runs cont, V128, crop_cont, crop_V128), the drops under crop-only augmentation, the untrained backbone's probe, and the checkpoint trajectories at epochs 20, 50, 100, 200.
Two seeds per cell: there is no interval, only the two values.
"""
import numpy as np

import opt_gate as O

ROOT = O.HERE
ARMS = (("cont", "full"), ("V128", "full"), ("cont", "crop"), ("V128", "crop"))


def main():
    print("POST HOC READING OF BLOCK OPT (descriptive; two seeds per cell; the Sender's linear probe on CIFAR-10, %)\n")
    print("A. 200 epochs against 100 epochs on the same seeds")
    tab = {}
    for ch, aug in ARMS:
        p200 = [O.probe(ROOT, "opt_%s_%s_s%d" % (ch, aug, s)) for s in O.SEEDS]
        p100 = [O.probe(ROOT, "%s_s%d" % (O.REF[(ch, aug)], s)) for s in O.SEEDS]
        tab[(ch, aug)] = (p200, p100)
        print("   %-5s %-5s  200 epochs: %s  mean %.2f | 100 epochs: %s  mean %.2f | change %+.2f" % (ch, aug, " ".join("%.2f" % x for x in p200), np.mean(p200), " ".join("%.2f" % x for x in p100), np.mean(p100), np.mean(p200) - np.mean(p100)))
    print()
    print("B. The interaction I = [p(V128, full) - p(V128, crop)] - [p(cont, full) - p(cont, crop)] and the two drops")
    for k, nm in ((0, "200"), (1, "100")):
        I = [(tab[("V128", "full")][k][i] - tab[("V128", "crop")][k][i]) - (tab[("cont", "full")][k][i] - tab[("cont", "crop")][k][i]) for i in range(2)]
        dc = [tab[("cont", "full")][k][i] - tab[("cont", "crop")][k][i] for i in range(2)]
        dv = [tab[("V128", "full")][k][i] - tab[("V128", "crop")][k][i] for i in range(2)]
        print("   %s epochs: interaction %s mean %.2f | drop of the continuous message %s mean %.2f | drop of V = 128 %s mean %.2f" % (nm, " ".join("%.2f" % x for x in I), np.mean(I), " ".join("%.2f" % x for x in dc), np.mean(dc), " ".join("%.2f" % x for x in dv), np.mean(dv)))
    fl = [O.probe(ROOT, "floor_s%d" % s) for s in O.SEEDS]
    print("   the untrained Sender's probe (seeds 0 and 1, the floor): %s mean %.1f" % (" ".join("%.2f" % x for x in fl if x is not None), np.mean([x for x in fl if x is not None])) if all(x is not None for x in fl) else "   (the untrained read-outs of seeds 0 and 1 are not on this machine)")
    print()
    print("C. Checkpoints of the 200-epoch runs at epochs 20, 50, 100, 200: class probe of the backbone (%), colour-group bits, layout-group bits")
    for ch, aug in ARMS:
        for s in O.SEEDS:
            row = []
            for e in O.EPOCHS:
                c, cls = O.group_bits(ROOT, "opt_%s_%s_s%d" % (ch, aug, s), e, O.COLOUR)
                l, _ = O.group_bits(ROOT, "opt_%s_%s_s%d" % (ch, aug, s), e, O.LAYOUT)
                row.append("%d: %.1f / %.2f / %.2f" % (e, cls, c, l))
            print("   %-5s %-5s seed %d   %s" % (ch, aug, s, "   ".join(row)))
    print()
    print("D. Change of the colour group's bits from epoch 20 to epoch 200 (the quantity of OPT3), per arm and seed")
    for ch, aug in ARMS:
        d = [O.group_bits(ROOT, "opt_%s_%s_s%d" % (ch, aug, s), 200, O.COLOUR)[0] - O.group_bits(ROOT, "opt_%s_%s_s%d" % (ch, aug, s), 20, O.COLOUR)[0] for s in O.SEEDS]
        print("   %-5s %-5s %s" % (ch, aug, " ".join("%+.3f" % x for x in d)))
    print("\nWhat these tables do not show: convergence (200 epochs is one doubling), an interval (two seeds), or why the narrow channel's crop-only probe keeps falling.")


if __name__ == "__main__":
    main()
