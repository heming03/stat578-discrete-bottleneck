"""Post hoc reading of block F2 against block F1 (exploratory: nothing here was pre-registered or tested; every number below is computed from the stored run files, none is typed in).

    python posthoc_f2_matched.py > runs_core/posthoc_f2_matched.txt          (no GPU, no network; reads runs/*/readouts.json and runs_core/*/backbone_probes.json)

Blocks F1 and F2 use the same backbone, optimiser, augmentations, read-outs and seeds 0-2; the only registered difference is the SimCLR temperature (F1 0.5, F2 0.1).  The contrast F2 minus F1, per channel,
is therefore the effect of the temperature on this instrument (the runs were not randomised against each other: two blocks, run at different times, with the same seeds).
Reported: (1) per-seed probes and drops of both blocks, (2) G5 (mean over mean_r, mean_g, mean_b, brightness, contrast of the change of the backbone's probe bits, crop-only minus full) per seed,
(3) the temperature contrast, (4) how much of the F1-to-game difference the temperature closes, for G5 and for the continuous reference's loss, (5) the interaction I_S per seed.
"""
import numpy as np

import f1_gate as F1
import f2_gate as F2

ROOT = F2.HERE
CH = F2.CH
SEEDS = F2.SEEDS
COLOUR5 = F2.COLOUR5
LAYOUT3 = ["edges", "top_minus_bottom", "left_minus_right"]
ATTRS = F2.ATTRS
# the game's values (block BC5, five seeds, 7 bits / V = 128 words are not used here) come from the same loader as the F1 and F2 figures; nothing is typed in
import matplotlib
matplotlib.use("Agg")
import make_f1_figure as FF

_GAME = FF.collect(ROOT)["game"]
GAME_G5 = {ch: float(np.mean(v)) for ch, v in _GAME["colour"].items()}
GAME_DROP = {ch: float(np.mean(v)) for ch, v in _GAME["drop"].items()}
GAME_DROP_CONT = GAME_DROP["continuous"]
GAME_I = {ch: GAME_DROP[ch] - GAME_DROP_CONT for ch in ("7 bits", "128 bits")}


def cell(block, ch, aug, s):
    return block.name(ch, aug, s)


def get(block, ch):
    """per-seed arrays: full probe, crop probe, G5, saturation change"""
    pf, pc, g5, sat, lay = [], [], [], [], []
    for s in SEEDS:
        a, b = F2.probe(ROOT, cell(block, ch, "full", s)), F2.probe(ROOT, cell(block, ch, "crop", s))
        bf, bc = F2.bits(ROOT, cell(block, ch, "full", s)), F2.bits(ROOT, cell(block, ch, "crop", s))
        if None in (a, b) or bf is None or bc is None:
            raise SystemExit("missing run: %s / %s" % (cell(block, ch, "full", s), cell(block, ch, "crop", s)))
        d = bc - bf
        pf.append(a)
        pc.append(b)
        g5.append(float(np.mean([d[ATTRS.index(x)] for x in COLOUR5])))
        sat.append(float(d[ATTRS.index("saturation")]))
        lay.append(float(np.mean([d[ATTRS.index(x)] for x in LAYOUT3])))
    return {"full": np.array(pf), "crop": np.array(pc), "G5": np.array(g5), "sat": np.array(sat), "lay": np.array(lay)}


def sd(x):
    return float(np.std(x, ddof=1))


def main():
    R = {1: {ch: get(F1, ch) for ch in CH}, 2: {ch: get(F2, ch) for ch in CH}}
    print("POST HOC READING OF BLOCK F2 AGAINST BLOCK F1 (exploratory; computed from the stored runs; seeds 0-2; sd over the three seeds)\n")
    print("1. Sender linear probe (%), full / crop-only / drop = full - crop-only")
    print("%-11s %-5s %-26s %-26s %-26s" % ("channel", "tau", "full (seeds; mean)", "crop-only (seeds; mean)", "drop (seeds; mean, sd)"))
    for ch in CH:
        for blk, tau in ((1, "0.5"), (2, "0.1")):
            r = R[blk][ch]
            d = r["full"] - r["crop"]
            print("%-11s %-5s %-26s %-26s %-26s" % (ch, tau, " ".join("%.2f" % v for v in r["full"]) + "; %.2f" % r["full"].mean(), " ".join("%.2f" % v for v in r["crop"]) + "; %.2f" % r["crop"].mean(),
                                                    " ".join("%.2f" % v for v in d) + "; %.2f, %.2f" % (d.mean(), sd(d))))
    print("\n2. G5 per seed (change of the backbone's probe bits, crop-only minus full, mean over mean_r, mean_g, mean_b, brightness, contrast); saturation change and the mean change of the three layout attributes (edges, top_minus_bottom, left_minus_right) in brackets")
    for ch in CH:
        for blk, tau in ((1, "0.5"), (2, "0.1")):
            r = R[blk][ch]
            print("%-11s tau %s  G5 %s  mean %+.3f (sd %.3f)   [saturation %+.2f; the three layout attributes %+.2f]" % (ch, tau, " ".join("%+.3f" % v for v in r["G5"]), r["G5"].mean(), sd(r["G5"]), r["sat"].mean(), r["lay"].mean()))
    print("\n3. The effect of the temperature on this instrument (F2 at 0.1 minus F1 at 0.5, same seeds); per-seed differences are paired by seed")
    print("%-11s %-30s %-30s %-30s" % ("channel", "drop (points)", "G5 (bits)", "full probe (points)"))
    for ch in CH:
        a, b = R[1][ch], R[2][ch]
        dd = (b["full"] - b["crop"]) - (a["full"] - a["crop"])
        dg = b["G5"] - a["G5"]
        df = b["full"] - a["full"]
        print("%-11s %-30s %-30s %-30s" % (ch, "%+.2f (sd %.2f)" % (dd.mean(), sd(dd)), "%+.3f (sd %.3f)" % (dg.mean(), sd(dg)), "%+.2f (sd %.2f)" % (df.mean(), sd(df))))
    print("\n4. How much of the F1-to-game difference does the temperature close? (share = (F2 - F1) / (game - F1); a share below 0 means that the temperature moved the cell away from the game)")
    g1 = {ch: R[1][ch]["G5"].mean() for ch in CH}
    g2 = {ch: R[2][ch]["G5"].mean() for ch in CH}
    for ch in ("7 bits", "128 bits", "continuous"):
        print("  G5, %-10s F1 %+.3f -> F2 %+.3f; the game %+.3f; share closed %.0f%%   (what remains: %+.3f)" % (ch, g1[ch], g2[ch], GAME_G5[ch], 100 * (g2[ch] - g1[ch]) / (GAME_G5[ch] - g1[ch]), GAME_G5[ch] - g2[ch]))
    dc1 = (R[1]["continuous"]["full"] - R[1]["continuous"]["crop"]).mean()
    dc2 = (R[2]["continuous"]["full"] - R[2]["continuous"]["crop"]).mean()
    print("  loss of the continuous reference under crop-only (points): F1 %.2f -> F2 %.2f; the game %.2f; share closed %.0f%%   (what remains: %.2f points; F2d asked for <= 19.7, the midpoint, i.e. a share of 50%%)" % (dc1, dc2, GAME_DROP_CONT, 100 * (dc1 - dc2) / (dc1 - GAME_DROP_CONT), dc2 - GAME_DROP_CONT))
    print("\n5. The interaction I_S(k) = drop(k) - drop(continuous), per seed (the drop of the continuous reference of the same seed), points; the game (block BC5, five seeds, same probe) in brackets")
    for blk, tau in ((1, "0.5"), (2, "0.1")):
        for ch in ("7 bits", "32 bits", "128 bits"):
            dk = R[blk][ch]["full"] - R[blk][ch]["crop"]
            dcn = R[blk]["continuous"]["full"] - R[blk]["continuous"]["crop"]
            i = dk - dcn
            ref = "  [game %+.2f]" % GAME_I[ch] if ch in GAME_I else ""
            print("  tau %s  %-9s %s  mean %+.2f (sd %.2f)%s" % (tau, ch, " ".join("%+.2f" % v for v in i), i.mean(), sd(i), ref))
    print("\nWhat this table does not show: why the 7-bit cell changes sign, or why the loss peaks at 32 bits.  Four channels, three seeds, one backbone: no capacity law.")


if __name__ == "__main__":
    main()
