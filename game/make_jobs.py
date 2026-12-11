"""Write the job files of the extended experiments (read by queue.sh).   python make_jobs.py

Names follow the pattern that analysis.py parses:
  V<v>_s<seed>              the main recipe                                   (more seeds for the main sweep)
  cont_s<seed>              the continuous control, 128-d message
  contk<k>_s<seed>          a continuous message of k dimensions: the rank-matched control (k = V - 1)
  quantk<k>_s<seed>         the same message cut to k bits (sign, identity gradient): the quantised-message control
  sigk<k>_s<seed>           k bits with the symbol recipe's gradient (softmax Jacobian) and balance loss: a product vocabulary
  sigk<k>_nobal_s<seed>     the same without the balance loss;   quantk<k>_bal_s<seed>   identity gradient plus the balance loss
  bigV<v>_s<seed>           the main recipe at V beyond the sweep (8192, 65536): do symbols also rise past 11 bits?
  msym<m>x<v>_s<seed>       a message of m symbols of v values each (several symbols, the same recipe on each)
  clipk<k>_s<seed>          k bits with the clipped identity gradient
  embk<k>_s<seed>           the bits of sigk<k>, read by the Receiver through a learned MLP to 128 dimensions (as a symbol is);
  emblk<k>_s<seed>          the same with a linear map
  crop_<run>_s<seed>        any of the above with crop and flip only as augmentation (no colour jitter, no grayscale)
  V<v>_nobal_s<seed>        the recipe without the balance loss               (is the balance loss a regulariser?)
  V<v>_mlp_s<seed>          the recipe with one hidden layer in the Sender head
  V<v>_N<n>_s<seed>         N candidates instead of 128                        (the N-shift)
  V<v>_relaxed_s<seed>      the relaxed Gumbel-Softmax (leaky)
  V<v>_relaxedbal_s<seed>   the relaxed Gumbel-Softmax plus the balance loss
  V<v>_bal<w>_s<seed>       another balance weight
  V<v>_e200_s<seed>, cont_e200_s<seed>, sigk<k>_e200_s<seed>   200 epochs instead of 100
Batches are ordered by value, so a partly finished queue is still useful.
"""
DISC = "--mode discrete --vocab %d --seed %d"
RECIPE = "{RECIPE}"


def job(name, args):
    return "%s %s" % (name, args)


def b1():
    jobs = []
    for seed in (2, 3, 4):                                    # the noisiest end of the sweep first
        for v in (4, 10, 32):
            jobs.append(job("V%d_s%d" % (v, seed), "%s %s" % (DISC % (v, seed), RECIPE)))
    for k in (3, 9, 31):                                      # rank-matched continuous message, k = V - 1
        for seed in (0, 1):
            jobs.append(job("contk%d_s%d" % (k, seed), "--mode continuous --msg_dim %d --seed %d" % (k, seed)))
    for v in (4, 10, 32):                                     # the recipe without the balance loss
        for seed in (0, 1):
            jobs.append(job("V%d_nobal_s%d" % (v, seed),
                            "%s --emit argmax --tau 1 --balance 0 --balance_mode all" % (DISC % (v, seed))))
    for v in (4, 10, 32, 128):                                # a hidden layer in the Sender head
        for seed in (0, 1):
            jobs.append(job("V%d_mlp_s%d" % (v, seed), "%s %s --head mlp" % (DISC % (v, seed), RECIPE)))
    return jobs


def b2():
    jobs = []
    for n in (16, 64):                                        # the N-shift, seed 0
        for v in (32, 128, 512):
            jobs.append(job("V%d_N%d_s0" % (v, n), "%s --n_cand %d %s" % (DISC % (v, 0), n, RECIPE)))
    for v in (10, 32, 128, 512):                              # N = 32, second seed
        jobs.append(job("V%d_N32_s1" % v, "%s --n_cand 32 %s" % (DISC % (v, 1), RECIPE)))
    jobs.append(job("V2048_N32_s0", "%s --n_cand 32 %s" % (DISC % (2048, 0), RECIPE)))
    for v in (4, 32, 128, 512):                               # the leaky relaxed channel across V
        jobs.append(job("V%d_relaxed_s0" % v, "%s --emit relaxed --tau 5" % (DISC % (v, 0))))
    jobs.append(job("V2048_relaxed_s1", "%s --emit relaxed --tau 5" % (DISC % (2048, 1))))
    jobs.append(job("V2048_relaxedbal_s0",
                    "%s --emit relaxed --tau 5 --balance 0.01 --balance_mode all" % (DISC % (2048, 0))))
    for seed in (2, 3, 4):                                    # the rest of the seeds of the main sweep
        jobs.append(job("cont_s%d" % seed, "--mode continuous --seed %d" % seed))
    for seed in (2, 3, 4):
        for v in (128, 512, 2048):
            jobs.append(job("V%d_s%d" % (v, seed), "%s %s" % (DISC % (v, seed), RECIPE)))
    return jobs


def b3():
    jobs = []
    for w in ("0.003", "0.03"):                               # balance-weight sensitivity
        for seed in (0, 1):
            jobs.append(job("V128_bal%s_s%d" % (w, seed),
                            "%s --emit argmax --tau 1 --balance %s --balance_mode all" % (DISC % (128, seed), w)))
    jobs.append(job("V2048_bal0.03_s0", "%s --emit argmax --tau 1 --balance 0.03 --balance_mode all" % (DISC % (2048, 0))))
    for v in (4, 32, 512):                                    # 200 epochs
        jobs.append(job("V%d_e200_s0" % v, "%s %s --epochs 200" % (DISC % (v, 0), RECIPE)))
    jobs.append(job("cont_e200_s0", "--mode continuous --seed 0 --epochs 200"))
    return jobs


def b5():
    """The bit-message controls: a k-dimensional message of which only the k signs reach the Receiver (2^k messages).
    Two choices, crossed at k = 128:  gradient  identity (the continuous arm plus a quantiser)  or  softmax Jacobian of a
    two-way symbol (the symbol recipe on each bit);  balance loss  none  or  0.01 per bit.
      quantk<k>  identity, no balance      quantk<k>_bal  identity + balance
      sigk<k>_nobal  softmax, no balance   sigk<k>        softmax + balance (the symbol recipe on a product vocabulary of 2^k)
    The capacity sweep k = 3, 5, 7, 9, 11, 16, 32, 64, 128 runs the last one: k = 5, 7, 9, 11 match V = 32, 128, 512, 2048 in the
    number of messages, k >= 16 has more codes than images.  The seeds and the backbones are those of cont and contk, so every
    run has an unquantised partner with the same initialisation and the same data order where one exists (k = 3, 9, 31, 128).
    Ordered by value: the capacity sweep and the cell that separates gradient from balance first, replications last."""
    sig, nob, bal, ident = ("--quant sigmoid --balance 0.01 --balance_mode all", "--quant sigmoid --balance 0 --balance_mode all",
                            "--quant sign --balance 0.01 --balance_mode all", "--quant sign")
    spec = [("quantk128_s0", 128, ident), ("sigk128_s0", 128, sig), ("quantk9_s0", 9, ident), ("sigk9_s0", 9, sig),
            ("sigk128_nobal_s0", 128, nob), ("sigk3_s0", 3, sig), ("sigk11_s0", 11, sig), ("sigk7_s0", 7, sig),
            ("sigk5_s0", 5, sig), ("sigk128_s1", 128, sig), ("quantk128_s1", 128, ident), ("sigk32_s0", 32, sig),
            ("sigk16_s0", 16, sig), ("sigk64_s0", 64, sig), ("quantk128_bal_s0", 128, bal), ("sigk9_s1", 9, sig),
            ("sigk3_s1", 3, sig), ("sigk128_nobal_s1", 128, nob), ("quantk128_bal_s1", 128, bal), ("quantk3_s0", 3, ident)]
    jobs = []
    for name, k, extra in spec:
        seed = int(name.rsplit("_s", 1)[1])
        jobs.append(job(name, "--mode continuous --msg_dim %d %s --seed %d" % (k, extra, seed)))
    return jobs


def b6():
    """After the bit sweep: do one-hot symbols also keep rising past V = 2048 (2^11), as bits do?  Then the second seeds of the
    bit sweep (k = 5, 7, 11, 16 where it is compared with the symbols, then 32 and 64)."""
    jobs = [job("bigV65536_s0", "%s %s" % (DISC % (65536, 0), RECIPE)), job("bigV8192_s0", "%s %s" % (DISC % (8192, 0), RECIPE))]
    sig = "--quant sigmoid --balance 0.01 --balance_mode all"
    for k in (5, 7, 11, 16, 32, 64):
        jobs.append(job("sigk%d_s1" % k, "--mode continuous --msg_dim %d %s --seed 1" % (k, sig)))
    return jobs


def b7():
    """Message format at fixed capacity: 2^k messages as m symbols of V0 values (V0^m = 2^k), the main recipe on every
    symbol.  m = 1 is one symbol (bigV65536 at k = 16), m = k is k bits (sigk16, sigk32).  Capacity first (32 bits, which
    one symbol cannot reach), then 16 bits; then the clipped identity gradient (the standard estimator of binarised
    networks) at 9 and 128 bits, which asks why the softmax Jacobian beats the identity."""
    jobs = []
    for m, v0 in ((2, 65536), (8, 16), (4, 256), (2, 256), (4, 16), (8, 4)):
        jobs.append(job("msym%dx%d_s0" % (m, v0), "--mode discrete --vocab %d --n_symbols %d --seed 0 %s" % (v0, m, RECIPE)))
    for k, seed in ((128, 0), (9, 0), (128, 1)):
        jobs.append(job("clipk%d_s%d" % (k, seed), "--mode continuous --msg_dim %d --quant clip --seed %d" % (k, seed)))
    return jobs


def b8():
    """Augmentation x capacity: the same game with crop and flip only (--aug crop: no colour jitter, no grayscale), so the two
    views of an image share their colours.  Names carry a crop_ prefix; the runs with the full augmentation are the main
    sweep, cont and sigk128 (seeds 0 and 1)."""
    sig = "--quant sigmoid --balance 0.01 --balance_mode all"
    jobs = []
    for seed in (0, 1):
        jobs.append(job("crop_cont_s%d" % seed, "--aug crop --mode continuous --seed %d" % seed))
        for v in (4, 2048, 128):
            jobs.append(job("crop_V%d_s%d" % (v, seed), "--aug crop %s %s" % (DISC % (v, seed), RECIPE)))
        jobs.append(job("crop_sigk128_s%d" % seed, "--aug crop --mode continuous --msg_dim 128 %s --seed %d" % (sig, seed)))
    return jobs


def b9():
    """Second seeds for the arms that had one: the N-shift at N = 16 and 64 (V = 32, 128, 512) and the relaxed channel
    (V = 4, 32, 128, 512)."""
    jobs = []
    for n in (16, 64):
        for v in (32, 128, 512):
            jobs.append(job("V%d_N%d_s1" % (v, n), "%s --n_cand %d %s" % (DISC % (v, 1), n, RECIPE)))
    for v in (4, 32, 128, 512):
        jobs.append(job("V%d_relaxed_s1" % v, "%s --emit relaxed --tau 5" % (DISC % (v, 1))))
    return jobs


def b10():
    """Second seeds for the message-format runs (b7) and for the one-symbol endpoints (b6), ordered by value: the 32-bit set
    first (where the ordering by number of symbols is claimed), then the 16-bit set (where the first seed was not
    monotone), then the one-symbol arms at 13 and 16 bits."""
    jobs = []
    for m, v0 in ((2, 65536), (4, 256), (8, 16), (2, 256), (4, 16), (8, 4)):
        jobs.append(job("msym%dx%d_s1" % (m, v0), "--mode discrete --vocab %d --n_symbols %d --seed 1 %s" % (v0, m, RECIPE)))
    for v in (65536, 8192):
        jobs.append(job("bigV%d_s1" % v, "%s %s" % (DISC % (v, 1), RECIPE)))
    return jobs


def b11():
    """Is the one-hot plateau a lack of use?  The Sender uses 223 of 2048, 630 of 8192 and 3533 of 65536 symbols (7.8, 9.3 and
    11.8 bits) with the balance weight 0.01 of the main recipe.  Raise the weight so that the Sender is pushed to use more of the
    same vocabulary: the information the message carries then changes at fixed V, an intervention on what the cross-family
    figure only associates.  Seed 0, ordered by value (the largest vocabulary first)."""
    jobs = []
    for v, w in ((65536, "0.1"), (65536, "0.3"), (65536, "0.03"), (8192, "0.1"), (2048, "0.1"), (2048, "0.3")):
        jobs.append(job("V%d_bal%s_s0" % (v, w), "%s --emit argmax --tau 1 --balance %s --balance_mode all" % (DISC % (v, 0), w)))
    return jobs


def b13():
    """Second seeds of the balance-weight runs (b11), which have one seed each.  The claim they carry, that making the one-hot
    Sender use up to 3 more bits does not raise the probe, rests on single runs; the seed spread of the symbol runs at these V is
    0.1 to 0.3 points.  Ordered by value."""
    jobs = []
    for v, w in ((65536, "0.1"), (65536, "0.3"), (8192, "0.1"), (2048, "0.1"), (65536, "0.03"), (2048, "0.3")):
        jobs.append(job("V%d_bal%s_s1" % (v, w), "%s --emit argmax --tau 1 --balance %s --balance_mode all" % (DISC % (v, 1), w)))
    return jobs


def b14():
    """Is the one-hot plateau a matter of training length?  V = 512 gains 1.9 points at 200 epochs and the continuous control 2.5,
    so a 100-epoch plateau near 70% could still be rising slowly.  The main recipe at V = 2048, 8192 and 65536 and 16 bits with
    the symbol recipe, all at 200 epochs (seed 0)."""
    sig = "--quant sigmoid --balance 0.01 --balance_mode all"
    jobs = [job("V65536_e200_s0", "%s %s --epochs 200" % (DISC % (65536, 0), RECIPE)),
            job("sigk16_e200_s0", "--mode continuous --msg_dim 16 %s --seed 0 --epochs 200" % sig),
            job("V2048_e200_s0", "%s %s --epochs 200" % (DISC % (2048, 0), RECIPE)),
            job("V8192_e200_s0", "%s %s --epochs 200" % (DISC % (8192, 0), RECIPE))]
    return jobs


def b12():
    """Does the Receiver's side explain why one symbol leads the bits at low information?  A bit message is compared with the
    Receiver's k-dimensional projection, a symbol goes through an embedding to 128 dimensions.  embk<k>: the bits of sigk<k> (same
    Sender, gradient and balance loss) read through a learned map to 128 dimensions, so the scoring space is the symbol channel's
    (MLP k -> 256 -> 128; emblk: linear).  If the bits then follow the one-hot curve at 3 to 9 bits, the family offset of the
    information figure is an interface effect; if not, it is the code.  Then the second seeds of the gradient comparison at
    3 and 9 bits (identity and clipped identity), which have one seed.  Ordered by value."""
    sig = "--quant sigmoid --balance 0.01 --balance_mode all"
    jobs = []
    for name, k, kind in (("embk5_s0", 5, "mlp"), ("embk9_s0", 9, "mlp"), ("embk3_s0", 3, "mlp"), ("emblk5_s0", 5, "linear"),
                          ("embk16_s0", 16, "mlp"), ("embk5_s1", 5, "mlp"), ("embk9_s1", 9, "mlp")):
        seed = int(name.rsplit("_s", 1)[1])
        jobs.append(job(name, "--mode continuous --msg_dim %d %s --bit_embed %s --seed %d" % (k, sig, kind, seed)))
    for name, k, quant in (("clipk9_s1", 9, "clip"), ("quantk9_s1", 9, "sign"), ("quantk3_s1", 3, "sign")):
        jobs.append(job(name, "--mode continuous --msg_dim %d --quant %s --seed 1" % (k, quant)))
    return jobs


def b4():
    """The sweep on CIFAR-100 (100 classes: the semantic cap saturates at V = 100, not 10), two seeds, plus the symbol recipe on
    bits (seed 0): do bits go past the one-hot plateau there too?  Ordered by value: the two ends and the plateau first."""
    sig = "--quant sigmoid --balance 0.01 --balance_mode all"
    c100 = "--dataset cifar100"
    jobs = []
    for seed in (0, 1):
        jobs.append(job("c100_cont_s%d" % seed, "%s --mode continuous --seed %d" % (c100, seed)))
        for v in (2048, 32, 512, 128, 10):
            jobs.append(job("c100_V%d_s%d" % (v, seed), "%s %s %s" % (c100, DISC % (v, seed), RECIPE)))
        if seed == 0:
            for k in (128, 32):
                jobs.append(job("c100_sigk%d_s0" % k, "%s --mode continuous --msg_dim %d %s --seed 0" % (c100, k, sig)))
    return jobs


if __name__ == "__main__":
    import sys
    batches = {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5, "b6": b6, "b7": b7, "b8": b8, "b9": b9, "b10": b10, "b11": b11, "b12": b12, "b13": b13, "b14": b14}
    for key in (sys.argv[1:] or sorted(batches)):                  # name the batches to write; a running queue's file is never rewritten
        jobs = batches[key]()
        with open("jobs_%s.txt" % key, "w") as f:
            f.write("\n".join(jobs) + "\n")
        print("jobs_%s.txt: %d jobs" % (key, len(jobs)))
