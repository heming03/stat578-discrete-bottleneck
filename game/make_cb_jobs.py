"""Job list of block CB (written 2026-11-27, before the first run of the block): `python make_cb_jobs.py > jobs_cb.txt`.  One line per run: <run name> <train_game.py arguments>.
The cells of cb_gate.py: one word of V = 128 with the usage-balance weight 0.3 or 0.1 (the recipe otherwise: --emit argmax --tau 1 --balance_mode all), under the full augmentation and crop-and-flip, seeds 0-4.
The order goes seed by seed and, within a seed, dose 0.3 first (the primary dose), so that an interrupted queue leaves whole seeds of it.  20 runs."""
from cb_gate import POLICIES, SEEDS, name


def main():
    print("# Block CB (2026-11-27): is the CIFAR-10 interaction a matter of how many symbols the word uses?  train_game.py with the usage-balance weight 0.3 / 0.1; 20 runs; registration in report/REPORT_NOTES.md")
    for s in SEEDS:
        for w in ("0.3", "0.1"):
            for pol in POLICIES:
                print("%s --aug %s --mode discrete --vocab 128 --emit argmax --tau 1 --balance %s --balance_mode all --seed %d" % (name(pol, w, s), pol, w, s))


if __name__ == "__main__":
    main()
