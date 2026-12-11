"""Job list of block CUb (written 2026-11-27, before the first run of the block): `python make_cub_jobs.py > jobs_cub.txt`.  One line per run: <run name> <train_game_curr2.py arguments> ({RECIPE}: recipe.txt).
The four arms of the CUb gate (FFr, CCr, FCr, CFr: augmentation of the first and second half), each with the learning rate restarted at the switch epoch 50, V = 128, seeds 0-4.  The order goes seed by seed, so that
an interrupted queue leaves whole seeds.  20 runs."""
from cub_gate import ARMS, SEEDS, name


def main():
    print("# Block CUb (2026-11-27): block CU with the learning rate restarted at the switch.  train_game_curr2.py, 20 runs; registration in report/REPORT_NOTES.md")
    for s in SEEDS:
        for arm in ("FCr", "CFr", "FFr", "CCr"):
            a, b = ARMS[arm]
            print("%s --aug %s --aug_to %s --aug_switch 50 --lr_restart 1 --mode discrete --vocab 128 --seed %d {RECIPE}" % (name(arm, s), a, b, s))


if __name__ == "__main__":
    main()
